import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn.attention.flex_attention import create_block_mask
from transformers import Qwen3Config

from specforge.algorithms.common.dflash_family_model import OnlineDSparkModel
from specforge.algorithms.dspark.providers import resume_contract
from specforge.modeling.draft.dflash_mask import (
    create_dflash_block_mask,
    create_dflash_sdpa_mask,
    dflash_context_window_start,
)
from specforge.modeling.draft.dspark import DSparkDraftModel

# Shared with the vLLM-Ascend serving side: (anchor, window, align) -> start.
# Serving crops the draft block table at ``start``; training must agree.
GOLDEN_WINDOW_STARTS = [
    (0, 4096, 128, 0),
    (100, 4096, 128, 0),
    (4096, 4096, 128, 0),
    (4097, 4096, 128, 0),
    (4223, 4096, 128, 0),
    (4224, 4096, 128, 128),
    (5000, 4096, 128, 896),
    (8192, 4096, 128, 4096),
    (10000, 4096, 128, 5888),
    (128, 128, 128, 0),
    (255, 128, 128, 0),
    (256, 128, 128, 128),
    (300, 128, 128, 128),
    (5000, 4096, 1, 904),
]


def _draft_config(dflash_extra=None, **overrides):
    dflash_config = {
        "projector_type": "dspark",
        "target_layer_ids": [0, 2],
        "mask_token_id": 63,
        "markov_head_type": "vanilla",
        "markov_rank": 8,
        "enable_confidence_head": False,
        "confidence_head_alpha": 0.0,
    }
    dflash_config.update(dflash_extra or {})
    kwargs = dict(
        architectures=["DSparkDraftModel"],
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        num_target_layers=4,
        head_dim=32,
        vocab_size=64,
        block_size=4,
        layer_types=["full_attention"] * 2,
        dflash_config=dflash_config,
        attn_implementation="sdpa",
    )
    kwargs.update(overrides)
    return Qwen3Config(**kwargs)


def _reference_window_mask(anchors, keep, S, block_size, window, align):
    """Element loop: context [start, anchor) plus the whole own block."""
    B, N = anchors.shape
    mask = torch.zeros(B, 1, N * block_size, S + N * block_size, dtype=torch.bool)
    for b in range(B):
        for n in range(N):
            if not keep[b, n]:
                continue
            anchor = int(anchors[b, n])
            start = max(anchor - window, 0) // align * align
            for q in range(n * block_size, (n + 1) * block_size):
                mask[b, 0, q, start : min(anchor, S)] = True
                mask[b, 0, q, S + n * block_size : S + (n + 1) * block_size] = True
    return mask


def _uncompiled_block_mask(mask_args, tile):
    """Real BlockMask from torch's eager ``create_block_mask``.

    Bypasses the compiled wrapper only: torch 2.13's CPU inductor on macOS
    fails to build this mask_mod, but the eager builder runs the same mask_mod
    and produces the same sparse metadata.
    """

    def eager_builder(mask_mod, **kwargs):
        return create_block_mask(mask_mod, BLOCK_SIZE=tile, _compile=False, **kwargs)

    with patch(
        "specforge.modeling.draft.flex_attention.compile_friendly_create_block_mask",
        side_effect=eager_builder,
    ):
        return create_dflash_block_mask(**mask_args)


class DSparkContextWindowTest(unittest.TestCase):

    def test_window_start_matches_golden_table(self):
        for anchor, window, align, start in GOLDEN_WINDOW_STARTS:
            with self.subTest(anchor=anchor, window=window, align=align):
                self.assertEqual(
                    dflash_context_window_start(anchor, window, align), start
                )
                tensor = torch.tensor([anchor])
                self.assertEqual(
                    int(dflash_context_window_start(tensor, window, align)), start
                )

    def test_dense_and_flex_masks_match_element_reference(self):
        anchors = torch.tensor([[5, 18, 37], [0, 26, 40]])
        keep = torch.tensor([[True, True, False], [True, True, True]])
        S, block_size = 44, 4
        for window, align in ((9, 4), (9, 1), (16, 8), (100, 8)):
            with self.subTest(window=window, align=align):
                expected = _reference_window_mask(
                    anchors, keep, S, block_size, window, align
                )
                args = dict(
                    anchor_positions=anchors,
                    block_keep_mask=keep,
                    S=S,
                    block_size=block_size,
                    device=torch.device("cpu"),
                    sliding_window=window,
                    parallel_draft_visibility=True,
                    window_align=align,
                )
                dense = create_dflash_sdpa_mask(**args)
                self.assertTrue(torch.equal(dense, expected))
                block_mask = _uncompiled_block_mask(args, tile=4)
                self._assert_flex_matches(block_mask, expected, tile=4)

    def _assert_flex_matches(self, block_mask, expected, tile):
        B, _, q_len, kv_len = expected.shape
        q_idx = torch.arange(q_len).unsqueeze(1)
        kv_idx = torch.arange(kv_len).unsqueeze(0)
        for b in range(B):
            flex = block_mask.mask_mod(b, 0, q_idx, kv_idx)
            self.assertTrue(torch.equal(flex, expected[b, 0]))
        # Sparse metadata: a tile is listed iff any element in it is visible.
        tiles = expected.view(B, 1, q_len // tile, tile, kv_len // tile, tile)
        expected_tiles = tiles.any(dim=5).any(dim=3)
        self.assertTrue(torch.equal(block_mask.to_dense().bool(), expected_tiles))

    def test_existing_deepseek_v4_window_is_unchanged(self):
        # Frozen expectation of the pre-alignment DSV4 window: anchors 3 and 9,
        # include_anchor_context=True, W=4 -> context [0, 4) and [6, 10).
        expected = torch.zeros(1, 1, 10, 22, dtype=torch.bool)
        expected[0, 0, 0:5, [0, 1, 2, 3]] = True
        expected[0, 0, 5:10, [6, 7, 8, 9]] = True
        expected[0, 0, 0:5, 12:17] = True
        expected[0, 0, 5:10, 17:22] = True
        args = dict(
            anchor_positions=torch.tensor([[3, 9]]),
            block_keep_mask=torch.tensor([[True, True]]),
            S=12,
            block_size=5,
            device=torch.device("cpu"),
            sliding_window=4,
            include_anchor_context=True,
            parallel_draft_visibility=True,
        )
        for extra in ({}, {"window_align": 1}):
            with self.subTest(**extra):
                self.assertTrue(
                    torch.equal(create_dflash_sdpa_mask(**args, **extra), expected)
                )
                block_mask = _uncompiled_block_mask({**args, **extra}, tile=2)
                q_idx = torch.arange(10).unsqueeze(1)
                kv_idx = torch.arange(22).unsqueeze(0)
                self.assertTrue(
                    torch.equal(block_mask.mask_mod(0, 0, q_idx, kv_idx), expected[0, 0])
                )

    def test_window_align_requires_the_fixed_window(self):
        with self.assertRaisesRegex(ValueError, "window_align requires"):
            create_dflash_sdpa_mask(
                anchor_positions=torch.tensor([[3]]),
                block_keep_mask=torch.tensor([[True]]),
                S=6,
                block_size=2,
                device=torch.device("cpu"),
                window_align=4,
            )

    def test_draft_reads_window_from_dflash_config(self):
        unset = DSparkDraftModel(_draft_config())
        self.assertIsNone(getattr(unset, "fixed_context_window", None))

        draft = DSparkDraftModel(
            _draft_config({"context_window": 16, "context_window_align": 8})
        )
        self.assertEqual(draft.fixed_context_window, 16)
        self.assertEqual(draft.context_window_align, 8)
        self.assertFalse(draft.include_anchor_context)

        # JSON null means "not configured", the same as leaving the key out.
        null_align = DSparkDraftModel(
            _draft_config({"context_window": 16, "context_window_align": None})
        )
        self.assertEqual(null_align.context_window_align, 1)
        null_both = DSparkDraftModel(
            _draft_config({"context_window": None, "context_window_align": None})
        )
        self.assertIsNone(getattr(null_both, "fixed_context_window", None))

    def test_draft_rejects_inconsistent_window_configs(self):
        cases = [
            ({"context_window_align": 8}, {}, "requires dflash_config.context_window"),
            ({"context_window": 16}, {"is_causal": True}, "bidirectional"),
            (
                {"context_window": 16},
                {
                    "layer_types": ["sliding_attention"] * 2,
                    "sliding_window": 8,
                    "use_sliding_window": True,
                },
                "sliding_attention",
            ),
        ]
        for dflash_extra, overrides, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    DSparkDraftModel(_draft_config(dflash_extra, **overrides))

    def test_draft_rejects_non_positive_integer_windows(self):
        for key in ("context_window", "context_window_align"):
            for value in (0, -8, True, False, 6.9, 128.0, "4096"):
                with self.subTest(key=key, value=value):
                    extra = {"context_window": 16, key: value}
                    with self.assertRaisesRegex(ValueError, "positive integer"):
                        DSparkDraftModel(_draft_config(extra))

    def test_mask_free_backends_refuse_the_window(self):
        draft = DSparkDraftModel(_draft_config({"context_window": 6}))
        fa2_config = SimpleNamespace(
            _attn_implementation="flash_attention_2", is_causal=None
        )
        with patch.object(draft, "config", fa2_config):
            with self.assertRaisesRegex(ValueError, "needs an explicit mask"):
                draft._prepare_attention_mask(
                    None,
                    hidden_states=torch.zeros(1, 4, 128),
                    target_hidden=torch.zeros(1, 13, 128),
                    past_key_values=None,
                )

    def test_training_and_inference_masks_use_the_window(self):
        torch.manual_seed(0)
        config = _draft_config({"context_window": 6, "context_window_align": 4})
        draft = DSparkDraftModel(config)
        model = OnlineDSparkModel(
            draft,
            nn.Linear(128, 64, bias=False).requires_grad_(False),
            nn.Embedding(64, 128).requires_grad_(False),
            mask_token_id=63,
            block_size=4,
            attention_backend="sdpa",
            num_anchors=2,
            dspark_confidence_head_alpha=0.0,
            objective_chunk_blocks=1,
        )
        anchors = torch.tensor([[3, 10]])
        keep = torch.ones_like(anchors, dtype=torch.bool)
        captured = {}
        original_forward = draft.forward

        def recording_forward(*args, **kwargs):
            captured["mask"] = kwargs["attention_mask"]
            return original_forward(*args, **kwargs)

        with patch.object(
            model, "_sample_anchor_positions", return_value=(anchors, keep)
        ), patch.object(draft, "forward", side_effect=recording_forward):
            model._forward_draft_blocks(
                input_ids=torch.randint(0, 62, (1, 14)),
                hidden_states=torch.randn(1, 14, 256),
                loss_mask=torch.ones(1, 14),
            )
        expected = _reference_window_mask(anchors, keep, 14, 4, 6, 4)
        self.assertTrue(torch.equal(captured["mask"], expected))

        # spec_generate's mask-free call: one block after 13 context rows.
        masks = draft._prepare_attention_mask(
            None,
            hidden_states=torch.zeros(1, 4, 128),
            target_hidden=torch.zeros(1, 13, 128),
            past_key_values=None,
        )
        expected = _reference_window_mask(
            torch.tensor([[13]]), torch.tensor([[True]]), 13, 4, 6, 4
        )
        self.assertTrue(torch.equal(masks["full_attention"], expected))

    def test_resume_contract_records_only_windowed_drafts(self):
        def contract_for(config):
            draft = DSparkDraftModel(config)
            training_model = OnlineDSparkModel(
                draft,
                nn.Linear(128, 64, bias=False),
                nn.Embedding(64, 128),
                mask_token_id=63,
                block_size=4,
                attention_backend="sdpa",
                num_anchors=2,
            )
            return resume_contract(None, draft, training_model)

        self.assertNotIn("dspark_context_window", contract_for(_draft_config()))
        windowed = contract_for(
            _draft_config({"context_window": 16, "context_window_align": 8})
        )
        self.assertEqual(windowed["dspark_context_window"], 16)
        self.assertEqual(windowed["dspark_context_window_align"], 8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
