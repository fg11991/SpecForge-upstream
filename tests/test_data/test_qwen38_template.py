"""Pin what the Qwen3.8 chat-template entries are, and what they cannot fix.

Qwen3.8-27B is architecturally identical to Qwen3.6-27B and renders with the
same turn markers, so these entries are copies of the Qwen3.5 ones. The test
that matters is not that they exist but that the copy cannot drift, and that
the one real difference between the two generations -- which lives in the model
directory's Jinja, not in this registry -- stays visible as a failure mode
somebody can grep for.
"""

import re
import unittest

from specforge.data.parse import ThinkingParser
from specforge.data.template import TEMPLATE_REGISTRY

# What Qwen3.8's template renders for an assistant turn whose chain of thought
# sits inline in `content`. Qwen3.6 split the trailing </think> out of
# `content`; Qwen3.8 reads `message.reasoning_content` and nothing else, so the
# empty reasoning channel renders a bare shell and the markers survive into the
# answer. Captured from the released chat_template.jinja.
INLINE_THINKING_RENDER = (
    "<|im_start|>user\nQ?<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    "<think>\nreasoning here.\n</think>\n\nThe answer.<|im_end|>\n"
)

CANONICAL_RENDER = (
    "<|im_start|>user\nQ?<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nreasoning here.\n</think>\n\n"
    "The answer.<|im_end|>\n"
)


class _StubTokenizer:
    pad_token_id = 0
    unk_token_id = 0


class Qwen38TemplateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.template = TEMPLATE_REGISTRY.get("qwen3.8")
        self.parser = ThinkingParser(_StubTokenizer(), self.template)

    def test_qwen3_8_entries_copy_their_qwen3_5_counterparts(self):
        # A silent divergence here would move every loss mask, so the copy is
        # pinned rather than trusted.
        for name, source in (
            ("qwen3.8", "qwen3.5"),
            ("qwen3.8-preformatted", "qwen3.5-preformatted"),
        ):
            with self.subTest(template=name):
                self.assertEqual(
                    TEMPLATE_REGISTRY.get(name).model_dump(),
                    TEMPLATE_REGISTRY.get(source).model_dump(),
                )

    def test_entries_use_the_shared_thinking_parser(self):
        # Qwen3.8's reasoning_effort and preserve_thinking defaults are the
        # template's own, so pinning them from a dedicated parser would change
        # nothing. Anything that does need pinning goes through this parser.
        self.assertEqual(self.template.parser_type, "thinking")
        self.assertTrue(self.template.enable_thinking)

    def test_canonical_rows_supervise_the_reasoning_text(self):
        match = re.search(self.parser.assistant_pattern, CANONICAL_RENDER, re.DOTALL)
        assert match is not None
        self.assertTrue(match.group(1).startswith("reasoning here."))

    def test_inline_thinking_rows_supervise_an_empty_think_shell(self):
        # The damage this pins: the assistant header ends in "<think>\n", so it
        # matches the shell's opener and the supervised span begins by closing
        # an empty thought and opening a second one. Normalize the corpus with
        # scripts/normalize_thinking_field.py instead of teaching the parser to
        # re-split content -- that rescue is what Qwen3.8 deliberately removed.
        match = re.search(
            self.parser.assistant_pattern, INLINE_THINKING_RENDER, re.DOTALL
        )
        assert match is not None
        self.assertTrue(match.group(1).startswith("\n</think>\n\n<think>\n"))


if __name__ == "__main__":
    unittest.main()
