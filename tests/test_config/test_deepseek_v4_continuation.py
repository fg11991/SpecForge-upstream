"""Keep existing DSV4 prepare/train commands on the released MoE contract."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from specforge.config import Config

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = sorted((ROOT / "configs").glob("deepseek-v4-flash-dspark*.json"))
RECIPES = sorted(
    (ROOT / "examples/configs").rglob("deepseek-v4-flash-dspark*.yaml")
)


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_dsv4_capture_configs_keep_released_three_stage_moe(path):
    payload = json.loads(path.read_text())
    assert payload["architectures"] == ["DeepseekV4DSparkDraftModel"]
    assert payload["dspark_num_layers"] == 3
    assert payload["n_routed_experts"] == 256
    assert payload["dflash_config"]["projector_type"] == "deepseek_v4_dspark"
    assert payload["dflash_config"]["target_layer_ids"] == [40, 41, 42]
    assert payload["dspark_target_layer_ids"] == [40, 41, 42]
    assert payload["hidden_size"] * len(payload["dspark_target_layer_ids"]) == 12288
    assert payload["dspark_block_size"] == (7 if "block7" in path.name else 5)


def test_original_config_name_and_moe_alias_are_identical():
    default = ROOT / "configs/deepseek-v4-flash-dspark.json"
    alias = ROOT / "configs/deepseek-v4-flash-dspark-moe.json"
    assert default.read_bytes() == alias.read_bytes()


@pytest.mark.parametrize(
    "filename",
    ["deepseek-v4-flash-dspark.json", "deepseek-v4-flash-dspark-moe.json"],
)
def test_prepare_resolves_three_target_layers_and_separate_teacher_hidden(filename):
    from specforge.application.composition import resolve_offline_capture

    cfg = Config(
        model={
            "target_model_path": "unused-local-target",
            "draft_model_config": str(ROOT / "configs" / filename),
        },
        data={"hidden_states_path": "unused-offline-features"},
        training={"strategy": "dspark"},
    )
    plan = resolve_offline_capture(
        cfg, target_config=SimpleNamespace(num_hidden_layers=43, hidden_size=4096)
    )
    assert plan.capture_method == "dspark"
    assert plan.capture_layers == (40, 41, 42)
    assert plan.draft_config.architectures == ["DeepseekV4DSparkDraftModel"]
    assert set(plan.layout.output_names) == {
        "input_ids", "loss_mask", "hidden_states", "target_last_hidden_states"
    }


@pytest.mark.parametrize("path", RECIPES, ids=lambda p: str(p.relative_to(ROOT)))
def test_every_dsv4_recipe_loads_released_weights_with_moe_settings(path):
    cfg = Config.from_file(str(path))
    payload = json.loads((ROOT / cfg.model.draft_model_config).read_text())
    assert payload["architectures"] == ["DeepseekV4DSparkDraftModel"]
    assert cfg.model.draft_checkpoint_path == "deepseek-ai/DeepSeek-V4-Flash-DSpark"
    assert cfg.model.target_model_path == cfg.model.draft_checkpoint_path
    assert cfg.training.strategy == "dspark"
    assert cfg.training.attention_backend == "eager"
    assert cfg.training.expert_parallel_size == (8 if cfg.mode == "offline" else 1)
    assert cfg.training.optimizer_cpu_offload is True
    assert cfg.training.learning_rate == 2e-4
    assert cfg.training.warmup_ratio == 0.04
    assert cfg.data.chat_template == "deepseek-v4"
    topology = cfg.deployment.trainer
    cfg.validate_world_size(topology.nnodes * topology.nproc_per_node)


def test_original_offline_launch_path_resolves_to_continuation_recipe():
    legacy = ROOT / "examples/configs/deepseek-v4-flash-dspark-offline-npu.yaml"
    canonical = ROOT / (
        "examples/configs/offline/colocated/deepseek-v4-flash-dspark-moe-npu.yaml"
    )
    assert legacy.is_symlink()
    assert legacy.resolve() == canonical
