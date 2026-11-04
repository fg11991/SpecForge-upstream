<div align="center" id="sglangtop">
<img src="./assets/logo.png" alt="logo" width="400" margin="10px"></img>

[![documentation](https://img.shields.io/badge/📖-Documentation-red.svg?style=flat)](https://docs.sglang.ai/SpecForge/)
[![SpecBundle](https://img.shields.io/badge/🤗%20SpecBundle-yellow.svg?style=flat)](https://huggingface.co/collections/lmsys/specbundle)
[![github badge](https://img.shields.io/badge/📃%20LMSYS-Blog-black.svg?style=flat)](https://lmsys.org/blog/2025-07-25-spec-forge/)
[![license](https://img.shields.io/badge/License-MIT%202.0-blue)](./LICENSE)

</div>

# SpecForge（DSpark 昇腾适配分支）

本仓库是 [sgl-project/SpecForge](https://github.com/sgl-project/SpecForge) 的内部 fork。
上游提供统一的投机解码草稿模型训练框架（EAGLE3 / P-EAGLE / DFlash / Domino / DSpark）；
这里在它之上做的是 **DSpark 草稿模型在昇腾 NPU 上的训练与上机**：几个目标模型的适配、
MoE 草稿与专家并行、多种 hidden 抓取后端、词表裁剪，以及一整套数据体检和导出工具。

- 上游基线：`e6440f0`（2026-08-10，sgl-project/SpecForge main）
- 当前集成分支：**`1021_merged_qwen_dsv4`**，合并了下列分支，此后新工作默认从这里开：

  | 分支 | 内容 |
  | --- | --- |
  | `1008_next_flash` | Qwen3.8-Flash-Next：hf / vLLM 抓取后端、MoE 草稿、MTP 热启动 |
  | `0922_qwen3_8` | Qwen3.8-27B 适配；agent 轨迹蒸馏工具链、label-agreement 诊断 |
  | `dsv4-moe-dspark-trainable` | DeepSeek-V4-Flash MoE DSpark 微调；`/v1/completions` 测试集构造 |
  | `0917-dspark-trainable` | DeepSeek-V4-Flash DSpark wiki |

- 推送目标：`origin`（fg11991/specforge），提交约定见 [CLAUDE.md](./CLAUDE.md)。

---

## 📊 模型适配状态

| 目标模型 | 草稿 | 草稿 config | 训练配方 | 状态 |
| --- | --- | --- | --- | --- |
| **DeepSeek-V4-Flash** | 官方 MoE DSpark（3 stage × 256 专家，19.85B） | [`deepseek-v4-flash-dspark.json`](./configs/deepseek-v4-flash-dspark.json)（`-moe.json` 同内容兼容名）、[`-block7`](./configs/deepseek-v4-flash-dspark-moe-block7.json) | [`deepseek-v4-flash-dspark-moe-npu.yaml`](./examples/configs/offline/colocated/deepseek-v4-flash-dspark-moe-npu.yaml) | ✅ 官方权重热启动 → EP8×DP8（8 机 64 卡）微调 → ModelSlim W8A8 → vLLM-Ascend 上机。430k 数据 6 epoch，领域集接受率 思考 60.9%→**67.9%**、非思考 69.4%→**72.0%**，通用集基本持平。[wiki](./my_docs/2026-09-18_DeepSeekV4-Flash_DSpark_昇腾微调适配_wiki.md) |
| **Qwen3.6-27B** | dense DSpark，词表裁到 64k / 32k | 上游 `qwen3.6-27b-dspark.json` + `draft_vocab_size` | [`qwen3.6-27b-dspark.yaml`](./examples/configs/online/disaggregated/managed-local/qwen3.6-27b-dspark.yaml) | ✅ 离线与 online（disaggregated）都在 tige 上跑通。[训练实践](./my_docs/2026-08-11_Qwen3.6-27B_DSpark_昇腾训练实践.md)、[online 稳定性治理](./my_docs/2026-08-17_DSpark_Online训练_稳定性治理.md) |
| **Qwen3.8-27B** | dense DSpark（24/4 头、head_dim 256），可选 64k 词表 | [`qwen3.8-27b-dspark.json`](./configs/qwen3.8-27b-dspark.json)、[`-draftvocab64k`](./configs/qwen3.8-27b-dspark-draftvocab64k.json) | [`qwen3.8-27b-dspark-npu.yaml`](./examples/configs/offline/colocated/qwen3.8-27b-dspark-npu.yaml) | ✅ 已训练；同分布 CoT 集 SpecAcc 53.0%、平均接受长度 4.71，与训练 τ 4.74 吻合（来源：2026-10-14 实测，训练分布 100 条 CoT prompt、step60000 checkpoint、vLLM-Ascend 温度 0，尚未成文）。🔍 官方 CoT 集比 Qwen3.6 低约 10 个百分点，仍在排查（训推一致性和 label 质量已排除） |
| **Qwen3.8-Flash-Next**（`qwen4_exp`） | MoE DSpark，512 专家（13.0B，EP）/ 64 专家（2.0B，DP） | [`-moe512.json`](./configs/qwen3.8-flash-next-dspark-moe512.json)、[`-moe64.json`](./configs/qwen3.8-flash-next-dspark-moe64.json) | [`qwen3.8-flash-next-dspark-npu.yaml`](./examples/configs/offline/colocated/qwen3.8-flash-next-dspark-npu.yaml) | 🚧 代码适配和离线正确性测试已完成（A2 上用 hf 后端抓特征、从 MTP 层热启动），上机训练与接受率数据待补。[适配报告](./my_docs/2026-10-09_Qwen3.8-Flash-Next_DSpark_SpecForge适配报告.md) |
| Qwen3-8B | dense DSpark，32k 词表 | [`qwen3-8b-dspark-draftvocab32k.json`](./configs/qwen3-8b-dspark-draftvocab32k.json) | [`qwen3-8b-dspark-draftvocab32k.yaml`](./examples/configs/offline/colocated/qwen3-8b-dspark-draftvocab32k.yaml) | 词表裁剪的参考配方 |

**DSV4 默认入口保持官方权重续训**：`deepseek-v4-flash-dspark.json` 使用三层 MoE 草稿、block size 5、target 层 `[40,41,42]`（hidden 宽度 12288）；prepare 和训练须使用同一配置。旧离线路径 `examples/configs/deepseek-v4-flash-dspark-offline-npu.yaml` 仍可用。此前五层稠密配置生成的 hidden 必须重新采集到新目录。

---

## ✨ 相对上游新增的能力

### 训练

- **DSpark 词表裁剪（t2d / d2t）**：草稿 config 顶层加一行 `"draft_vocab_size": K` 即开启，不用重抓特征。
  蒸馏损失和接受概率分别用两种教师分布：前者用裁剪后重新归一化的分布，后者用真实分布，
  这样 `accept_probability` 仍等于服务端真实接受率。未裁剪路径保持与原来逐字节一致。
- **MoE 草稿与专家并行**：`training.expert_parallel_size`，用于 DeepSeek-V4 DSpark 和 Qwen MoE 草稿（`qwen_moe.py`）；
  EP 下优化器是精确的，状态常驻设备。
- **DeepSeek-V4 专属开关**：`training.dspark_finetune_scope`（`freeze_routed_experts` /
  `freeze_routed_experts_and_router`，冻结后只训 0.5B 非专家参数）。另外支持直接加载官方 checkpoint，包括 W8A8 格式。
- **MTP 热启动**：[`scripts/warm_start_from_mtp.py`](./scripts/warm_start_from_mtp.py)
  从目标模型自带的 MTP 层初始化 MoE 草稿（Flash-Next）。
- **训练稳定性**：
  - `training.grad_spike_skip`（`off` / `observe` / `on`）：梯度范数相对几何均值异常时直接丢弃这一步，而不是缩放；
  - `training.adam_beta1/2`：稠密 DSpark 配方用 `beta2=0.95`。
- **checkpoint**：
  - `training.save_optimizer_state=false`：不存优化器状态，EP 下可省掉大头；
  - `training.export_hf_on_save`：保存时顺手导出 HF 目录；
  - `data.max_corrupt_offline_samples`：允许跳过少量损坏的特征文件。
- **训练步数**：`max_steps` 超过固定数据实际能跑的步数时自动封顶，学习率调度也按封顶后的步数走。
- 单步耗时剖析（`step_profile.py`），以及草稿从随机权重起训时的显式提示。

### 特征抓取（`scripts/prepare_hidden_states.py`）

- **三种后端**，用 `--target-backend` 选：
  - `sglang`：默认；
  - `hf`：用 Transformers 参考实现，单进程把层摊到整机，供 A2 上无推理引擎支持的目标使用；
  - `vllm`：向已经在跑的 vLLM / vLLM-Ascend `extract_hidden_states` 服务要 hidden，本进程不占卡。
- **多数据源，loss mask 各自独立**：`--data-path` 监督每一轮，`--last-turn-data-path` 只监督最后一轮（agent 轨迹）。
- **增量补数据**：`--reserved-index-ranges` 保留旧特征，新样本填进空位，开跑前先扫目录、拒绝会污染结果的状态。
- **DeepSeek-V4 渲染**：内置 vLLM 的 `deepseek_v4` encoder（[`encoding_dsv4.py`](./specforge/data/encoding_dsv4.py)），保证训练和 serving 的 token 流一致。
- **聊天模板**：新增 `qwen3.8`、`deepseek-v4`。
- 抓 DeepSeek-V4 的辅助 hidden。另外修了昇腾离线抓取和长 prompt 数据集流式读取的若干问题。

### 数据与诊断工具（`scripts/`）

| 用途 | 脚本 |
| --- | --- |
| 用目标模型重生成；agent 轨迹只重生成下一轮 assistant | `regenerate_train_data.py`（`--regen-last-turn`、`--tool-choice`、`--return-token-ids`） |
| agent 轨迹切成逐轮 prompt / 评测蒸馏结果（工具调用合法性、退化、多遍一致性） | `build_agent_distill_prompts.py` / `evaluate_agent_distill.py` |
| 训推渲染逐 token 一致性 | `check_chat_format_consistency.py`（`--last-turn`） |
| 目标模型认不认这份语料（PPL、语料 token 与目标 argmax 的一致率；偏低说明语料不是目标自己写的） | `probe_target_agreement.py` |
| 训练 label 是否就是目标模型自己的 greedy 选择（按 CoT/NoCoT、区域、位置拆分） | `diagnose_label_agreement.py` |
| 思维链字段规范化 / 过滤不可训练行 / 转预渲染文本 | `normalize_thinking_field.py` / `filter_trainable_conversations.py` / `convert_conversations_to_preformatted.py` |
| 抓特征前估磁盘、顺手写出限长数据集 | `estimate_offline_storage.py`、`estimate_dspark_offline_storage.py` |
| 特征目录体检 / 词表映射构建与覆盖率评估 | `scan_offline_feature_eligibility.py` / `build_vocab_mapping.py`、`evaluate_preformatted_vocab_mapping.py` |
| DeepSeek-V4 `/v1/completions` 测试集 | `build_dsv4_completion_testset.py` |

### 导出与上机（vLLM-Ascend）

`prepare_dspark_serving_config.py`（改成 serving 认的架构名）→
`export_dspark_ascend_w8a8.py`（BF16 → ModelSlim W8A8，DeepSeek-V4 必需）→
`check_dspark_serving_names.py` / `diff_dspark_serving_config.py`（张量名、config 字段核对）→
`compare_draft_to_official.py`（热启动到底生效没有）。另有 `audit_deepseek_v4_dspark_checkpoint.py`
做官方 checkpoint 的只读审计，`probe_npu_fusion_attention.py` 验证 NPU 融合注意力能否替换 SDPA。

---

## 🚀 快速上手

### 安装

```bash
uv venv -p 3.11 && source .venv/bin/activate
uv pip install -v . --prerelease=allow
```

**昇腾上一律 `pip install -e . --no-deps`。** `pyproject.toml` 跟随上游钉的是 CUDA 栈
（`torch==2.13.0`、`transformers==5.12.1`、`sglang==0.5.18`），不加 `--no-deps` 会把
NPU 环境里与 CANN 匹配的 `torch` / `torch_npu` 换掉。已经装好的目录之后只需 `git pull`。
`hf` 抓取后端读 Flash-Next 需要 `transformers>=5.16.1`。其余平台说明见
[安装文档](./docs/sections/get_started/installation.md)。

### SGLang 版本

当前昇腾栈是 **sglang 0.5.14**（torch / torch_npu 2.10.0，transformers 5.8.1）；
上游已切到 0.5.18，两者都支持：

| | 0.5.14 | 0.5.18 |
| --- | --- | --- |
| spec-capture 补丁 | `patches/sglang/v0.5.14/`（已含昇腾 Mooncake mount 修复） | `patches/sglang/v0.5.18/`，昇腾另需手动叠加 `spec-capture-ascend-mount.patch` |
| 打补丁 | `scripts/apply_sglang_spec_capture_patch.sh` 按已装版本自动选目录，`--target` 可覆盖 | 同左 |
| 离线抓取后端 | `specforge/offline_capture/sglang_backend/v0514/` | `specforge/offline_capture/sglang_backend/` |
| DeepSeek-V4 aux 抓取 | 需先跑 `patches/sglang/v0.5.14/apply_deepseek_v4_capture.py` | sglang 原生 `set_dspark_layers_to_capture`，语义相同；**尚未在 NPU 上与 0.5.14 对拍** |

离线后端按已装 sglang 版本自动选择，`SPECFORGE_SGLANG_BACKEND=v0514|current` 可强制指定。
细节见 [sglang_patch_inventory.md](./specforge/inference/sglang_patch_inventory.md)。

### 全链路（以离线 DSpark 为例）

```bash
# 1. 过滤：只留截断后仍有相邻两个可训练 token 的行（DSpark 锚点下限）
python scripts/filter_trainable_conversations.py \
  --input-path train.jsonl --output-path train_4096.jsonl \
  --tokenizer-path /path/to/target --chat-template qwen3.8 --max-length 4096

# 2. 抓特征（模板、max-length 必须和训练配方一致）
torchrun --standalone --nproc_per_node 8 scripts/prepare_hidden_states.py \
  --strategy dspark --target-model-path /path/to/target \
  --draft-model-config configs/qwen3.8-27b-dspark.json \
  --data-path train_4096.jsonl --output-path ./cache/hidden_states/run1 \
  --chat-template qwen3.8 --max-length 4096 --tp-size 8 \
  --sglang-attention-backend ascend --skip-vocab-mapping --minimum-valid-tokens 10

# 3. 训练：机器相关的字段一律用点号 override，不改 YAML
specforge train -c examples/configs/offline/colocated/qwen3.8-27b-dspark-npu.yaml --plan   # 先看进程编排
specforge train -c examples/configs/offline/colocated/qwen3.8-27b-dspark-npu.yaml \
  model.target_model_path=/path/to/target \
  data.hidden_states_path=./cache/hidden_states/run1 \
  output_dir=outputs/run1

# 4. 导出
specforge export --to hf --checkpoint outputs/run1/<ckpt> \
  --draft-config configs/qwen3.8-27b-dspark.json --output-dir outputs/run1/hf
```

每一步的参数分组、必须对齐的字段和常见坑见 **[scripts/README.md](./scripts/README.md)**，上机前务必过一遍。
建议在仓库根目录为每条产品线留自己的 `*_prepare_hidden.sh` / `*_train.sh` 封装，这些文件不进 git。

---

## 📚 文档导航

| 文档 | 内容 |
| --- | --- |
| [scripts/README.md](./scripts/README.md) | **作业手册**：抓特征 → 裁词表 → 训练 → 导出上机的完整流程、每个脚本的用途 |
| [examples/configs/README.md](./examples/configs/README.md) | 训练配方索引与命名规则，各目标模型配方的说明 |
| [docs/sections/basic_usage/training.md](./docs/sections/basic_usage/training.md) | 训练配置字段全集、方法 / 拓扑支持矩阵 |
| [docs/sections/basic_usage/data_preparation.md](./docs/sections/basic_usage/data_preparation.md) | 数据准备 |
| [scripts/gates/README.md](./scripts/gates/README.md) | 单样本过拟合端到端闸门 |
| [`my_docs/`](./my_docs) | 每次适配的过程记录与结论，按日期命名 |

`my_docs/` 里按主题挑重点：

- **DSpark 词表裁剪**：[端到端适配总结](./my_docs/2026-08-05_DSpark_VocabMapping_端到端适配总结.md)
- **Qwen3.6-27B**：[昇腾训练实践](./my_docs/2026-08-11_Qwen3.6-27B_DSpark_昇腾训练实践.md)、[训推一致性校验](./my_docs/2026-08-24_Qwen3.6-27B_DSpark_训推一致性校验.md)
- **DSpark online 训练**：[NPU 可行性](./my_docs/2026-08-10_DSpark_Online训练_NPU可行性与验证方案.md)、[tige 多节点实录](./my_docs/2026-08-13_DSpark_Online训练_tige多节点上机实录.md)、[稳定性治理](./my_docs/2026-08-17_DSpark_Online训练_稳定性治理.md)
- **DeepSeek-V4-Flash**：
  - [跨团队 wiki](./my_docs/2026-09-18_DeepSeekV4-Flash_DSpark_昇腾微调适配_wiki.md)
  - [微调适配合集（09-10 ~ 09-15）](./my_docs/2026-09-15_DeepSeekV4_DSpark微调适配/README.md)
  - [锚点 hidden 泄漏定位](./my_docs/2026-09-18_DeepSeekV4_DSpark_微调掉点定位_锚点hidden泄漏.md)
  - [vLLM-Ascend serving 核验](./my_docs/2026-09-01_DeepSeekV4_DSpark_vLLM-Ascend_serving核验与上机方案.md)
- **Qwen3.8-Flash-Next**：[SpecForge 适配报告](./my_docs/2026-10-09_Qwen3.8-Flash-Next_DSpark_SpecForge适配报告.md)、[vLLM 抓取接入记录](./my_docs/2026-10-13_Qwen3.8-Flash-Next_vLLM抓取接入SpecForge记录.md)
- **上游合并**：[0812 上游合入总结](./my_docs/2026-08-12_0812_upstream_全量合入总结与风险评估.md)

---

## 🧪 测试

```bash
python -m pytest tests
```

在没有 CUDA、没装 sglang 的机器上（比如 macOS），有 11 个测试文件因缺 sglang / triton /
yunchang 收集不到，另有二十多个用例因缺 CUDA、tiktoken、torchvision 失败，这些是环境问题。

此外有 10 个失败是**测试或代码本身的老问题**，与环境无关，1008 / 0922 分支上同样存在：

- `test_model_loading.py::TargetHeadOnlyLoadingTest` 4 个：测试配置 `hidden_size=4` 却用默认 32 个 attention head，新版 transformers 拒绝构造；
- `test_npu_portability.py::test_npu_init_uses_hccl_binding_and_npu_meshes`：mesh 断言仍是旧的二维形状；
- `test_dspark_vocab_mapping.py::test_reinstalling_a_mapping_invalidates_the_cached_head`：调用 `_pruned_head_state()` 漏传 `weight`；
- `test_schema.py` 2 个、`test_composition.py::test_disaggregated_vocab_mapping_is_provider_owned`、`test_example_draft_config_wiring.py` 1 个：断言与当前的校验规则 / 配方清单不一致。

判断某个改动有没有引入回归，应该对比改动前后的失败列表，而不是看失败总数。

---

## 🔧 上游 SpecForge 简介

SpecForge 是 SGLang 团队的投机解码训练框架，训练出的草稿模型可以直接用 SGLang 服务。
所有方法共用一个入口 `specforge train --config <recipe>.yaml`，在同一套运行时里支持本地离线训练和 server-only 的 online 分离式训练。

| 方法 | 说明 | 示例配方 |
| --- | --- | --- |
| **[EAGLE3](https://arxiv.org/abs/2503.01840)** | 基于特征的自回归草稿；可选 [LK loss](https://arxiv.org/pdf/2602.23881) | [Online](./examples/configs/online/disaggregated/external/qwen3-8b-eagle3.yaml) / [Offline](./examples/configs/offline/colocated/qwen3-8b-eagle3.yaml) |
| **[P-EAGLE](https://arxiv.org/abs/2602.01469)** | 并行 EAGLE | [Online](./examples/configs/online/disaggregated/external/qwen3-8b-peagle.yaml) |
| **EAGLE3.1** | 带 attention drift 的 EAGLE3 | [Online](./examples/configs/online/disaggregated/external/qwen3-30b-a3b-eagle3.1.yaml) |
| **[DFlash](https://arxiv.org/abs/2602.06036)** | 块并行草稿；可选 [D-PACE](https://arxiv.org/abs/2605.18810) | [Online](./examples/configs/online/disaggregated/external/qwen3-8b-dflash.yaml) / [Disaggregated](./examples/configs/online/disaggregated/external/qwen3-8b-dflash-1server-dp4.yaml) |
| **[Domino](https://arxiv.org/html/2605.29707v1)** | DFlash + GRU logit 修正 | [Online](./examples/configs/online/disaggregated/external/qwen3-8b-domino.yaml) / [Disaggregated](./examples/configs/online/disaggregated/external/qwen3-8b-domino-1server-dp4.yaml) |
| **[DSpark](https://arxiv.org/abs/2607.05147)** | 置信度调度的半自回归块生成 | [Disaggregated](./examples/configs/online/disaggregated/external/qwen3-4b-dspark.yaml) |

上游的文档、新闻与 SpecBundle 见 [上游仓库](https://github.com/sgl-project/SpecForge) 和
[官方文档](https://docs.sglang.ai/SpecForge/)。

## 致谢

感谢 SGLang / SpecForge 团队，以及上游 README 中致谢的 EAGLE 团队、NVIDIA、Google、美团与 Voltage Park。

## 📃 Citation

```bibtex
@article{li2026specforge,
  title={{SpecForge}: A flexible and efficient open-source training framework for speculative decoding},
  author={Li, Shenggui and Wang, Chao and Zhu, Yikai and Wang, Yubo and Yin, Fan and Shi, Shuai and Chen, Yefei and Dong, Xiaomin and Chen, Qiaoling and Pan, Jin and others},
  journal={arXiv preprint arXiv:2603.18567},
  year={2026}
}

@misc{specforge2025,
  title={SpecForge: Train speculative decoding models effortlessly},
  author={Shenggui Li, Yikai Zhu, Chao Wang, Fan Yin, Shuai Shi, Yubo Wang, Yi Zhang, Yingyi Huang, Haoshuai Zheng, Yineng Zhang},
  year={2025},
  publisher={GitHub},
  howpublished={\url{https://github.com/sgl-project/specforge}},
}
```
