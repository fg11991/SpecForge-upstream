# DeepSeek-V4-Flash DSpark 微调适配（2026-09-10 ~ 09-15）

分支 `dsv4-moe-dspark-trainable`。这批工作把 DSV4 DSpark 的离线微调从"数据渲染不对、多机 OOM"推进到
两机正常训练：约 9.5 秒/步，预计四五天训完。

## 文档索引

| 文档 | 内容 |
| --- | --- |
| `01_多数据集离线准备与官方encoder适配.md` | vLLM 同款 DSV4 encoder、loss mask 契约、多数据源 prepare、`--print-samples`、prepare 注意事项 |
| `02_离线特征磁盘估算与长度过滤.md` | `scripts/estimate_offline_storage.py`：按真实流程估盘、按文件分别设长度上限、写出过滤后的数据集 |
| `03_DSpark架构与上下文依赖分析.md` | 草稿模型是纯 128 窗口 SWA 的证据链、数值验证、可训练参数清单、维度说明、切分保存规则、speculators 参考 |
| `04_训练OOM定位_多机FSDP与DDP.md` | 7.44 GiB OOM 的根因（两机 FSDP）、FSDP 在 EP 下的正确性问题、DDP 方案与实测 |
| `05_checkpoint保存导出与优化器状态开关.md` | checkpoint 布局、两机 480 G 的来源、导出链路与内存、`training.save_optimizer_state` |
| `06_上机踩坑与诊断脚本.md` | 目录权限导致数据集为空、续行漏 `\` 导致参数丢失、诊断环境变量、样本统计脚本 |
| `07_冻结路由专家开关.md` | `training.dspark_finetune_scope`：冻结 routed experts（可选连同 router），实现、测试、显存/速度估算、验证方案 |

## 代码改动（按提交）

1. `feat: render DeepSeek-V4 data exactly as vLLM renders the served request`：`specforge/data/encoding_dsv4.py`、`DeepSeekV4Parser`
2. `feat: prepare offline features from several sources, each with its own loss mask`：`scripts/prepare_hidden_states.py`
3. `feat: estimate the disk an offline DSpark feature run needs`：`scripts/estimate_offline_storage.py`
4. `test: pin that the DeepSeek-V4 DSpark drafter reads only its window`：`ContextBeyondWindowTest`
5. `feat: let a checkpoint leave the optimizer state out`：`training.save_optimizer_state`
6. `feat: train DeepSeek-V4 DSpark with its routed experts frozen`：`training.dspark_finetune_scope`

## 当前可用流程

### prepare（单机 8 卡，TP=8）

```bash
torchrun --standalone --nproc_per_node=8 \
    scripts/prepare_hidden_states.py \
    --build-dataset-num-proc 64 \
    --target-model-path /dpc/hot/x00873006/DeepSeek-V4-Flash-0731-w8a8 \
    --data-path <全轮次监督的 jsonl ...> \
    --last-turn-data-path <只监督最后一轮的 jsonl ...> \
    --output-path <hidden 输出目录> \
    --cache-dir <cache 目录> \
    --chat-template deepseek-v4 \
    --max-length 16384 \
    --minimum-valid-tokens 10 \
    --batch-size 1 \
    --tp-size 8 \
    --strategy dspark \
    --draft-model-config configs/deepseek-v4-flash-dspark.json \
    --sglang-attention-backend ascend \
    --sglang-mem-fraction-static 0.9 \
    --trust-remote-code
```

- 先用 `--print-samples` 核对渲染。
- 超长数据先用 02 文档的脚本过滤。
- prepare 用 root 跑的话，训练前记得 `chown`（06 文档第 1 节）。

### 训练（两机 × 8 卡，EP=8，DDP）

环境变量和 CANN `source` 沿用原脚本。**每一行末尾的 `\` 都不能漏**：

```bash
torchrun \
    --nnodes "${NNODES}" \
    --node_rank "${NODE_RANK}" \
    --master_addr "${MASTER_ADDR}" \
    --master_port "${MASTER_PORT}" \
    --nproc_per_node "${NPROC_PER_NODE}" \
    -m specforge.cli train \
    --config "${REPO_ROOT}/examples/configs/deepseek-v4-flash-dspark-offline-npu.yaml" \
    "deployment.trainer.nnodes=${NNODES}" \
    "deployment.trainer.nproc_per_node=${NPROC_PER_NODE}" \
    "deployment.trainer.master_addr=${MASTER_ADDR}" \
    "deployment.trainer.master_port=${MASTER_PORT}" \
    "model.draft_model_config=${REPO_ROOT}/configs/deepseek-v4-flash-dspark.json" \
    "model.target_model_path=/dpc/hot/x00873006/DeepSeek-V4-Flash-0731-w8a8" \
    "model.draft_checkpoint_path=/dpc/hot/x00873006/DeepSeek-V4-Flash-0731-w8a8" \
    "data.hidden_states_path=<hidden 目录>" \
    "data.cache_dir=<cache 目录>" \
    "data.max_length=16384" \
    "output_dir=<输出目录>" \
    "training.save_optimizer_state=false" \
    "training.fsdp_sharding=NO_SHARD" \
    "training.log_interval=1" \
    "training.save_interval=100" \
    "training.grad_spike_skip=observe" \
    "training.grad_spike_warmup_steps=10" \
    "training.optimizer_cpu_offload=false" \
    "training.attention_backend=eager" \
    "training.num_anchors=512" \
    "training.objective_chunk_blocks=128" \
    "training.accumulation_steps=10"
```

- 训练总长度用 `training.max_steps` 或 `training.num_epochs` 按需设置；不设时 recipe 默认 `max_steps: 10000`、`num_epochs: 6`。
- 跑起来后确认 `global_samples_per_second × optimizer_step_time_s ≈ 20`，即两份数据并行。

### 导出

1. `resolve_training_state` 合并各 rank 的专家权重，见 05 文档第 3 节。
2. 再用 `scripts/export_dspark_ascend_w8a8.py` 打包成 W8A8，见 09-01 / 09-03 文档。

建议在不加载 torch_npu 的 CPU 环境导出，预留 100 GiB 以上主机内存。

## 已知未做的事

- FSDP 在 EP 下的四项问题（04 文档第 5 节）。在修好之前多机不要用 FSDP。
- 训练时只保留窗口内的行 / 先取窗口再做 `main_proj`，让显存不随 T 增长，也避免 last-turn 样本被截掉监督（03 文档第 5、7 节）。
- EP 下只由 draft-DP leader 保存优化器状态（05 文档第 5 节）。
- backward 耗时约为 forward 的 6~7 倍，还没拆分定位（04 文档第 6 节）。
- 冻结专家的开关已实现（07 文档），还没有上机实测显存/速度，也没有和全量版做 SpecAcc 对比。
- FSDP 修复排在冻结专家开关验证之后。冻结后可训练参数全部是复制参数，届时要重新评估 FSDP 的问题。
