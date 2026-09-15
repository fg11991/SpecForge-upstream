# checkpoint 保存、导出与 `training.save_optimizer_state` 开关

- 日期：2026-09-15
- 代码：`specforge/training/controller.py`（`save_checkpoint`）、`specforge/training/checkpoint.py`、
  `specforge/export/checkpoint_io.py`、`specforge/training/backend.py`（`state_dict`）
- 测试：`tests/test_runtime/test_checkpoint_resume.py`、`tests/test_training/test_dspark_expert_parallel_checkpoint.py`

---

## 1. 保存逻辑

每次保存写一个 `{run_id}-step{N}/` 目录：

| 文件 | 谁写 | 内容 |
| --- | --- | --- |
| `training_state.pt` | 全局 rank 0 | 草稿模型中**路由专家以外**的权重、step/epoch 计数、resume 契约字段、`optimizer_state_saved` |
| `training_state_rank{r}.pt` | 每个 rank | 本 rank 的优化器状态（fp32 master、Adam 两个动量、scheduler）、RNG、本 rank 负责的路由专家权重 |

- **优化器状态**：开了 EP 时每个 rank 都各存一份（`optimizer_state_is_replicated` 只在"DDP 且 EP=1"时为真）。
- **专家权重**：DDP 下只有每个 draft-DP 组的 0 号 rank 保存（`backend.py:512-519`）。两机时就是节点 0 的 rank 0–7。
- **写盘流程**：先写 `.tmp` 再 `os.replace`，所有 rank 在 barrier 处等待保存完成；训练结束时的最后一次保存是无条件的。

## 2. 为什么单机约 240 G、两机约 480 G

每个 rank 的大小（EP=8）：
- master + Adam：每参数 12 字节 ×（2.416B 路由专家 + 约 0.065B 分到的复制参数）≈ 27.7 GiB；
- 专家权重：bf16 2.416B ≈ 4.5 GiB。

| | 单机 | 两机 DDP |
| --- | --- | --- |
| 优化器状态 | 8 × 27.7 | **16 × 27.7** |
| 专家权重 | 8 × 4.5 | 8 × 4.5 |
| 合计 | 约 260 GiB | 约 480 GiB |

节点 1 的 8 份优化器状态和节点 0 对应 rank 的**逐位相同**：
- 同一个 draft-DP 组里的两个 rank 负责同一批专家；
- DDP 同步后梯度相同，EP 组内的裁剪系数也相同；
- 复制参数的 owner 划分是确定性的。

所以这 8 份纯属重复。

## 3. 导出

调用链 `resolve_training_state` → `consolidate_draft_state`：

1. 读 `training_state.pt`；
2. 用 `mmap` 打开每个 rank 文件，**只取 `draft_state_dict`**（9 月 11 日 `99c5817`），优化器状态不会被读入；
   专家权重为 `None` 的 rank 文件直接跳过；
3. 检查 3 个 stage × 256 个专家是否齐全，缺一个就报错。

- 两机 checkpoint 可以正常导出，实际读取量和单机相同。已补测试覆盖"只有 draft-DP leader 带专家"的布局。
- 主机内存峰值约 80 GiB：合并后的权重字典约 39 GiB，加上 `materialize_draft` 再建的 bf16 模型约 39 GiB。
- **注意 mmap 可能不生效**：torch_npu 替换过的 `torch.load` 可能拒绝 mmap，这时会退回完整读取每个 rank 文件，
  而且只打 debug 日志。建议在不加载 torch_npu 的纯 CPU 环境导出。
- 之后用 `scripts/export_dspark_ascend_w8a8.py` 重新打包成 vLLM-Ascend 能用的 W8A8 目录（见 09-01 / 09-03 文档）。

## 4. 新开关 `training.save_optimizer_state`（提交 "feat: let a checkpoint leave the optimizer state out"）

| | `true`（默认，原行为） | `false` |
| --- | --- | --- |
| 优化器状态 | 保存 | 不保存，也不调用优化器的 `state_dict()`（否则每 rank 要把约 9 GiB 的 master 权重拷到主机内存） |
| 草稿权重、计数、RNG | 保存 | 保存 |
| 两机每次保存 | 约 480 GiB | 约 40 GiB |
| export | 可以 | 可以 |
| `model.draft_checkpoint_path` 起新训练 | 可以 | 可以（已用两机布局实测加载） |
| `training.resume_from` 续训 | 可以 | **直接报错拒绝** |

- 拒绝续训的原因：没有优化器状态时，"续训"会在恢复的 global_step 上把 AdamW 和 warmup 从头开始，
  看起来像接着训，实际是另一次训练。
- 实现：
  - 配置项在 `schema.py`；
  - 经 `assembly.py` / `disaggregated.py` → `launch.py` → `Trainer` → `TrainerController` 传入；
  - `backend.state_dict(include_optimizer=False)` 不构建优化器状态；
  - rank 0 写入 `optimizer_state_saved`，`trainer.py` 的 resume 分支据此拒绝。
  - 旧 checkpoint 没有这个字段，行为不变。
- 当前训练只为评测、不打算断点续训，所以用的是 `false`。

## 5. 未实现的改进

- **EP 下只让每个 draft-DP 组的 0 号 rank 保存优化器状态**：两机可以保住续训能力，同时降到约 260 GiB。
  续训时从 `rank % mp_size` 的文件读取即可，参照 `trainer.py:359-376` 读专家权重的回退逻辑。
- **保存耗时**：每次写几百 GiB 到 NFS，所有 rank 都在 barrier 等待。`save_interval` 不宜太小。
