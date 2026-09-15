# 训练 OOM 定位：多机 FSDP 与 DDP

- 日期：2026-09-14 ~ 09-15
- 结论一句话：固定申请 7.44 GiB 的 OOM 是**两机训练时 draft-DP 变成 2、模型被 FSDP 包装**造成的，
  和序列长度、anchor 数、chunk 都无关。两机改用 DDP（`training.fsdp_sharding=NO_SHARD`）后已正常训练。

---

## 1. 现象

- 配置：EP=8，`optimizer_cpu_offload=false`，eager 注意力，accumulation 10，61 GiB 的卡。
- step 1 正常完成，第 2 步的 `loss.backward()` 里所有 rank 同时 OOM：
  `Tried to allocate 7.44 GiB (60.96 GiB total capacity; 50.86 GiB already allocated ...)`。
- `num_anchors` 512→256、`data.max_length` 32768→16384、`objective_chunk_blocks` 128→64 分别减半，
  申请量始终是 7.44 GiB，已分配量也始终是 50.86 GiB。
- 单机 8 卡跑同样的数据 100 步不 OOM，峰值余量约 7 GiB。

## 2. 排查过程中排除掉的方向

| 假设 | 结论 |
| --- | --- |
| 序列太长 | 用 16384 重新 prepare 的数据单机能跑通；样本统计见 `06_上机踩坑与诊断脚本.md` |
| anchor 调小没用是 bug | 不是：实际 anchor 数是 `min(num_anchors, 该样本相邻监督对数)`，200 条里有 53 条不到 256 个，这类样本上 512 和 256 完全一样 |
| 反向必然出现的问题 | 不是。step 1 之后才炸，是因为 Adam 两个动量在第一次 `optimizer.step` 时才分配（约 22 GiB），把余量占掉了 |
| allgather 通信临时量 | 部分对：FSDP 前向确实会 all-gather 出 7.44 GiB 的完整参数，但申请失败的是反向的完整梯度缓冲区 |

## 3. 根因证据链

1. **昨天那次是两机。** step 1 指标 `global_samples_per_second × optimizer_step_time_s = 0.967 × 20.68 ≈ 20`，
   即每步 20 条样本 = batch 1 × accumulation 10 × 2 份数据并行（`controller.py:752-755`）。
2. **两份数据并行时模型会被包装。**
   - `distributed.py:187`：`draft_dp_size = world_size / EP = 16/8 = 2`；
   - `backend.py:155-159`：开了 EP 时，FSDP 用的是 draft-DP 组；
   - `backend.py:257-270`：只有这个组只有 1 个 rank 时才不包装。单机 8 卡正好是这种情况，所以单机没问题。
3. **默认走 FSDP，而且只有一个 FSDP 单元。**
   - `schema.py` 里 `training.fsdp_sharding` 默认是 `SHARD_GRAD_OP`；
   - DSV4 DSpark 故意没声明 `_no_split_modules`（`deepseek_v4_dspark.py:1167-1178`，原因见提交 `b71548e`），
     所以整个模型打成一个 FlatParameter。
4. **这个 FlatParameter 装了本 rank 的全部参数，包括冻结的。**
   - FSDP 只忽略外层包装模型上的 `lm_head` / `embed_tokens`（`backend.py:226-244`，7 月 16 日写的）；
   - 草稿模型自带的冻结 embed/head（`642c237` 引入，1.059B）、本 rank 负责的路由专家（2.416B）、
     复制参数（约 0.52B）全部被压了进去，合计 3.99B。
5. **反向时分配等大的未分片梯度缓冲区。** 3.99B × 2 字节 = **7.44 GiB**，只和参数量有关，所以调 anchor、长度、chunk 都没用。

## 4. 显存对比（每卡，GiB）

| 情况 | 峰值 | 结果 |
| --- | --- | --- |
| 单机不包装 | 约 54（实测余量约 7） | 能跑 |
| 两机 DDP | 实测峰值 51.24，余量约 9.7 | **能跑**，见第 6 节 |
| 两机 FSDP，理论情况（优化器状态也切分） | 约 43 | — |
| 两机 FSDP，昨天实际情况 | 50.86 + 7.44 > 61 | OOM |

- 本地两进程实验证实，FSDP 包装后再建优化器，fp32 master 权重确实只建了一半。
- 但真机上已分配 50.86 GiB 只有在优化器状态**没被切分**时才对得上：
  分片参数 3.72 + gather 出的完整参数 7.44 + master 10.93 + Adam 21.86 + 冻结表约 2 + 激活约 5 ≈ 51。
- 真机为什么没有切分**尚未查明**，可能和 NPU 镜像里 torch 版本的 FSDP 行为有关。

## 5. FSDP 在这个配方上的其他问题（除非修掉，否则多机不要用 FSDP）

1. **正确性问题：EP 梯度范数修正只接进了非分片分支。**
   - `a4549d8` 让梯度范数在 EP 组内按"rank 独有 / 各 rank 复制"分开聚合，保证 EP 组内裁剪系数一致；
   - 但 FSDP 分片分支在 `backend.py:401-406` 提前返回，范数只在 draft-DP 组内聚合；
   - 结果是：同一节点内 8 个 EP rank 的裁剪系数不同，复制参数（attention、mHC、路由器、共享专家）在第一次触发裁剪后就开始分叉。
     `max_grad_norm=5`，step 1 的 grad_norm 就是 10，第一步就触发了裁剪。
   - 复制参数的优化器状态去重（每卡 5.79 GiB）在 FSDP 分支里也没有生效。
2. **冻结 embed/head 进了扁平参数**，每次前向都要跨机 all-gather，反向还要给它们分配梯度缓冲区。
3. **整个模型一个 FSDP 单元**，每个 micro-batch 都要 gather 全部 7.44 GiB。
   每步跨机通信约 3.7 × 10 + 3.7 ≈ 40 GiB，是 DDP（约 5.5 GiB）的 7 倍左右。
4. **昇腾上出过 FSDP 梯度 inf/NaN，根因未找到。** `b71548e` 在单 rank 下发现：forward 逐位相同，但梯度
   经扁平梯度视图后出现 inf/NaN，最后只能靠"不包装"绕开。多机 FSDP 用的是同一套机制。
5. 8 月 12 日、8 月 18 日的文档都写明，多机分片、all-gather、跨 rank 梯度归约这条路径一期没有运行过。

如果以后要用 FSDP，至少要：
- 分片分支接上 EP 梯度范数修正和复制参数去重（正确性，必须修）；
- 把草稿模型的冻结表加入忽略列表；
- 查清优化器状态为什么没被切分；
- 在 NPU 上专门验证多机下梯度会不会 inf/NaN。

## 6. DDP 方案与实测

**配置**：两机加 `"training.fsdp_sharding=NO_SHARD"`，走 `backend.py:294-314` 的 DDP 分支
（`gradient_as_bucket_view=True`，进程组是 draft-DP 组）。

**为什么每个优化步只同步一次梯度也是精确的：**
- 前 9 个 micro-batch 在 `no_sync()` 里只在本地累加梯度（`backend.py:445-449`），第 10 个再做一次 all-reduce；
- 累积期间参数不变，求和与平均可以交换顺序，结果和每个 micro-batch 都同步完全相同；
- loss 已经乘了数据并行份数、除以两机合计的监督 token 数，抵消了 DDP 的平均，等价于按全部 token 加权；
- 每个 micro-batch 仍有一次标量 all-reduce（loss 分母）和节点内 EP 通信，都很小。

**DDP 下 EP 相关逻辑是一致的：**
- 梯度范数走 EP 修正分支；
- 复制参数只由 EP 组内的 owner 保存和更新，更新后在节点内广播；
- 路由器负载计数在 draft-DP 组内 all-reduce（`backend.py:467-474`）。

**实测（09-15，两机，开着 `SPECFORGE_STEP_PROFILE=1`）：**

| 项 | step 5 | step 6 |
| --- | --- | --- |
| loss / acc / tau | 0.769 / 0.770 / 4.45 | 0.830 / 0.759 / 4.39 |
| grad_norm | 3.24 | 9.08 |
| `global_samples_per_second × step_time` | 20.0 | 20.0 |
| 峰值显存 | 51.24 GiB（最高点在 `grads_to_master`，50.83） | 同 |
| forward / backward / optimizer | 2.9 / 19.1 / 0.26 秒 | 2.5 / 19.1 / 0.26 秒 |

- profile 模式会同步设备，拖慢速度。修正参数脚本（见 06 文档）后正式训练约 **9.5 秒/步**，预计四五天训完。
- backward 是 forward 的 6~7 倍，偏高，是后续提速的主要方向，还没拆分各部分耗时。

## 7. 当前可用的两机训练参数（摘要）

在 recipe `examples/configs/deepseek-v4-flash-dspark-offline-npu.yaml` 的基础上：

```text
"training.fsdp_sharding=NO_SHARD"
"training.optimizer_cpu_offload=false"
"training.save_optimizer_state=false"
"training.attention_backend=eager"
"training.num_anchors=512"
"training.objective_chunk_blocks=128"
"training.accumulation_steps=10"
"data.max_length=16384"
```

完整命令见本目录 `README.md`。
