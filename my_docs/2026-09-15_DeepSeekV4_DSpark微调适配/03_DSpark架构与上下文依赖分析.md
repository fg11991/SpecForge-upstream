# DeepSeek-V4 DSpark 架构与上下文依赖分析

- 日期：2026-09-15（第 6~8 节为同日讨论补充）
- 分支：`dsv4-moe-dspark-trainable`
- 对照的推理代码：
  - vLLM 0.27 快照 `3d04f15ac`（`/Users/wuyidong/projects/newly_job/vllm-workspace/vllm`）
  - vLLM-Ascend 0.27 快照 `dedbb34ac`（`/Users/wuyidong/projects/newly_job/vllm-ascend-workspace/vllm-ascend`）
- 模型：`DeepSeek-V4-Flash-0731-w8a8`（与 `deepseek-ai/DeepSeek-V4-Flash-DSpark` 同一模型，
  见 `compatibility_report_dsv4_dspark.md` 开头）

要回答的问题：DSpark 草稿模型是不是滑动窗口？别人说的 DSA "要用全部上下文"是怎么回事？
训练草稿模型到底需不需要完整上下文？

---

## 0. 结论

1. **目标模型 DSV4-Flash 是混合注意力。** 43 层里：
   - `compress_ratio=4` 的层（C4A）有 compressor 和 lightning indexer，从全部已压缩的历史里选 top-k。
     这就是 DSA（DeepSeek Sparse Attention）这一路，"要看全部上下文"说的是它。
   - `compress_ratio=128` 的层（C128A）只有 compressor，没有 indexer。
   - 每层都还有一个滑动窗口分支。
2. **DSpark 草稿模型的 3 个 stage 是纯滑动窗口。** 它们的 `compress_ratio` 是 0，
   没有 compressor，也没有 indexer。每个 draft block 只看两部分：
   - block 首位置之前紧邻的 `sliding_window=128` 个位置的 target hidden；
   - 本 block 自己的 5 个 token（block 内双向可见）。
3. **草稿模型对完整上下文的依赖，全部通过 target hidden 间接传入。** 位置 t 的 target hidden
   是目标模型带着 `[0, t]` 全部前缀算出来的，这一步在 prepare（SGLang 跑目标模型）时已经做完。
   草稿模型训练和推理时只读每个 block 前 128 行，不会重新计算全上下文。
4. **SpecForge 训练实现已经做了数值验证**，结果见第 4 节：
   - 窗口外的 target hidden、token id 怎么改，草稿输出和 loss 都逐位不变；
   - 把前缀整段裁掉、位置重新编号，草稿输出只差约 1e-6（RoPE 舍入误差），loss 逐位不变。

---

## 1. 目标模型 DSV4-Flash 的注意力

`compress_ratios` 是按层的数组。官方 `config.json` 共 46 项，对应 43 个 target 层加 3 个 DSpark stage：

| 层号 | `compress_ratio` | 结构 |
| --- | --- | --- |
| 0、1 | 0 | 只有滑动窗口 |
| 2..42 | 4 / 128 交替 | 4 = C4A（compressor + indexer）；128 = C128A（只有 compressor） |
| 43、44、45（DSpark） | 0 | 只有滑动窗口 |

这些值来自 `compatibility_report_dsv4_dspark.md:46`、`:136-139`，是对官方 config 和
safetensors header 的静态核验。报告里还有一条实测：147 个 `indexer` 张量全部在 `layers.*` 下，
`mtp.*`（DSpark）下一个都没有。**权重里根本没有草稿模型的 indexer 或 compressor。**

vLLM 里对应的代码：

- `vllm/models/deepseek_v4/attention.py:210-213`：`layer_id < num_hidden_layers` 时读
  `compress_ratios[layer_id]`，否则 `compress_ratio = 1`。
- `attention.py:277`：只有 `compress_ratio == 4` 才建 `DeepseekV4Indexer`。
- `attention.py:338-345`：只有 `compress_ratio > 1` 才建 `DeepseekCompressor`。
- `attention.py:319-325`：每层都建 `DeepseekV4SWACache(window_size=config.sliding_window)`，
  即所有层都有滑动窗口分支。
- `vllm/models/deepseek_v4/amd/rocm.py:85-86`：target 稀疏注意力 kernel 里，每个位置的可见集合是
  `topk_len = min((pos+1)//COMPRESS_RATIO, TOP_K)` 个压缩项，加上
  `swa_len = min(pos+1, WINDOW_SIZE)` 个窗口项。

**"DSA 要用全部上下文"的准确含义：** C4A 层的 indexer 要对全部已压缩的历史打分再选 top-k，
C128A 层要对全部压缩项做稠密注意力。所以**目标模型**的每个位置确实依赖完整前缀。
但这发生在目标模型里，也就是 prepare 阶段。

---

## 2. DSpark 草稿模型结构

| 项 | 值 | SpecForge 代码 | vLLM / 官方 |
| --- | --- | --- | --- |
| stage 数 | 3，层号 43/44/45 | `deepseek_v4_dspark.py:1190-1193` | `nvidia/dspark.py:107-111`（`layers.{num_hidden_layers + i}`） |
| 输入投影 | target 第 40/41/42 层 hidden（mHC 维求平均）拼接 → `main_proj` → `main_norm` | `:1241-1260` | `nvidia/dspark.py:143-149` |
| 注意力 | 64 个 query 头、1 个共享 latent KV、head_dim 512、partial RoPE 64、learned sink | `:349-386` | `attention.py:200-262` |
| 注意力范围 | **滑动窗口 128**，无 compressor / indexer | `:1188`、`:1294-1324` | 见第 3 节 |
| RoPE | 不用 YaRN，`rope_theta` 取基础值 | `:361-365` | 官方参考实现在 `compress_ratio == 0` 时关闭 YaRN |
| FFN | MoE：256 个路由专家选 6，加 1 个共享专家，中间维 2048 | `DeepseekV4MoE` | `deepseek-v4-flash-dspark.json` |
| 残差 | mHC，`hc_mult=4` | `DeepseekV4DSparkBlock` | `nvidia/dspark.py:201-224` |
| 并行 block | 5 个 token，block 内非因果 | `dspark_block_size=5` | `sparse_swa.py:481-491` |
| 头 | Markov head（rank 256）加 confidence head | `:1021-1081` | `nvidia/dspark.py:133-138` |

---

## 3. 为什么说草稿模型只看 128 个位置：证据链

### 3.1 vLLM

1. **建层时 `compress_ratio` 被置为 1。** `nvidia/dspark.py:107-111` 用前缀 `layers.{43+i}`
   建 `DeepseekV4DecoderLayer`。`attention.py:192` 从前缀解析出 `layer_id`，
   它不小于 `num_hidden_layers`，于是走 `attention.py:213`：`compress_ratio = 1`。
2. **没有 compressor 和 indexer，只剩 SWA cache。** 结合 `attention.py:277`、`:338`，
   这层只剩 `swa_cache_layer`：
   - `attention.py:534` 的注释写着 "SWA-only layer"；
   - `attention.py:655-659`：`compress_ratio <= 1` 时不申请压缩 KV cache。
3. **SWA cache 的规格是滑动窗口。** `v1/attention/backends/mla/sparse_swa.py:87-102`
   返回 `SlidingWindowMLASpec(sliding_window=window_size)`，KV cache 管理器只为窗口保留 block。
4. **context 只写进 SWA cache。**
   - `nvidia/dspark.py:151-181` `precompute_and_store_context_kv`：用 target hidden 投影出
     每层的 context KV；
   - `:228-292` `_insert_context_kv`：写入 `attn.swa_cache_layer.kv_cache`（`:240`）。
   - `nvidia/dspark.py:331-334` 声明草稿模型的 KV cache 层就是这些 SWA cache。
5. **draft block 的可见集合是"窗口 + 整个 block"。**
   `sparse_swa.py:795-837` `_compute_dspark_noncausal_swa_indices_kernel`：

   ```python
   prefix_len = seq_len - query_len
   start_pos = tl.maximum(prefix_len - window_size, 0)
   end_pos = seq_len
   ```

   query 是 `[prefix_len, seq_len)` 这 N 个 token。context 是 `[prefix_len-128, prefix_len)`，
   正好是 block 首位置之前的 128 个位置。索引宽度按 `window_size + num_speculative_tokens`
   向上对齐到 128 的倍数（`sparse_swa.py:487-491`），更早的位置不在索引里。

### 3.2 vLLM-Ascend

1. **建层。** `vllm_ascend/models/deepseek_v4/dspark.py:137-145` 用前缀 `mtp.{idx}`
   建 `DeepseekV2DecoderLayer(is_draft_layer=True)`。
2. **层号映射。** `vllm_ascend/utils.py:87-100` `extract_dsv4_layer_index`：前缀里带 `.mtp.` 时
   返回 `num_hidden_layers + idx`，即 43/44/45。
3. **取压缩比。** `vllm_ascend/utils.py:110-115` `get_dsv4_compress_ratio`：返回
   `compress_ratios[43..45]`，官方值是 0；config 里没有这一项时也返回 0。
4. **建注意力模块。** `vllm_ascend/models/deepseek_v4/model.py:519-589`：
   - `compress_ratio > 1` 才建 `Compressor`；
   - `== 4` 才建 `DeepseekV4Indexer`；
   - `:553` 另外显式排除了 `.mtp.`；
   - `:591-597` 所有层都建 `AscendDeepseekV4SWACache(window_size=config.sliding_window)`。
5. **context 写入与 KV cache。** `dspark.py:239-253` 只写 SWA cache；`:198-199` 声明草稿模型的
   KV cache 层就是这些 SWA cache。
6. **可见范围。** `vllm_ascend/attention/dsa_v1.py:279-309` `build_dspark_swa_indices`：
   `start_pos = (prefix_lens - window_size).clamp(min=0)`，与 vLLM 的 kernel 相同。

### 3.3 SpecForge 训练实现

`specforge/modeling/draft/deepseek_v4_dspark.py`：

- `:1187-1188`：`draft_position_offset = 1`，`fixed_context_window = sliding_window`（128）。
- `:1294-1303`：`anchors = draft_positions[..., 0] - 1`，
  `context_indices = anchor + arange(1-window, 1)`，即 `[anchor-127, anchor]`。
  block 的位置是 `anchor+1 .. anchor+5`，所以 context 同样是 block 首位置之前的 128 个位置，
  与推理侧一致。
- `:1321-1324`：用 `index_select` 只取这 128 行，后面 3 个 stage 的注意力只看
  `window + block_size` 个 KV（`:1370-1373`）。

**注意一处浪费：** `_project_target_hidden`（`:1241-1260`）在取窗口之前，
先对整条序列的 target hidden 做了 `main_proj`，这是全长 T 的计算和激活。结果上只用到窗口内的行，
但显存和算力是按 T 付的（见第 5 节）。

---

## 4. 数值验证

第 3 节的推理侧证据来自代码阅读。训练侧用单测直接做了数值验证：
`tests/test_modeling/test_deepseek_v4_dspark.py` 里的 `ContextBeyondWindowTest`。

tiny 配置：`sliding_window=8`、block 5、hidden 16、4 个专家，随机权重，CPU。
"读哪些行"是由 gather 和 mask 决定的结构性质，与权重取值无关，所以随机权重足以说明问题。

| 测试 | 做法 | 结果 |
| --- | --- | --- |
| `test_rows_before_the_window_do_not_change_the_output` | 窗口之前的 target hidden 全部换成 ×100 的随机数 | 草稿输出**逐位相同**（`atol=0`） |
| `test_a_row_inside_the_window_does_change_the_output` | 只给窗口内第一行加 1 | 输出变化大于 1e-4（证明上一条测试确实生效） |
| `test_dropping_the_prefix_and_renumbering_positions_matches` | L=512，裁掉窗口之前的全部行，位置从 0 重新编号 | 最大差小于 1e-5（实测约 5e-7） |
| `test_objective_ignores_tokens_a_window_before_supervision` | 走完整 `OnlineDSparkModel` loss；监督从位置 30 开始；把 30-8 之前的 input_ids、hidden、target_last_hidden 全部打乱 | loss **逐位相同**；把这段直接裁掉，loss 也相同 |

补充实测（未写成测试）：L = 40 / 4096 / 32768 时，裁掉前缀并重新编号，输出差都在 1e-6 量级
（float32 下 7e-7 / 5e-7 / 1e-6）。

- 差异来源是 RoPE 在不同绝对角度下的舍入。数学上，q/k 旋转和输出的逆旋转只和相对位置有关，所以没有实质差别。
- 注意：训练实现从 draft 的 `position_ids` 反推 context 下标，所以"裁掉前缀但保留原绝对位置"不能直接传进现有接口。

运行：

```bash
python -m pytest -q tests/test_modeling/test_deepseek_v4_dspark.py -k ContextBeyondWindow
```

**这些测试没有覆盖的：**

- 推理侧（vLLM / vLLM-Ascend kernel）没有做数值实验，结论来自第 3.1、3.2 节的代码阅读。
- 训练与推理在 anchor token 放在哪个位置上的逐位对齐，在 2026-08-12 训练适配文档
  （"position offset 改为官方的 anchor+1…anchor+5"）和 2026-09-01 / 09-03 的 serving 核验中处理过，本文不重复。

---

## 5. 对训练的含义

1. **prepare 的 `--max-length` 决定 target hidden 能覆盖多长。** 位置 t 的 hidden 只依赖
   `[0, t]` 这段前缀，截掉尾部不影响前面位置的正确性。但被截掉的监督 token 就没有 hidden 可用了。
2. **训练的 `data.max_length` 不影响任何位置的计算正确性。** 它只决定哪些位置能当 anchor。
   - 按 512 个 anchor 算，一条上万 token 的全轮次样本，可选位置远多于 512，截短基本不损失；
   - 但现在的截断保留开头（`dflash_family_data.py:62` 的 `[:max_len]`）。last-turn 样本的监督在
     末尾，一截就全没了，这就是之前"two consecutive supervised tokens"报错的原因。
3. **可做的优化（尚未实现）：** 训练时只保留"第一个监督位置之前 128 个 token 到序列末尾"这段，
   或者先取窗口再做 `main_proj`。第 4 节已经证明两种做法都与全长等价。好处有两个：
   - 32k 样本和 4k 样本的显存几乎一样，full-T 的 `main_proj` 激活、hidden 上卡、mask 构造都不再随 T 增长；
   - last-turn 样本不会再因为截断丢掉监督。

   实现时要么接受约 1e-6 的 RoPE 舍入差（重新编号），要么给 context 下标和位置编号分开传。
4. **与 2026-09-14 的训练 OOM（固定申请 7.44 GiB）无关。** 那次 OOM 是两机训练时模型被 FSDP 包装造成的，
   和序列长度无关，定位过程和结论见 `04_训练OOM定位_多机FSDP与DDP.md`。第 3 点的优化仍然有价值，
   它能去掉随 T 增长的那部分显存。

---

## 6. 可训练参数清单（按真实配置在 meta 设备上逐项统计）

草稿模型共 20.90B 参数。冻结的只有草稿模型自己的 `mtp.0.embed` 和 `mtp.2.head`（合计 1.06B），
其余 19.85B 全部参与训练。下表为 3 个 stage 合计：

| 模块 | 参数名 | 参数量 | 作用 |
| --- | --- | ---: | --- |
| 路由专家 | `ffn.experts.*.w1/w2/w3`，每 stage 256 个 | 19,327M（97.4%） | MoE 主体，每个 token 选 6 个。EP=8 时每卡只放 1/8 |
| 注意力 query | `attn.wq_a`、`attn.q_norm`、`attn.wq_b` | 113M | |
| 注意力 key/value | `attn.wkv`、`attn.kv_norm` | 6.3M | **key 和 value 是同一个投影**，不能只改 K 不改 V |
| 注意力输出 | `attn.wo_a`、`attn.wo_b` | 201M | 64 头拼成的 32768 维投回 4096 维 |
| 共享专家 | `ffn.shared_experts.w1/w2/w3` | 75.5M | 每个 token 都经过 |
| Markov head | `markov_head.markov_w1/w2` | 66.2M | block 内按上一个草稿 token 给 logits 加偏置 |
| 输入投影 | `main_proj`（stage 0） | 50.3M | 12288 维 target hidden 投到 4096 维 |
| 路由器 | `ffn.gate.weight` | 3.15M | 给 256 个专家打分 |
| mHC | `hc_attn_*`、`hc_ffn_*`、`hc_head_*` | 2.4M | 4 条残差流的混合 |
| norm、sink、confidence head | 各 RMSNorm、`attn.attn_sink`、`confidence_head.proj` | 约 0.03M | |

另有路由器偏置缓冲区 `ffn.gate.bias`（无辅助损失的负载均衡）：它不走梯度，每个优化步按专家被选中的
次数更新（`deepseek_v4_dspark.py:669-681`）。

**只调 qk 与全参的对比（讨论过，未实现）：**
- **可训练参数量**：qk 约 0.12B，全参 19.85B。
- **每卡显存**：qk 方案的优化器状态和梯度只有约 1.6 GiB（全参要约 38 GiB）。激活值基本不变，因为反向仍要穿过所有 stage。
- **并行方式**：专家冻结后没有优化器状态，有机会用 EP=1 加每节点 8 路数据并行，吞吐可能是 EP=8 的数倍。
  单卡估算约 49 GiB，需要实测。
- **表达能力**：小很多，改不到 MoE、`main_proj`、Markov head。
- **建议**：真要做，至少一起训 confidence head，并把 `router_bias_update_rate` 设为 0。
- **代码现状**：目前没有"只训练部分参数"的开关。

---

## 7. 张量维度与"切分保存 hidden"是否可行

**维度含义：**

| 维度 | 值 | 含义 | 存盘 |
| --- | --- | --- | --- |
| T | 样本长度 | token 行数 | 是 |
| hidden_size | 4096 | 每个 token 的向量宽度 | 是（列数） |
| 采集层 | 3 层 | 第 40/41/42 层拼接，得到 12288 列 | 是 |
| hc_mult | 4 | mHC 并行残差流，采集时取平均 | 否 |
| 注意力头 / head_dim | 64 / 512 | 只在注意力内部临时存在 | 否 |
| window / block / anchor | 128 / 5 / ≤512 | 草稿训练时每个 anchor 取 128 行窗口 | 否 |

模型里只有注意力会跨行读数据。`main_proj`、norm、MoE、各种 head 都是逐行计算。目标模型的注意力读完整前缀，
所以 prepare 必须整条跑；草稿模型的注意力只读 128 行，所以训练时只需要窗口内的行。

**切分保存的两种做法：**
- **先切文本、再分段跑目标模型**：错误。后面段的 hidden 缺少前文信息，和 serving 不一致。
- **整条跑完目标模型、再按行切 hidden 保存**：可行，但边界要处理，否则训练代码**不报错、悄悄算错**：
  1. 每份开头多带 127 行，并把这些行的 `loss_mask` 置 0，只作上下文。
     否则窗口越界的部分会被 `context_valid` 屏蔽掉，anchor 实际看到的上下文不足 128 行。
  2. 每份结尾多带 5 行。
     否则超出末尾的 label 会被 `eval_mask` 丢掉，而且因为 `cumprod`，该 block 后面的位置全部不计入。
  3. 结尾这 5 行会在相邻两份里各被选作 anchor 一次，重复计算。
     每个边界最多 4 个 anchor，可以忽略；想完全精确，就需要单独的 anchor mask。
  4. 位置从 0 重新编号没关系，只有约 1e-6 的舍入差。
  5. 切成多份后，每份各抽 512 个 anchor，长样本在训练里的权重会上升。

  切分规则：步长 S 时，第 k 份负责 anchor 位置 `[kS, (k+1)S)`，保存 `[kS-127, (k+1)S+5)` 这些行。

**"只存需要的行"**：
- hidden_states 需要所有 anchor p 对应的 `[p-127, p]` 的并集；
- target_last_hidden_states 需要 `[p, p+4]` 的并集；
- last-turn 轨迹通常只剩百分之几。

以上两种做法都未实现。

---

## 8. 业界参考：speculators 仓库怎么处理长上下文

对照本地的 `github_projects/job/speculators`，结论是**没有专门的长上下文方案**：

- `--total-seq-len` 默认 8192，DSpark 示例脚本都是 8192。超长样本在 collate 时直接截断，
  短样本用 LPT 算法打包进同一行，用 `document_ids` 隔开。
- 注意力用 flex attention 的稀疏 BlockMask，DSpark/DFlash 默认所有层滑动窗口 2048；`--max-anchors` 默认 3072。
- 他们自己的总结文档写明：显存大头是 `[anchors·block, vocab]` 的 logits 和 TV loss。
  verifier logits 在整条序列上算，32k 时约 8 GiB；activation checkpointing、分块 loss、只在 anchor 位置算
  logits 这三项都"尚未开发"。

SpecForge 在这方面反而更省：只取 128 行窗口、objective 分块计算、teacher logits 只在 anchor 位置算。
