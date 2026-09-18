# DeepSeek-V4 DSpark 微调掉点定位：训练时读到了锚点自己的 target hidden

- 日期：2026-09-18
- 分支：`0917-dspark-trainable`（`origin`）
- 修复提交：`c591c2a fix: align DeepSeek-V4 DSpark training blocks with the serving query block`
- 核对的 serving 源码：`vllm-ascend@dedbb34`、`vllm@3d04f15`（本地 checkout）
- 相关文档：[09-03 微调权重上机定位](2026-09-03_DeepSeekV4_DSpark_微调权重上机_定位记录与结论.md)、
  [09-15 微调适配](2026-09-15_DeepSeekV4_DSpark微调适配/README.md)

---

## 0. 结论先行

1. **根因是训练逻辑，不在导出、prepare 或数据。** SpecForge 训练 DSV4 DSpark 时，每个 block 的上下文窗口是
   `[a-127, a]`，包含了**锚点 a 自己的 target hidden `h_a`**，block 的位置也比 serving 多了 1。
   serving 时这一行根本不存在，而它正是 target 预测 `x_{a+1}`（槽位 0 的标签）所用的那个状态，等于把答案交给了学生。
2. **现象对得上。** 微调越久，草稿模型越依赖这一行。训练指标一路上涨，serving 却全面掉点：gsm8k 从 59.0 掉到 35.6，
   领域测试集也掉了约 20 个点。
3. **已修复并在训练侧确认。** 修复后用学习率约等于 0 的前向做对照：官方权重约 0.65，并且不再"极小学习率下快速上涨"；
   旧的 step5000 只有约 0.45。训练侧的顺序和 serving 变得一致。
4. **还缺最终验证。** 需要用修复后的代码重训，并在 serving 上确认结果不低于官方的 59.0。
5. **prepare 的 hidden 数据不用重做。** 修复只改了训练前向。

---

## 1. 现象

430k 数据（约 300k 通用、130k 电信领域和轨迹数据），两机 EP=8 DDP，学习率 2e-4（warmup 到约 1616 步），
训练到 step5000。评测用 nothink、`num_speculative_tokens=5`。

| | pos0 | pos1 | pos2 | pos3 | pos4 | avg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 官方权重（serving，gsm8k） | 85.7 | 71.7 | 57.1 | 45.7 | 34.5 | **59.0** |
| step5000（serving，gsm8k） | 58.6 | 45.5 | 33.5 | 24.1 | 16.4 | **35.6** |

领域测试集上是同样的趋势，avg 也掉了约 20 个点。

同一次训练的训练侧日志却是另一个方向：

| | lr | pos0 acc | pos1 | pos2 | pos3 | pos4 | ce_pos0 | tau_probabilistic | teacher_agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| step 10 | 1.4e-6 | 72.5 | 69.9 | 62.7 | 55.8 | 50.1 | 1.27 | 3.23 | 0.63 |
| step 50 | 6.3e-6 | 83.2 | 75.1 | 66.1 | 58.8 | 51.4 | 0.60 | 3.72 | 0.68 |
| step 5000 | 1.96e-4 | 89.6 | 81.7 | 74.8 | 69.5 | 64.2 | 0.35 | 4.27 | 0.77 |

训练指标涨、serving 跌。5000 步 × 累积 8 × 2 路数据并行，约 8 万条样本，还不到 430k 的一个 epoch。
所以训练指标基本就是同分布留出集上的表现，这不是过拟合，也不是遗忘：领域测试集也掉了。

---

## 2. 定位过程

用户最初给了四个怀疑方向：导出、训练集、prepare hidden、训练逻辑。逐个排除如下。

### 2.1 导出：排除

对 step5000 的 **BF16 导出目录**跑 `scripts/compare_draft_to_official.py`：

- 所有大矩阵的 `relative_l2` 都均匀落在 0.10~0.22，包括各 EP rank 上的专家 0/32/64/…/255。
  没有任何张量接近 1.41（错位或随机时应有的值），说明 EP 合并和导出都没有映射错误；
- `mtp.0.embed.weight` 和 `mtp.2.head.weight` 与官方逐位相同（`relative_l2 = 0`），和冻结的设定一致。

**坑**：第一次是对 **W8A8 目录**跑的，得到 `relative_l2` 几百、`draft_absmax = 127`。原因是这个脚本只对官方那一侧做反量化，
draft 那一侧直接读了 int8 码值。**这个脚本必须对 BF16 导出目录跑。**

09-03 已经证明"W8A8 导出器 + 独立 draft 目录 + serving"这一段无损：官方权重走完整条链路后是 55.5%，基线是 55.4%。

### 2.2 prepare hidden：代码层面和 serving 一致

DSV4 每层的残差是 4 路 mHC 流，drafter 的 `main_proj` 吃的是 3×4096，所以关键是"每层取哪个 4096 维表示"。以下四份实现逐一核对：

| 实现 | 位置 | 定义 |
| --- | --- | --- |
| vLLM（NVIDIA） | `vllm/models/deepseek_v4/nvidia/model.py:1175-1183` | `idx+1 in aux_layers` 时，对 `mhc_post` 后的 4 路流求 `mean(dim=1)` |
| vLLM-Ascend | `vllm_ascend/models/deepseek_v4/model.py:887-888` | 同上 |
| 上游 sglang 原生 DSpark 捕获 | `deepseek_v4.py`（5b60b7c） | 层输出经 `hc_post` 补齐后求 `mean(dim=1)` |
| 我们的 sglang 补丁 | `patches/sglang/v0.5.14/apply_deepseek_v4_capture.py` | 同上，layer id 不加 +1，捕获时屏蔽 `hidden_states_before_norm` |

vLLM 用 `dspark_target_layer_ids + 1` 作为 aux 层号，再配合 `idx + 1` 比较，所以最终取的就是第 40/41/42 层的输出，四份一致。

teacher 那一侧：`last_hidden_states` 是 `norm(hc_head(...))` 之后的张量，teacher 头是 target 自己的 `head.weight`，两者配套。

上游 [sgl-project/SpecForge#798](https://github.com/sgl-project/SpecForge/pull/798) 训练的是从零开始的 5 层 Qwen-GQA 草稿模型，对这次的问题帮助不大。
它唯一相关的一点是"sglang 的 `hidden_states_before_norm` 会覆盖 aux 拼接结果"，我们的补丁第 4 条已经处理了。
退一步说，如果真被覆盖了，特征会变成 16384 维，训练会直接因为维度不对而报错。

### 2.3 关键线索：学习率极小时 pos0 就大幅提升

step 10→50 期间学习率只有 1e-6~6e-6，Adam 每步的位移约等于学习率，40 步里参数几乎没动。
但 pos0 准确率却从 72.5% 涨到 83.2%，`ce_position_0` 从 1.27 减半到 0.60，而 pos1~4 几乎不动。

正常学习不会在这么小的学习率下 40 步就有这种变化，更像是训练里存在一个**只作用于 pos0、而且一学就会的系统性信号**。
于是去逐位核对训练和 serving 的 block 约定。

### 2.4 serving 的约定

vLLM-Ascend `vllm_ascend/ops/triton/spec_decode/utils.py`（DSpark 的 inputs kernel，`SAMPLE_FROM_ANCHOR=True`）：

- `:143` 上下文取到 `last_pos`，也就是最后一个已验证 token 的位置 p；
- `:147` `query_pos = last_pos + 1 + q_idx`，query block 占位置 p+1..p+5；
- `:166` 槽位 0 放 bonus token，其余槽位放 mask token；
- 5 个槽位都要采样，`sample_pos = query_pos + 1`，分别预测 `x_{p+2}..x_{p+6}`。

vLLM 的 `vllm/v1/worker/gpu/spec_decode/dspark/speculator.py:10-17` 注释写得更直接：
"Anchor-as-first-prediction … the anchor predicts the first draft token … anchor is the bonus token"。

bonus token 是 target 在位置 p 上的输出，target 还没在它上面跑过，所以**上下文里不可能有 bonus 位置的 hidden**。

### 2.5 训练的约定（修复前）

记锚点为 a，也就是 serving 的 bonus 位置，a = p+1：

| | serving | SpecForge 训练（修复前） |
| --- | --- | --- |
| 槽位 0 的 token | `x_a`（bonus） | `x_a`，一致 |
| markov 的 prev token | `x_a, x_{a+1}, …` | 一致 |
| 各槽位的标签 | `x_{a+1}..x_{a+5}` | 一致 |
| 能读到的 target hidden | `≤ a-1` | **`[a-127, a]`，包含 `h_a`** |
| block 的位置 | `a..a+4` | **`a+1..a+5`** |

训练流程本身（锚点采样、噪声块、标签、损失）由 `dflash_family_model.py` 实现，Qwen 和 DSV4 共用，
这部分没有问题。偏差出在**草稿模型内部"每个 block 能看 target hidden 的哪几行"**，这一步两个模型各自实现：

- **Qwen（`DSparkDraftModel`）**：K/V 是整条序列的 target hidden 与全部噪声 token 的拼接，
  由框架传入的 dense mask 决定每个 query 能看哪些 key（`context_limit = anchor + int(include_anchor_context)`，
  默认不包含 anchor）。
- **DSV4（`DeepseekV4DSparkDraftModel`）**：dense mask 放不下。512 个 anchor × 5 = 2560 个 query，
  key 约 16384 + 2560，64 个头，分数矩阵约 31 亿元素，fp32 约 12 GiB（单个 stage、单次前向，估算）。
  所以 DSV4 模型在 forward 里按位置自己算出每个 block 的 128 行窗口，用 `index_select` 取出来，
  对每个 block 做 `[5, 128+5]` 的小注意力。**能看哪几行因此由模型里的窗口公式决定**，
  框架那张 mask 在 DSV4 里只用来判断 block 是否有效。

修复前 DSV4 有三处覆盖，作用各不相同。以 a = 100、窗口 128 为例：

| # | 位置 | 修复前 | 作用 |
| --- | --- | --- | --- |
| ① | `__init__`：`include_anchor_context = True` | 框架的 mask 包含 a | 只影响 block 是否有效，**不改变实际读哪几行**；它与 ③ 配套，所以测试看不出矛盾 |
| ② | `__init__`：`draft_position_offset = 1` | block 位置 101..105 | **位置编号多 1**，影响 RoPE；forward 里 `anchors = draft_positions[..., 0] - offset` 再反推回 100 |
| ③ | forward：`offsets = arange(1 - window, 1)` | 窗口 [-27, 100] | **泄漏的直接来源**：上界包含 a。offset 即使本来是 0，只要这个公式不改，照样读到 `h_a` |

`h_a` 是 target 用来预测 `x_{a+1}` 的状态，把它交给学生，就等于告诉学生槽位 0 的答案。
而且知道了 `x_{a+1}`，后面各槽位也跟着变容易。

这也解释了为什么官方权重在旧约定下还有 72.5%：token、标签、prev token 都是对的，只是多了一行、位置偏了 1，所以官方权重不至于完全失效。
但微调会迅速学会利用这一行，这正对应 2.3 里的"40 步猛涨"。

这个约定来自 08-12 适配时对官方结构的理解（"query 可以看 anchor""position offset 改为 anchor+1…anchor+5"）。
当时没有逐位对照 serving 的 kernel，现有测试也只钉住了 SpecForge 自己的约定。

---

## 3. 修复

提交 `c591c2a`：

- `specforge/modeling/draft/deepseek_v4_dspark.py`
  - `include_anchor_context = False`，`draft_position_offset = 0`，并在注释里写明对齐的是 serving 的哪条约定；
  - 上下文窗口从 `[a-127, a]` 改为 `[a-128, a-1]`（`offsets = arange(-window, 0)`）。
- `specforge/algorithms/common/dflash_family_model.py`
  - dense mask 分支改为按 `fixed_context_window` 判断，`include_anchor_context` 取模型自己的设置。
    DSV4 的 dense mask 只用来判断 block 是否有效。
- `tests/test_modeling/test_deepseek_v4_dspark.py`
  - 新增 `test_training_blocks_line_up_with_the_serving_query_block`：从 `OnlineDSparkModel` 端到端检查三件事：
    block 位置从锚点开始、标签从 a+1 开始、把锚点及之后的所有 target 行改成 100 倍随机数后输出**逐位不变**。
    **这条测试在旧代码上会失败**；
  - 新增 `test_the_anchor_row_is_never_read`，并把原有窗口测试更新到新约定；
  - 本地 `tests/test_modeling`、`tests/test_algorithms`、`tests/test_training` 共 205 个测试全部通过。

prepare 的 hidden 数据不受影响，不用重做。

---

## 4. 验证结果

对照实验：在原训练命令基础上改为 `training.learning_rate=1e-12`、`warmup_ratio=0`、`max_steps=30`、`log_interval=1`，
draft config 里 `router_bias_update_rate=0`。两次运行的 seed 相同，所以数据也相同：

| | 修复前的对齐 | 修复后的对齐 |
| --- | --- | --- |
| 运行 1：官方权重 | step10 为 0.62（pos0 0.725），学习率 1e-6 级时 40 步内快速上涨 | **约 0.65 上下徘徊，不再上涨** |
| 运行 2：step5000 | 0.76（pos0 0.896） | **约 0.45** |
| 两者顺序 | step5000 > 官方，和 serving 相反 | step5000 < 官方，**和 serving 一致** |

（修复后两列是用户报告的训练侧准确率，取 30 步内的大致水平。）

解读：

- 运行 1 不再上涨，说明修复前的"极小学习率下猛涨"确实来自泄漏；
- 运行 2 在修复后的前向下掉到官方以下，说明 step5000 学到的正是那条泄漏捷径，一旦拿走就比官方还差。
  训练侧 0.45/0.65 ≈ 0.69，serving 35.6/59.0 ≈ 0.60，方向和量级都对得上；
- 由此确认：**根因找对了，修复后的训练前向不再泄漏，训练侧指标重新和 serving 一致。**

### 4.1 反向传播覆盖每一个锚点

DSV4 把锚点折进 batch 维、自己取窗口，loss 又按 `objective_chunk_blocks` 分片、逐片做 checkpoint 重算。
所以需要确认修复后的前向里，每个锚点的每个位置都参与了反向传播，而不是只有一部分。
用 tiny 版 DSV4 草稿模型（fp32，窗口 8，block 5）做了实验：48 个 token 的序列，固定 6 个锚点，单进程不开 EP。

| 检验 | 结果 |
| --- | --- |
| 每个 block 输出的梯度 | 6 个 block 全部非零，范数 1.48e-2 ~ 1.72e-2，量级一致 |
| 可加性：6 个锚点一起算的参数梯度，与"每次只留一个锚点"算 6 次、按 loss 分母换算后的和 | 105 个参数的最大相对差 6.8e-6（fp32 累加顺序误差）。只有一个锚点参与时，这里会差到接近 100% |
| 分片（每片 2 个 block）与不分片 | 梯度最大相对差 1.2e-5 |
| target hidden 各行的梯度 | 每个锚点窗口内的行**全部**有梯度；最后一个锚点及其之后、没有任何 block 会读的行，梯度**精确为 0** |

EP 路径另有 2-rank gloo 测试（`test_two_rank_expert_parallel_matches_unsharded_moe_math`），
钉住了切分后的输出和梯度与不切分时一致。

**还没有证明的**：用修复后的代码重训出来的模型，在 serving 上能不低于官方的 59.0。见第 6 节。

---

## 5. 影响范围

- **所有用修复前代码训练出来的 DSV4 DSpark checkpoint 都受影响**，包括 0914 这次的 step5000，以及 09-03 那次 100 步的微调。
  09-03 文档把掉的 11 个点归因于学习率过高、数据过少，现在看这个泄漏至少也有份。
- **修复前后的训练侧指标不能直接比较。** 修复前的 acc 和 tau 被泄漏抬高了。
- **Qwen 等其他 DFlash/DSpark 草稿模型不受影响。** `include_anchor_context`、`draft_position_offset`、
  `fixed_context_window` 这三个属性只有 `deepseek_v4_dspark.py` 定义。其他草稿模型走框架默认值，
  即 context < a、block 位置从 a 开始，与 serving 一致；它们也没有自己的窗口公式，能看哪几行只由框架的 mask 决定。
  实测上的旁证是：Qwen3.6-27B 版在 serving 上的接受长度 5.85，与 MTP-7 的 5.93 接近，
  没有出现泄漏应有的大幅掉点。修复没有改动它们的路径。
  （08-24 的训推一致性校验只核对了 token 渲染和 loss mask，没有覆盖锚点与上下文的对齐。）

---

## 6. 下一步

1. 用 `0917-dspark-trainable`（包含 `c591c2a`）重训，训练命令和数据都不用改。
   建议加 `training.save_interval=1000`，在 step1000 就上服务评测一次，不必等到 5000 步。
   重训时留意：前 50 步 pos0 不应该再在极小学习率下猛涨。
2. 重训后在 serving 上确认：gsm8k 不低于 59.0，领域测试集高于官方。满足这两条，才算"微调修好了"。
3. 次要问题。先只修对齐，效果不够再逐项改，这样能分清各自的效果：
   - **位移过大**：学习率 2e-4 跑 5000 步（累计学习率约 0.8），大矩阵整体被推动了 10~20%，
     `mtp.2.hc_head_fn` 的 `relative_l2 = 1.24`。可以考虑降一个数量级；
   - **router bias 漂移**：`gate.bias` 最大漂了 2.67，官方 bias 的标准差只有 0.09~0.17。
     它每步固定走 0.001，和学习率无关，可以考虑把 `router_bias_update_rate` 设为 0。

---

## 7. 教训

- **训练和 serving 的对齐必须逐位对照 serving 的 kernel**，不能只按对官方结构的理解去写。
  这次的约定在"看 anchor"这个说法上产生了歧义：serving 说的是 anchor **token**，训练实现成了 anchor 位置的 **hidden**。
- **"训练指标涨、serving 跌"本身就是信号。** 数据不到一个 epoch 时，这几乎一定是训练和推理不一致，不是过拟合。
- **"学习率极小时某个位置猛涨"是泄漏的典型特征**，值得作为训练启动时的例行检查项。
