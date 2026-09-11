# DeepSeek-V4 DSpark 草稿模型接入 vLLM-Ascend：serving 核验与上机方案

- 日期：2026-09-01 起草，2026-09-03 按实测结果收敛
- 分支：`dsv4-moe-dspark-trainable`
- 核验对象：
  - `fg11991/vllm-ascend`，分支 `vllm-0.27-dsv4`，commit `dedbb34`
  - `fg11991/vllm`，分支 `vllm-0.27-dsv4`，commit `3d04f15`
- 方法：静态读两边源码，加上 A2 八卡容器与共享盘上的实测（§1 逐条标注证据类型）。
- 与 [定位记录](2026-09-03_DeepSeekV4_DSpark_微调权重上机_定位记录与结论.md) 的分工：
  本文是**上机方案**和它依赖的**源码级事实**；那份是 09-02 ~ 09-03 的**定位过程与实测结果**，
  包括走过的弯路、BF16 路径的失效，以及微调的成绩与根因。

---

## 0. 结论

1. **走独立 draft 目录，目录里放 W8A8 权重**。`load_dspark_model` 用
   `get_model(vllm_config=draft_vllm_config, model_config=draft_model_config)` 建 draft，
   权重从 draft 自己的路径加载——不用碰 target 目录，也不用改写 target 里 `mtp.*` 所在的分片。
   官方权重以 INT8 放进独立目录，接受率与 same-checkpoint **等效**（gsm8k-200：55.8% vs 55.4%）。
2. **BF16 的独立 draft 目录不可用**：能起服务、加载完整，但接受率 < 1%，机理未查明
   （定位记录 §4）。所以训练导出件要先过 `scripts/export_dspark_ascend_w8a8.py`
   转成 ModelSlim W8A8 目录再服务（§2.2）。导出器实测零损耗：官方权重经它往返后 55.5%。
3. **draft 目录 `config.json` 的 `model_type` 必须是 `deepseek_v4`**，否则 `ModelConfig`
   在构造阶段就失败，vLLM 那段自动覆写来不及救（§2.3，实测）。导出器沿用官方 config，天然满足。
4. **ModelSlim warm start 是对的**：description 的 key 就是磁盘张量名（实测 7022/7022）。
5. 训练与 serving 的 **aux 特征契约一致**（§3.1）；draft config 在两种模式下的
   **有效值逐条相同**（§3.3）；加载路径上**没有静默丢权重的口子**（§3.4）。
6. 声明为 FP32 的 27 个参数里，24 个在**训练全程**就是 BF16（FSDP1 的 flat-param 约束所致），
   但运算全程上采、`gate.bias` 已被单独保住，serving 无影响（§3.2）。

---

## 1. 已确认的事实

| # | 结论 | 证据 | 类型 |
| --- | --- | --- | --- |
| 1 | description 的 key **就是**磁盘张量名 | `mtp.*` 条目 7022，与 index 的 `mtp.*` 张量名交集 7022 | 实测 |
| 2 | key 风格是原生 `attn`/`ffn`/`w1`，不是 `self_attn`/`mlp`/`gate_proj` | `attn style = 42`（= 3 stage × 14），`self_attn style = 0` | 实测 |
| 3 | 训练导出件完整 | 2378 张量、2304 expert、38.9 GiB（= 41.8 GB）、`mtp.0.embed` 与 `mtp.2.head` 都在；与官方 `mtp.*` 的 key 集合双向差集为空 | 实测 |
| 4 | same-checkpoint DSpark 服务本来就能跑起来 | A2 八卡上以 `--quantization ascend` + `{"method":"dspark","num_speculative_tokens":7}` 拉起过 | 实测 |
| 5 | `/dpc/hot/x00873006/...` 与 `/sharenfs/...` 是同一份 checkpoint | 用户确认 | 实测 |
| 6 | 独立 draft 目录被支持 | `vllm/v1/worker/gpu/spec_decode/dspark/utils.py::load_dspark_model` 用 `model_config=draft_model_config` 调 `get_model` | 源码 |
| 7 | draft 的 `architectures` / `model_type` 由 vLLM 强制覆写，但**太晚**——`ModelConfig` 先构造先失败 | `vllm/config/speculative.py:954-963`；实测报错见 §2.3 | 源码+实测 |
| 8 | 独立路径下 draft 不继承 target 量化，量化只由 `speculative_config.quantization` 与 draft 目录自己的 description 决定 | `speculative.py:703` 的 `self.model is None` 分支不触发；`patch_dspark.py` 的 `draft_model_config.model == model_config.model` 不成立 | 源码 |
| 9 | drafter 会保留自己的 embed/head | `spec_decode/eagle/utils.py:12-25` 的 `_should_share`：draft 有自己的且与 target 不相等就不共享 | 源码 |
| 10 | draft 层用 target 的 hf_config | `vllm_ascend/models/deepseek_v4/model.py:656-657` | 源码 |
| 11 | `mtp.0` → layer 43 → `compress_ratio=0` → SWA、theta 10000、不启 yarn | `vllm_ascend/utils.py:87-100,110-115`；`model.py:519-525` | 源码 |
| 12 | 采到的 `last_hidden_states` 是最终 RMSNorm **之后**的 | capture patch 在 `self.norm(hidden_states)` 之后返回，并显式抑制 `hidden_states_before_norm`（patch 文档第 4 条） | 源码 |
| 13 | W8A8 条目数闭合 | 2322 × 3 = 6966 `W8A8_DYNAMIC`，加 56 `FLOAT` = 7022 | 推导+实测 |
| 14 | 训练与 serving 的 aux 特征契约**完全一致** | §3.1 的逐项对照 | 源码 |
| 15 | 独立 draft 目录能真正拉起服务 | 2026-09-02 在 A2 八卡上起来了，`--speculative-config` 带 `"model"` | 实测 |
| 16 | 独立目录 + INT8 与 same-checkpoint 等效；独立目录 + BF16 < 1% | 同一批官方权重、同一条命令，见定位记录 §1.1 | 实测 |
| 17 | same-checkpoint 基线：SpecAcc **55.4%**、AvgSpecLen 4.88、TPOT 22.64 ms | gsm8k-200、greedy、`num_speculative_tokens=7`、concurrency 4 | 实测 |
| 18 | BF16 draft 的线性/MoE 层**不受** vLLM"未初始化权重"检查保护 | `default_loader.py:455-465` 对有 `process_weights_after_loading` 的模块跳过检查；两个 Unquantized method 都有 | 源码 |
| 19 | 独立目录与 same-checkpoint 的 draft config **有效值**逐条相同 | 两份真实 `config.json` 走完各自的解析链，见 §3.3 | 实测+源码 |
| 20 | 加载参数数：BF16 独立目录 77、same-checkpoint 119，差的 42 个正是 W8A8 的 scale/offset | 服务日志 `DSpark draft model loaded: N params`；推算见定位记录 §3.2 | 实测+源码 |

补充事实（用户提供）：warm start 用的就是 `DeepSeek-V4-Flash-0731-w8a8` 里的 `mtp.*`
（即 INT8 反量化的起点）。

---

## 2. 上机方案

### 2.1 为什么能走通（源码链条）

```
speculative_config.model = <draft 路径>          # 用户显式给出，speculative.py:703 分支不触发
  → draft_model_config = ModelConfig(<draft 路径>, quantization=speculative_config.quantization)
  → speculative.py:954-963 强制 architectures = ["DSparkDraftModel"], model_type = "deepseek_v4"
                                                  # 发生在 ModelConfig 构造之后，见 §2.3
  → patch_dspark: draft_model_config.model != model_config.model → 不继承 target 量化
  → get_draft_quant_config(vllm_config)
       W8A8 目录：给了 "quantization":"ascend"，目录里有 quant_model_description.json
                  → quantization/utils.py:165 判为 ModelSlim → 量化 method
       BF16 目录：不给 quantization，目录里没有 description、config 里也没有
                  quantization_config → None → 未量化 method
  → load_dspark_model: get_model(draft_vllm_config, model_config=draft_model_config)
  → DSparkDeepseekV4ForCausalLM 建层并从 draft 目录加载权重
```

三个 DSpark 层仍然由 **target 的 hf_config** 构造（`model.py:656-657`），
所以 `compress_ratios` / `num_hash_layers` / `index_topk_*` / `compress_rope_theta`
这些 draft config 里没有的字段自动从 target 来，不用补、不用软链。
tokenizer 同理，走 target 的。

### 2.2 生成 draft 目录

训练导出件（BF16）先过量化导出器：

```bash
python scripts/export_dspark_ascend_w8a8.py \
    --draft-dir    <训练导出的 BF16 目录> \
    --official-dir /sharenfs/DeepSeek-V4-Flash-0731-w8a8 \
    --output-dir   <W8A8 draft 目录> \
    --verify
```

产物：

```
<W8A8 draft 目录>/
├── config.json                                        # 官方那份，只改 architectures 与 n_mtp_layers
├── quant_model_weights-0000N-of-0000M.safetensors     # INT8 weight + weight_scale + weight_offset，默认 4 GiB 一片
├── quant_model_weights.safetensors.index.json
└── quant_model_description.json                       # 2322×3 条 W8A8_DYNAMIC + 56 条 FLOAT
```

导出器只做 msmodelslim 配方的最后一步 `linear_quant`，**不重跑 QuaRot**（旋转已静态折进
0731 权重）；`FLOAT` 张量逐 key 继承官方 dtype；`--verify` 把产物反量化回来逐张量比，
超过 1 LSB 返回非零。格式契约、保真度上限和实测验收见定位记录 §3.4 与 §5。

> **不要把 target 的 `quant_model_description.json` 软链进 draft 目录。**
> `vllm_ascend/quantization/utils.py:165` 判定"是不是 ModelSlim 模型"的唯一依据
> 就是这个文件存不存在。W8A8 目录用导出器为它自己生成的那份；BF16 目录里链进去，
> 等于声明它是量化的，然后拿 target 的标签去查 BF16 权重。

导出前可以先对 BF16 导出件跑两项秒级的离线检查：

```bash
# 每个张量名能否被 vllm-ascend 的 remap 认出、有没有撞名（§3.4）
python scripts/check_dspark_serving_names.py --draft-dir <训练导出的 BF16 目录>

# warm start 是否生效、微调把权重推了多远（看 relative_l2 与 max_abs_diff，不看 cosine）
python scripts/compare_draft_to_official.py \
    --draft-dir <训练导出的 BF16 目录> \
    --official-dir /sharenfs/DeepSeek-V4-Flash-0731-w8a8 \
    --output <明细.json>
```

### 2.3 `config.json`：`model_type` 是硬性的

导出器写的 `config.json` 是官方那份（`model_type` 本来就是 `deepseek_v4`），
只改两个字段：

```json
"architectures": ["DSparkDraftModel"],
"n_mtp_layers": 3
```

如果要直接服务训练导出的 BF16 目录（例如复现 §0 第 2 条的问题），它的 config
名字是 SpecForge 的，必须先改：

```bash
python scripts/prepare_dspark_serving_config.py --draft-dir <导出目录>
# 若下一步报 rope 相关的 KeyError，再加 --drop-rope-scaling
```

脚本改 `model_type` / `architectures` / `n_mtp_layers` 三个字段，把训练侧 config 备份成
`config.json.specforge-training`（目录还能被 `AutoDraftModel.from_pretrained` 读回去继续微调），
并拒绝目录里混进 `quant_model_description.json`。

**`model_type` 不改起不来**（实测）。`deepseek_v4_dspark` 不在
transformers 也不在 vLLM 的配置注册表里（`vllm/transformers_utils/config.py:89`
只有 `deepseek_v4`），`ModelConfig` 在构造阶段就抛：

```
Error parsing config for <draft dir>: The checkpoint you are trying to load has
model type deepseek_v4_dspark but Transformers does not recognize this architecture.
...
pydantic_core.ValidationError: 1 validation error for SpeculativeConfig
```

`speculative.py:954-963` 那段"自动把 `model_type` 设成 `deepseek_v4`、
`architectures` 设成 `DSparkDraftModel`"的代码在 `SpeculativeConfig.__post_init__`
里，**比 `ModelConfig` 构造晚**，救不了这个错。所以这两个字段要在目录里就写对，
不能指望 vLLM 覆写。

改成 `deepseek_v4` 是安全的：`vllm/transformers_utils/configs/deepseek_v4.py` 的
`DeepseekV4Config` 总共 23 行，只显式接 `max_position_embeddings` / `rope_scaling` /
`rope_parameters` / `rope_theta`，其余全部走 `**kwargs` 变成属性——没有必填字段、
没有校验器，我们的 `dspark_*` 字段原样保留，缺的字段也不会报错（三个 DSpark 层
读的是 target 的 config）。

`n_mtp_layers` 是 `vllm_ascend/models/deepseek_v4/dspark.py:65-69` 的首选字段
（其次 `dspark_num_mtp_layers`，再默认 3）。训练侧导出的是 `dspark_num_layers`，
靠默认值蒙对，写死更稳。

**若撞上 rope 相关的 KeyError**，删掉整个 `rope_scaling` 字段：`DeepseekV4Config`
取的是 `rope_scaling or rope_parameters`，而训练侧那个 yarn dict 里没有 `rope_theta`；
DSpark 层不用 yarn，删掉即可让 `rope_parameters` 生效。

### 2.4 启动命令

在 same-checkpoint 那条命令上，给 `--speculative-config` 加 `"model"` 和 `"quantization"`：

```bash
DRAFT=<W8A8 draft 目录>

vllm serve /dpc/hot/x00873006/DeepSeek-V4-Flash-0731-w8a8 \
    --max-model-len 133072 \
    --max-num-batched-tokens 8192 \
    --served-model-name dsv4 \
    --gpu-memory-utilization 0.9 \
    --max-num-seqs 32 \
    --data-parallel-size 1 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --tokenizer-mode deepseek_v4 \
    --tool-call-parser deepseek_v4 \
    --enable-auto-tool-choice \
    --reasoning-parser deepseek_v4 \
    --no-enable-prefix-caching \
    --no-disable-hybrid-kv-cache-manager \
    --model-loader-extra-config='{"enable_multithread_load": true, "num_threads": 128}' \
    --quantization ascend \
    --port 8900 \
    --block-size 128 \
    --speculative-config "{\"method\":\"dspark\",\"model\":\"$DRAFT\",\"quantization\":\"ascend\",\"num_speculative_tokens\":7,\"enforce_eager\":true}" \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
```

`--quantization ascend` 只作用于 target 的 ModelConfig；draft 的量化由
`speculative_config.quantization` 决定，不给就是 None，所以 W8A8 目录必须带上
`"quantization":"ascend"`。

**显存**：target 权重实测 36.99 GB/rank，卡上原有约 23.8 GB 余量。W8A8 drafter 与
same-checkpoint 的 drafter 是同一种权重形式；BF16 drafter 在 EP8 下约 5 GB/rank，
比 W8A8 多约 2.5 GB/rank。

### 2.5 embed / head 的归属

`load_dspark_model` 在建完 draft 后会决定是否让 draft 共享 target 的 embedding/head：

```python
# spec_decode/eagle/utils.py:12-25
def _should_share(eagle, flag, draft, target):
    if not getattr(eagle, flag, False) or draft is None:
        return True            # draft 没有自己的 → 共享 target 的
    if target is None:
        return False
    return torch.equal(draft.weight, target.weight)   # 相等才共享
```

`flag` 由加载时的 `process_eagle_weight` 置位（`vllm/model_executor/models/utils.py:1028-1047`，
DSpark 在 `dspark.py:450` 调用）：remap 之后的权重名里带 `embed_tokens` / `lm_head` 就置 True。
`mtp.0.embed.weight` 和 `mtp.2.head.weight` 经 `_remap_dspark_name` 正好变成这两个名字，
而且数值与 target 的不相等（差异分别达 3.7 和 4.4——官方 mtp 里放的是 backbone 的
**未旋转**副本，target 的那两个是 QuaRot 旋转过的，见定位记录 §3.5），
所以 **drafter 会保留自己的 embed 和 head**——这正是 `642c237` 想要的行为。

反过来，`getattr(eagle, flag, False)` **默认 False**：导出件里只要少了这两个张量中的一个，
drafter 就会静默改用 target 的表，而 `642c237` 量过这会让 warm start 的 drafter 表现得像
随机初始化。这一条靠的是导出完整性而不是代码保护；W8A8 导出器要求 key 集合与官方完全一致，
缺了会直接报错。

### 2.6 判据

所有接受率对比一律走 **200 条 gsm8k 基准**（greedy、`num_speculative_tokens=7`、
concurrency 4、同一条命令），和事实 17 的基线比。**不要用服务日志里的滑动窗口值下判断**
——单请求的相邻两个窗口自己就能差 7 个点（定位记录 §2.4）。

`/metrics` 只适合做"有没有在接受"的快速确认：

```bash
curl -s localhost:8900/metrics | grep -E "spec_decode_num_drafts|spec_decode_num_accepted_tokens_per_pos"
```

官方 e2e 的 golden 参考值（`tests/e2e/.../test_dspark_deepseekv4.py`，w4a8 权重、TP4）是
`[0.88, 0.74, 0.58, 0.49, 0.40, 0.30, 0.18]`，权重、并行度、prompt 都不同，不能当基线。

另一个免费的检查是服务日志里的 `DSpark draft model loaded: N params`：
BF16 目录是 77，same-checkpoint 是 119（事实 20）；W8A8 目录按同一推算应与 same-checkpoint 相同。

---

## 3. 源码级核验

### 3.1 特征契约：训练与 serving 一致

capture patch 自己写着 `captured.mean(dim=1)` 这个 mHC 折叠"NOT VERIFIED HERE"。
逐行对完，**训练侧和 serving 侧完全一致**：

| | 训练（SGLang capture patch） | serving（vllm-ascend） |
| --- | --- | --- |
| 请求的层号 | `dflash_config.target_layer_ids` = `[40,41,42]` 原样（`model_providers.py:270-281`） | `tuple(i+1 for i in dspark_target_layer_ids)` = `(41,42,43)`（`model_runner_v1.py:675-689`） |
| 捕获时机 | `if i in layers_to_capture` → 层 i 的**输出** | `if layer.layer_idx + 1 in aux_layers` → 层 `layer_idx` 的**输出**（`model.py:879-888`） |
| 实际捕获 | **层 40/41/42 的输出** | **层 40/41/42 的输出** |
| mHC 折叠 | `captured.mean(dim=1)` | `hidden_states.mean(dim=1)`（`model.py:888`） |
| 三层拼接 | `LogitsProcessor` 沿最后一维拼成 `[T, 3H]` | `aux_hidden_states` 列表交给 draft |
| 投影 | `_project_target_hidden`：`main_norm(main_proj(x))`（`:1259-1260`） | `combine_hidden_states`：`main_norm(main_proj(x))`（`dspark.py:201-202`） |

两边的 `+1` 是对称的：serving 请求 `id+1` 再取"`layer_idx+1` 命中时的层输出"，
净效果与我们"请求 id、取该层输出"相同。patch 里那句"Do not fix this to match V2"
是对的。

### 3.2 24 个声明为 FP32 的参数在训练全程是 BF16

模型显式声明为 FP32 的参数刚好 27 个，与官方 checkpoint 的 F32 计数一致：

| 参数 | 数量 | 声明处（`deepseek_v4_dspark.py`） | 实际 dtype |
| --- | ---: | --- | --- |
| `gate.bias`（router correction bias） | 3 | `:620-622` | **FP32**（`DeepseekV4Gate._apply:628-634` 在每次 `.to()` 后强制恢复） |
| `attn_sink` | 3 | `:370` | BF16 |
| `hc_attn_{fn,base,scale}` | 9 | `:889-894` | BF16 |
| `hc_ffn_{fn,base,scale}` | 9 | `:896-901` | BF16 |
| `hc_head_{fn,base,scale}` | 3 | `:928-933` | BF16 |

这解释了导出件实测的 `Counter({'BF16': 2375, 'F32': 3})`：那 3 个 F32 就是三个
`mtp.{0,1,2}.ffn.gate.bias`。

机理：`AutoDraftModel.from_config`（`specforge/modeling/auto.py:52-54`）在
`set_default_dtype` 构造之后还有一句 `model = model.to(dtype=torch_dtype)`，
把显式声明为 FP32 的**参数**一并降成 BF16。训练侧
（`algorithms/model_providers.py:205-208`）和导出侧
（`export/checkpoint_io.py:179`）走的是同一个函数，所以这不是导出时才掉的——
**训练全程就是 BF16**。

**这句 `.to()` 不能简单删掉**：训练用 FSDP1（`training/backend.py:317,349`），
其 flat parameter 要求单元内 dtype 一致，而这个模型故意不声明 `_no_split_modules`
（整模型一个 FSDP 单元），混合 dtype 的参数会直接报错。

严重性低，两条理由：

1. **`gate.bias` 是 buffer，不进 flat param，代码已经单独保住了 FP32。**
   `after_optimizer_step` 里 `bias.add_(±0.001)` 的累加因此没有 BF16 的
   round-to-nothing 问题，负载均衡正常工作。副作用是这 ±0.001 每步都完整累加：
   100 步就把 768 个 bias 推满了 ±0.1。实测把它们覆回官方值对接受率没有影响
   （定位记录 §2.2），但短期微调仍建议把 `router_bias_update_rate` 设 0（定位记录 §6.3）。
2. 剩下 24 个的**运算全程上采到 FP32**（`fn.float()` / `base.float()` /
   `scale.float()`，见 `:940-1000` 的 hc 前向），丢的是存储精度不是计算精度。

残留风险因此收敛为一个通用问题：**纯 BF16 训练、没有 FP32 master weights**，
AdamW 对这 24 个参数的小幅更新会有舍入损失。这不是 DSpark 特有的 bug，
要改得动 FSDP 的混合精度配置。serving 侧无影响：vLLM-Ascend 把它们声明为 FP32，
加载时 `copy_` 自动上采；W8A8 导出器则逐 key 按官方 dtype 写出。

### 3.3 draft config 的有效值：两种模式逐条相同

same-checkpoint 模式下 `draft_model_config.hf_config` **就是 target 的 `config.json`**；
独立目录模式下是 draft 目录里那份。`DeepseekV4DSparkModel.__init__` 第一行就是
`config = vllm_config.speculative_config.draft_model_config.hf_config`
（`models/deepseek_v4/dspark.py:118-129`），所以外层 drafter 的每个尺寸、每个开关
都来自 draft 目录的 config。

W8A8 导出器沿用官方 config，这一节对它天然成立。下表针对的是差别最大的情形：
训练侧导出、经 `prepare_dspark_serving_config.py` 改过的 config。要比的不是字段名，
是走完优先级链之后的**有效值**（两边常常命中链上不同的分支，落点一致）：

| 有效值 | draft 命中的分支 | target 命中的分支 | 结论 |
| --- | --- | --- | --- |
| ptd / mask token | `dflash_config.mask_token_id` = 128799（第一顺位） | 无 `dflash_config`、无顶层 `mask_token_id` → `dspark_noise_token_id` = 128799 | 同 |
| aux 层 | vLLM 层 `dflash_config.target_layer_ids`+1 → (41,42,43)，ascend 的分支不执行 | vLLM 层返回 None → ascend `dspark_target_layer_ids`+1 → (41,42,43) | 同 |
| `sample_from_anchor` | 字段不存在 → 默认 True | 字段不存在 → 默认 True | 同 |
| `use_non_causal` | 无 `layer_types`、`dflash_config` 里无 `causal` → 每层非因果 → True | 同样两个都没有 → True | 同 |
| draft 层的 compress ratio | 无 `compress_ratios` → `get_dsv4_compress_ratio` 返回 0 | `compress_ratios[43..45]` = 0,0,0 | 同 |
| `model_uses_sfa_sparse` | 无 `index_topk` → False | 有 `index_topk` 但也有 `compress_ratios` → False | 同 |
| 其余尺寸与 epsilon | `num_hidden_layers` 43、`hc_mult` 4、`hidden_size` 4096、`vocab_size` 129280、`dspark_markov_rank` 256、`n_routed_experts` 256、`num_attention_heads` 64、`n_group` 两边都缺→1、`rms_norm_eps`/`hc_eps` 1e-6、有效 stage 数 3 | 同左 | 同 |

前四条链**都在 vLLM，不在 vllm-ascend**，字段级的 `diff_dspark_serving_config.py`
覆盖不到它们：

- `vllm/v1/worker/gpu/spec_decode/utils.py:55-77` —— ptd token 的五顺位解析；
- `vllm/v1/worker/gpu_model_runner.py:5503-5536` —— aux 层，**先于**
  `vllm_ascend/worker/model_runner_v1.py:675-689` 执行；
- `vllm/v1/worker/gpu/spec_decode/dspark/speculator.py:46-52` —— `sample_from_anchor`，
  决定每请求发 N 个还是 1+N 个 query，以及 `sample_pos = query_pos + 1`；
- `vllm/v1/worker/gpu/spec_decode/dspark/utils.py:28` +
  `vllm/model_executor/models/qwen3_dflash.py:58-72` —— `use_non_causal`。

**为什么 draft config 缺 `num_hash_layers` 不炸**：`initialize_model`
（`vllm/model_executor/model_loader/utils.py:41-62`）只用传入的 `model_config` **选模型类**，
构造时传的是 `draft_vllm_config`，而 `load_dspark_model` 的 `replace(...)` 没有改
`model_config`——所以 DSpark 模型内部的 `vllm_config.model_config.hf_config` 仍是 target 的
（事实 10 的机制）。`deepseek_v4.py:418` 对 `num_hash_layers` 是直接属性访问，缺了本会
AttributeError。

`dspark_block_size` 不构成风险：`dedbb34` 里它只在 `dspark.py:126` 存进 `self.block_size`，
全文件再没被读过。

字段级复查（值得跑，但不要只信它）：

```bash
python scripts/diff_dspark_serving_config.py \
    --draft-dir  <draft 目录> \
    --target-dir /sharenfs/DeepSeek-V4-Flash-0731-w8a8
```

### 3.4 加载完整性：没有静默丢权重的口子

`vllm/model_executor/model_loader/default_loader.py:455-465` 会在加载后检查
"哪些参数没有被 checkpoint 初始化"并抛错，**但对定义了 `process_weights_after_loading`
的模块，它会把该模块的所有参数直接标记为已加载**再做差集。`AscendUnquantizedLinearMethod`
（`ops/linear.py:92`）和 `AscendUnquantizedFusedMoEMethod`（`ops/fused_moe/routed_experts.py:74`）
都定义了这个钩子，所以这张安全网在 BF16 路径上是关的（事实 18）。

但在 `dedbb34` 的 `load_weights` 上没有可乘之机：

- 加载分支全是 `params_dict[...]` **直接下标**（`:461` experts、`:483` stacked、
  `:491` attn_sink、`:494` 兜底），映射到不存在的参数会 KeyError 而不是静默丢弃；
- `scripts/check_dspark_serving_names.py` 只读 safetensors header，把导出的名字过一遍
  `_remap_dspark_name` 的镜像实现，报**映射为空**（会被 `continue` 丢掉）和**多个名字落到
  同一个参数**两类问题。镜像与 `dspark.py:502-541` **完全一致**，包括
  `confidence_head.` → `model.confidence_head.*`（这一版真的建了 `DSparkConfidenceHead`
  并加载它）。实测 2378/2378 映射，零丢弃零撞名；
- 真正的静默窗口只剩"模型里有、却没有任何导出张量映射过去的参数"——而这个集合在
  两种模式下是同一个，两边都只喂 `mtp.*` 那 2378 个名字。

> 脚本里的 remap 是 `dedbb34` 的**拷贝**，会随上游漂移。它报干净只说明
> "按那一版的规则没问题"；运行时的对照是 §2.6 的 `loaded N params`。

---

## 4. 本文没有验证的

1. 容器里实际安装的 `vllm_ascend` 是否逐字等于 `dedbb34`。用户确认用的是
   `fg11991/vllm-ascend@vllm-0.27-dsv4` 和 `fg11991/vllm@vllm-0.27-dsv4`，本文按此为准；
   `DSpark draft model loaded: 77 params` 与静态推算逐一吻合，是运行时的旁证，但不是全量比对。
   启动脚本里的 `VLLM_ASCEND_APPLY_DSV4_PATCH=1` 在这两个仓库里都搜不到读取处，
   该变量应为空转（DSpark patch 由 `vllm_ascend/patch/worker/__init__.py:70` 无条件导入）。
2. BF16 未量化路径失效的机理（定位记录 §4）。
3. W8A8 drafter 的显存占用没有单独测过；§2.6 里 W8A8 目录的 `loaded N params` 是推算，没有看过日志。
