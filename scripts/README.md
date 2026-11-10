# scripts/ 使用指南

这个目录放的是围绕 SpecForge 草稿模型训练的**命令行工具**。训练本身不在这里——
它走 `specforge train`（见 [第 3 节](#3-specforge-train训练)）。这里的脚本负责训练
前后的每一步：造数据、体检数据、抓特征、估容量、导出上机、以及出问题时的定位探针。

日常真正跑的是三条主线，其余脚本都是围着它们转的配角：

| # | 阶段 | 命令 | 产物 |
| - | --- | --- | --- |
| 1 | 抓特征 | `scripts/prepare_hidden_states.py` | 特征目录（`.ckpt`） |
| 2 | 裁词表（可选） | `scripts/build_vocab_mapping.py` | `vocab_mapping.pt` |
| 3 | 训练 | `specforge train --config <recipe>.yaml` | checkpoint + HF 导出目录 |

---

## 0. 全链路速查

```
原始对话 JSONL
   │
   │  scripts/prepare_data.py            公开数据集 → SpecForge 对话格式
   │  scripts/regenerate_train_data.py   用目标模型重生成回答（对齐输出分布）
   │  scripts/build_agent_distill_prompts.py  agent 轨迹 → 逐轮 prompt（配 --regen-last-turn）
   │  scripts/evaluate_agent_distill.py  agent 蒸馏结果文本级评测
   │  scripts/normalize_thinking_field.py  思维链搬进 reasoning_content
   │  scripts/expand_reasoning_conversations.py  一轮生成拆成一条训练样本
   ▼
清洗后的对话 JSONL
   │
   │  scripts/validate_regenerated_data.py        结构体检
   │  scripts/check_chat_format_consistency.py    训推渲染一致性 ★
   │  scripts/probe_target_agreement.py           目标模型认不认这份语料 ★
   │  scripts/filter_trainable_conversations.py   丢掉没有可训练 token 的行 ★
   │  scripts/estimate_offline_storage.py         估磁盘 + 顺手写出限长数据集 ★
   ▼
可训练的对话 JSONL
   │
   │  ① scripts/prepare_hidden_states.py   ← 吃 NPU/GPU，最贵的一步
   ▼
特征目录  hidden_states/<run>/
   │         rows_0-2000/*.ckpt ...
   │         dataset_manifest.json
   │         vocab_mapping/vocab_mapping.pt（未 --skip-vocab-mapping 时）
   │
   │  scripts/scan_offline_feature_eligibility.py  特征目录体检
   │  scripts/diagnose_label_agreement.py          label 是不是目标模型自己的 greedy 选择
   │  ② scripts/build_vocab_mapping.py             裁剪词表（不用重抓特征）
   ▼
   │  ③ specforge train --config examples/configs/<recipe>.yaml
   ▼
outputs/<run_id>/  checkpoint + HF 目录
   │
   │  specforge export --to hf|sglang
   │  scripts/prepare_dspark_serving_config.py   改成 vLLM 认的 config.json
   │  scripts/export_dspark_ascend_w8a8.py       BF16 → 昇腾 ModelSlim W8A8
   │  scripts/check_dspark_serving_names.py      导出的张量名 vLLM 认不认
   │  scripts/diff_dspark_serving_config.py      逐字段对比 draft/target config
   │  scripts/compare_draft_to_official.py       热启动到底有没有生效
   ▼
vLLM-Ascend / SGLang 上机
```

★ = 上机前强烈建议跑一遍的几条。

---

## 1. `prepare_hidden_states.py`——离线特征抓取

### 1.1 它在干什么

离线训练不在训练进程里加载目标模型，而是**预先把目标模型的中间 hidden states 存到磁盘**，
训练时直接读。这一步用本地 SGLang 做 teacher forcing：把数据集的 `input_ids` 灌进去，
`max_new_tokens=1`，只留下捕获到的 hidden states。

`--strategy` 决定抓哪几层、存成什么 schema。DSpark 的 schema 是：

```
input_ids                  int64  [T]
loss_mask                  int64  [T]
hidden_states              bf16   [1, T, len(target_layer_ids) * hidden_size]
target_last_hidden_states  bf16   [1, T, hidden_size]
```

抓哪几层不是这个脚本决定的，而是从 `--draft-model-config` 里读的（DSpark 必须传）。

### 1.2 最小命令

```bash
torchrun --standalone --nproc_per_node=8 \
  scripts/prepare_hidden_states.py \
  --strategy dspark \
  --target-model-path /path/to/target \
  --draft-model-config configs/qwen3-8b-dspark.json \
  --data-path ./cache/dataset/train.jsonl \
  --output-path ./cache/hidden_states/qwen3-8b-dspark \
  --chat-template qwen \
  --max-length 4096 \
  --tp-size 8 \
  --batch-size 1
```

昇腾上还要加 `--sglang-attention-backend ascend`，全词表草稿模型再加
`--skip-vocab-mapping`（见 [2.1](#21-为什么要单独一个脚本)）。

每条产品线的实际调用建议在仓库根目录留一个自己的 shell 封装，参数全走环境变量、
不跟踪进 git（现有的 `*_prepare_hidden.sh` / `*_train.sh` 就是这个形态）。真上机时
跑那个，别手敲——手敲最容易敲错的恰好是下面 1.5 列的那几个必须对齐的参数。

### 1.3 参数分组

**model**

| 参数 | 说明 |
| --- | --- |
| `--target-model-path` | 必填。本地目标模型目录。 |
| `--strategy` | 默认 `eagle3`。DSpark 必须显式写 `dspark`。 |
| `--draft-model-config` | 用来解析抓取层号。DSpark 这类没有"从目标推导默认层"的策略必填。 |
| `--vocab-mapping-path` | 复用一份已有的 `vocab_mapping.pt`（会校验 t2d/d2t 形状），并拷进 `<output>/vocab_mapping/`，免得训练时又自己推一份。 |
| `--trust-remote-code` | 目标模型带自定义代码时要加。 |

**data**

| 参数 | 说明 |
| --- | --- |
| `--data-path` | 一个或多个 JSONL。**每一轮** assistant 都监督。 |
| `--last-turn-data-path` | 一个或多个 JSONL。**只监督最后一轮** assistant。典型场景：agent 轨迹，前面几轮是别的模型写的。 |
| `--preformat-data-path` / `--preformat-datapath` | 一个或多个已渲染的 `text` JSONL。监督每轮 assistant。 |
| `--preformat-last-turn-data-path` / `--preformat-lastturndatapath` | 一个或多个已渲染的 `text` JSONL。只监督最后一轮 assistant。 |
| `--train-only-last-turn` | 让 `--data-path` 和 `--preformat-data-path` 也只监督最后一轮。 |
| `--shuffle-seed` / `--no-shuffle` | 多个文件默认按 seed 交错混合；`--no-shuffle` 改成按命令行顺序拼接（每个文件自己还是会 shuffle）。 |
| `--chat-template` | **必须和训练 recipe 里的 `data.chat_template` 一模一样**，否则训出来的和serving时解出来的不是一套 token 流。 |
| `--max-length` | 截断长度。同样要和训练的 `data.max_length` 对齐。 |
| `--is-preformatted` | 把 `--data-path` 和 `--last-turn-data-path` 全部按 `text` 读取。混用对话与预渲染文件时省略此开关。 |
| `--minimum-valid-tokens` | 截断后 loss mask 里可训练 token 少于这个数的样本直接丢。DSpark 建议 `10`——它需要相邻两个被监督的 token 才能落一个锚点。 |
| `--num-samples` | 取多少条。 |
| `--filter-candidate-samples` | 冒烟用：只 tokenize 这么多候选再过滤取 `--num-samples`。全量跑时别加。 |
| `--build-dataset-num-proc` | tokenize 的进程数，给大就行（64 起）。 |
| `--skip-vocab-mapping` | 跳过 loss token 计数和 `vocab_mapping.pt` 生成。全词表草稿模型都应该加——省一遍全量扫描，而且后面随时能用 `build_vocab_mapping.py` 补。 |
| `--print-samples` | rank 0 上打印每个数据文件的前几条：渲染后的对话 + 标出来的监督 token + loss mask。**第一次换模板/换数据一定要看一眼。** |
| `--reserved-index-ranges` | 往一个已有特征目录里**加新数据集**、同时保留部分旧特征。左闭右开、逗号分隔，如 `0-200000,300000-400000`：这些下标保留旧特征，新样本按顺序先填空隙、再接在最后一段之后。开跑前（碰目标模型之前）会扫一遍整个输出目录，范围外的旧文件、重复或错位的副本、空文件、模板/渲染器与保留那次不一致，都直接拒绝并给出修法；同一个任务断点续跑认自己的文件。manifest 会保留上一份，结束时打印下次该保留的范围。 |

**inference / others**

| 参数 | 说明 |
| --- | --- |
| `--tp-size` | 目标模型的 TP。通常 = `--nproc_per_node`。 |
| `--target-backend` | 默认 `sglang`。`hf` 用 Transformers 参考实现跑目标，`vllm` 向已经在跑的 vLLM 抓取服务要 hidden，见下面"`hf` 后端"、"`vllm` 后端"。 |
| `--hf-num-devices` / `--hf-attn-implementation` | 只对 `hf` 后端生效：把层摊到几张卡（默认全部可见卡）、注意力实现（默认 `sdpa`）。 |
| `--vllm-url` / `--vllm-served-model-name` / `--vllm-concurrency` / `--vllm-timeout` / `--vllm-path-map` / `--vllm-keep-captures` | 只对 `vllm` 后端生效，见下面"`vllm` 后端"。 |
| `--batch-size` | 一批几条。注意 batch > 1 时会保留 collator 的 padding，磁盘占用按批内最长样本算。 |
| `--cache-dir` | datasets 的缓存目录，指到数据盘上，别让它写 home 分区。 |
| `--file-group-size` | 每个子目录放几个文件，默认 2000，目录名形如 `rows_0-2000/`。 |
| `--compress` / `--compression-level` | gzip 压缩特征文件。**不建议开**：省下的磁盘要在每个训练 epoch 上还回去，而且 `build_vocab_mapping.py --hidden-states-path` 会被迫全量解压。 |
| `--num-io-threads` / `--io-queue-size` / `--num-workers` | 异步落盘的并发控制。 |
| `--dist-timeout` | 集合通信超时（分钟），默认 2000。 |

**sglang**

| 参数 | 说明 |
| --- | --- |
| `--sglang-attention-backend` | 昇腾上必须 `ascend`。 |
| `--sglang-mem-fraction-static` | 显存静态占比，抓特征时可以给到 0.9。 |
| `--sglang-max-total-tokens` | KV 池上限，默认一个 capture batch。混合滑窗目标会自动抬高。 |
| `--sglang-quantization` | checkpoint 里没有 `quantization_config` 时必填，昇腾 W8A8 写 `modelslim`。 |
| `--sglang-disable-radix-cache` | 关前缀缓存。ROCm 上的混合线性注意力/Mamba 目标必须关。 |
| `--sglang-ep-size` / `--sglang-enable-dp-attention` / ... | 透传给 SGLang 的并行开关。 |

**`hf` 后端（Qwen3.8-Flash-Next）**

Flash-Next（`qwen4_exp`）在昇腾上没有 SGLang 实现，vLLM-Ascend 也只在 A3 上跑，
所以在 A2 上用 Transformers 的参考模型抓。要点：

- **单进程驱动整机**：`torchrun --nproc_per_node 1`，`--tp-size 1`。这个进程把连续的
  decoder 层平均摊到所有可见卡上，一次只有一张卡在算（流水线不重叠），慢是预期内的。
- **n-gram 表放在主机内存**：约 95 GiB，比一张卡还大，只做查表，所以留在 CPU 上查。
  加载时整个 BF16 模型先进主机内存再搬卡，**主机内存要 ≥ 约 400 GiB**。
- **环境**：需要 `transformers>=5.16.1`（本地验证用的是 5.19.0）。训练环境不受影响，
  训练读目标 config 有原始 `config.json` 兜底。
- **抓取点**：DSpark 的 tap `i` 存的是 `layers[i+1].attn_hyper_connection(streams)[0]`，
  即第 `i+1` 层自己从 4 路残差里读出来的那个 2560 维向量（"读门折叠"）。vLLM-Ascend 侧
  必须同样取法，见 `my_docs/2026-10-08_Qwen3.8-Flash-Next_vllm-ascend_DSpark适配_prompt.md`。
- **两处提速**：QSA indexer 原版是逐 query 的 Python 循环，换成了向量化实现；路由专家
  原版每个专家一次 host 同步，换成了排序后一次读回。和原实现对拍过：indexer 选出的
  mask 逐位相同，专家输出差在 1e-6 以内（`tests/test_offline_capture/test_hf_qwen4_exp.py`，
  CPU 上测的；NPU 上还没跑过）。
- 每行单独跑、不 padding，`--batch-size` 给 1 即可。启动时会打印每张卡分到多少 GiB。

**`vllm` 后端（向已经在跑的 vLLM / vLLM-Ascend 抓取服务要 hidden）**

服务端用 vLLM 的 `extract_hidden_states` 方法加 `ExampleHiddenStatesConnector` 启动，每个
`max_tokens=1` 的请求就是一次 prefill，connector 把这条 prompt 的 hidden 写成
`{shared_storage_path}/{req_id}.safetensors`（`hidden_states [T, K, H]`、`token_ids [T]`）。本后端只发请求、读文件，
不加载模型，数据渲染、loss_mask、目录结构、断点续跑都和其他后端一样。要点：

- **服务端的层号必须是** `[i + 1 for i in target_layer_ids] + [num_hidden_layers]`：vLLM 的 aux id 是"第 k 层的输入"，
  SpecForge 的 id 是"第 i 层的输出"，差 1；最后一个是 `lm_head` 读的那个状态。Flash-Next 是 `[4,16,24,36,44,48]`。
  启动时会打印这一行，服务返回的层数不对会直接报错并提示正确的值。
- **请求直接发 token id**，不让服务端渲染模板；返回的 `prompt_token_ids`、文件里的 `token_ids` 都和发出去的逐位比对，
  另查 T、NaN/Inf。前 K-1 个槽按升序拼成 `hidden_states [1, T, (K-1)·H]`，最后一个槽是
  `target_last_hidden_states [1, T, H]`。**不会**把 `[T, K, H]` 原样落盘（训练读取端会把 4 维 hidden 静默按流平均）。
- 每行只发真实 token，落盘时按 attention_mask 截到真实长度，所以 `--batch-size` 可以大于 1，**设成和
  `--vllm-concurrency` 一样**（不超过服务端的 `--max-num-seqs`），一个 batch 的行并发请求。
- `--max-length` 要小于服务端的 `--max-model-len`（prompt 加 1 个输出 token）。
- 不占卡：用 `SPECFORGE_DEVICE=cpu`、`--tp-size 1`、`torchrun --nproc_per_node 1` 跑。读目标 `config.json` 需要认识
  `qwen4_exp` 的 transformers（≥5.16.1）。
- 本进程要能读到服务写的文件。服务在另一个容器、挂载路径不同时，用 `--vllm-path-map 服务端前缀=本地前缀`。
  读文件时对 `<file>.lock` 取共享 flock，等 connector 写完再读，不轮询；读完删掉（`--vllm-keep-captures` 保留，排查用）。

### 1.4 输出目录

```
<output-path>/
  rows_0-2000/            每 --file-group-size 一个子目录
    *.ckpt                （或 .ckpt.gz）
  rows_2000-4000/
  dataset_manifest.json   记录这次用了哪些文件、怎么混的
  vocab_mapping/vocab_mapping.pt   （没加 --skip-vocab-mapping 时）
```

`dataset_manifest.json` 的作用是：断点续跑时不会偷偷复用**另一次**混合配方产出的特征。
换了数据组合就要换 `--output-path`。

### 1.5 常见的坑

- **模板必须三处一致**：抓特征的 `--chat-template`、训练 recipe 的 `data.chat_template`、
  serving 时 vLLM/SGLang 实际用的 `chat_template.jinja`。**同架构不等于同模板**：
  同一代里的小版本升级经常只动 `chat_template.jinja`（加一个 `reasoning_effort`
  控制位、翻一下 `preserve_thinking` 的默认值就够），目标模型的 `config.json` 逐字段
  不变，于是捕获层号、mask token、词表全都能照搬，唯独模板不能。换目标模型时先 diff
  它的 `chat_template.jinja`，需要就在 `specforge/data/template.py` 里注册一个新模板，
  再用 `check_chat_format_consistency.py` 验，别靠猜。
- **`--max-length` 也必须一致**。训练侧的 DFlash/DSpark normalizer 会在训练的
  `data.max_length` 上重新截断一次，截完不满足"相邻两个监督 token"的样本会被拒掉；
  抓的时候 4096、训的时候 2048，就会凭空少掉一批样本。
- **DSpark 的锚点条件**。`--minimum-valid-tokens` 只数 mask 里一共有几个 token，
  不管相不相邻。相邻性要在源 JSONL 上用 `filter_trainable_conversations.py`
  （`--min-consecutive-loss-tokens 2`）先过一遍。
- **先估容量**。全量抓之前跑 `estimate_offline_storage.py`，它会按同样的 shuffle、
  分片、drop_last 语义复现一遍，告诉你到底要多少 T。

---

## 2. `build_vocab_mapping.py`——裁剪词表映射

### 2.1 为什么要单独一个脚本

训练自己也能推 `t2d`/`d2t`，但**只在本地离线场景**，而且要先把每一个特征文件读一遍；
特征要是 gzip 的，等于在第一步训练开始前把整个数据集解压一遍。

这个脚本把这件事拆成两半：

- **数一遍**（贵，只跟数据集有关）→ 结果缓存下来
- **取 top-K**（便宜，是你真正要反复调的那一半）→ 从缓存里毫秒级回答

所以**换 K 不需要重抓 hidden states，也不需要再扫一遍特征**。DSpark 的离线特征里
根本没有词表维度，这一点天然成立。

映射是按 **draft config 的 `vocab_size`** 生成的——那才是模型 `t2d` buffer 注册时的长度。
按 target config 生成的话，目标模型一旦声明了 `padded_vocab_size`，这个文件加载时会
静默失败。

### 2.2 两个数据源，同一组数字

| 源 | 特点 |
| --- | --- |
| `--hidden-states-path` | 读已经抓好的特征。精确，但串行；gzip 大数据集下基本不可用（为了两个小张量要把每个文件整个解压）。 |
| `--data-path` | 用抓特征时同一套栈重新 tokenize 源 JSONL。并行，完全不碰特征目录。**推荐**——但 tokenizer、模板、max-length、过滤条件都要传成一样的。 |

### 2.3 典型用法

先扫一排 K，什么都不写：

```bash
python scripts/build_vocab_mapping.py \
  --data-path ./cache/dataset/train.jsonl \
  --tokenizer-path /path/to/target \
  --chat-template qwen \
  --max-length 4096 \
  --draft-model-config configs/qwen3-8b-dspark.json \
  --draft-vocab-size 16000,32000,48000,64000
```

选定后写出来，复用刚才的计数缓存（秒出）：

```bash
python scripts/build_vocab_mapping.py \
  --data-path ./cache/dataset/train.jsonl \
  --tokenizer-path /path/to/target \
  --chat-template qwen \
  --max-length 4096 \
  --draft-model-config configs/qwen3-8b-dspark-draftvocab32k.json \
  --output-path ./cache/vocab_mapping/qwen3-8b-k32000.pt
```

然后在训练侧两处一起改：

```bash
specforge train -c <recipe>.yaml \
  model.vocab_mapping_path=./cache/vocab_mapping/qwen3-8b-k32000.pt
```

外加 draft config 里的 `draft_vocab_size` 也要写成同一个数。**只改一处不会报错，
但结果是错的。** `configs/qwen3-8b-dspark-draftvocab32k.json` +
`examples/configs/offline/colocated/qwen3-8b-dspark-draftvocab32k.yaml` 是仓库里现成的一对，
照着改。

### 2.4 其余参数

| 参数 | 说明 |
| --- | --- |
| `--draft-model-config` | 必填，决定输出映射的长度。 |
| `--draft-vocab-size` | 逗号分隔的多个 K = 只扫描不写；单个 K 或省略 = 用 config 里的值。 |
| `--counts-cache` | 计数缓存路径。不指定会按数据集指纹自动放。 |
| `--recount` | 忽略缓存重新扫。数据集变了才需要。 |
| `--is-preformatted` / `--minimum-valid-tokens` / `--num-samples` / `--max-length` | 必须和抓特征时传的一致，否则数出来的分布对不上。 |
| `--build-dataset-num-proc` / `--dataset-cache-dir` | 同 prepare。 |

配套的 `evaluate_preformatted_vocab_mapping.py` 用来回答"这份映射在这份语料上覆盖率多少"，
不生成文件。

---

## 3. `specforge train`——训练

### 3.1 入口只有一个

```bash
specforge train --config examples/configs/offline/colocated/qwen3-8b-dspark.yaml
```

没有 `scripts/train_*.py`。所有方法（EAGLE3 / DFlash / Domino / DSpark / P-EAGLE）、
所有拓扑（online / offline / disaggregated）都走这一个入口，YAML 就是运行契约。

子命令：

| 命令 | 用途 |
| --- | --- |
| `specforge train -c <yaml> [overrides...]` | 训练 |
| `specforge train -c <yaml> --plan` | 只打印解析出来的进程编排，不起 worker。**改拓扑后先跑这个。** |
| `specforge export --to hf\|sglang --checkpoint ... --draft-config ... --output-dir ...` | 把 runtime checkpoint 变成模型目录 |
| `specforge benchmark --model ... --dataset gsm8k\|math500\|humaneval\|mbpp\|mt-bench` | 打一个在跑的 SGLang server |

### 3.2 配方 + override

recipe 放 `examples/configs/`，草稿模型结构放 `configs/`。recipe 按目录分：
`offline/colocated/` 吃预抓特征、只有 trainer（我们的昇腾 DSpark 配方都在这），
`offline/disaggregated/` 是预抓特征的 producer/consumer 拓扑，`online/disaggregated/external/`
边训边抓、Mooncake 和 SGLang 由自己起，`online/disaggregated/managed-local/` 由 SpecForge
在本机起这些服务。**目录才是模式和拓扑的依据**，文件名里的 `-offline` / `-online` /
`-disaggregated` 只是历史标签，见 `examples/configs/README.md`。

**凡是跟这台机器有关的东西（路径、节点数、accumulation）都不要改 YAML，用点号 override：**

```bash
torchrun --nnodes 2 --node_rank 0 --master_addr 10.0.0.1 --nproc_per_node 8 \
  -m specforge.cli train \
  --config examples/configs/<recipe>.yaml \
  deployment.trainer.nnodes=2 \
  deployment.trainer.nproc_per_node=8 \
  model.target_model_path=/path/to/target \
  data.hidden_states_path=/path/to/features \
  output_dir=outputs/run1 \
  training.accumulation_steps=32
```

多节点时每个节点跑同一条命令，只改 `NODE_RANK`，`MASTER_ADDR` 保持一致。建议同样
在仓库根目录留一个自己的 `*_train.sh` 封装掉这一堆（不跟踪进 git），里面顺手把
`RANK` / `LOCAL_RANK` / `WORLD_SIZE` `unset` 掉——torchrun 会给子进程自己设这三个，
从外层 launcher 继承来的值会让它跟自己对不上拓扑。

### 3.3 几个必须自己算 / 自己量的字段

**全局 batch 要守住。** `batch_size * accumulation_steps * world_size` 就是全局 batch。
配方里的 `accumulation_steps` 是按**它自己那个 rank 数**写的，换了卡数必须重算，否则
学习率、warmup 比例、总 step 数全部跟着漂。比如一个全局 batch 512 的配方：8 卡要
`accumulation_steps=64`，16 卡要 `32`。封装脚本里把这个算出来比每次手填可靠。

**`training.fsdp_sharding`。** 草稿模型是稠密的、单卡放得下时用 `NO_SHARD`（即 DDP），
把优化器 step 挪出集合通信路径。专家并行下也已经验证过不需要 FSDP——EP 已经把路由
专家参数切开了，剩下的复制参数体量太小，分片救不回来。

**`training.attention_backend`。** 昇腾上没有 `flex_attention`。剩下 `sdpa` 和 `eager`
的选择取决于草稿模型的形状，**要量不要猜**：

- `sdpa` 适合长序列、KV head 多的常规形状。
- 但 head_dim 很大、KV head 很少的草稿模型上它会翻车：`enable_gqa` 的参考实现是
  `key.repeat_interleave`，会把那一两个 KV head 展开到全部 query head；再叠上可学习
  sink 需要的 float 加性 mask，SDPA 会掉出所有融合 kernel、走到 math 路径，中间结果
  还被提到 float32。实测过一个 head_dim 512 / 单 KV head 的草稿模型：单级激活
  2144 MB vs `eager` 的 235 MB（9 倍），单步 16.6 s vs 8-9 s。
- `eager` 的 `einsum("bqhd,bkd->bhqk")` 收缩里 kv 根本不带 head 维，所以永远不展开。

**`training.max_grad_norm` 要看实际的梯度范数。** 设得比运行时的几何均值还低，等于
每一步都在裁剪，学习率调度被替换成了归一化梯度。先跑几百步看 `grad_norm` 的分布再定。

**`training.grad_spike_skip`。** 梯度尖峰会让 accuracy 在十步内从 0.55 掉到 0.15，再花
几十到几百步爬回来；一次记录到的运行在 10480 步里丢了四次、每次约 4000 步的进度。
`max_grad_norm` 拦不住——它约束模长不约束方向，而 AdamW 的逐参数步长对全局缩放几乎
不敏感。在那条 grad-norm 轨迹上，「超过运行几何均值 10 倍就跳过这一步」抓到了全部四次
起点，且没有误伤 858 个健康步。新数据第一次跑用 `grad_spike_skip=observe` 先看分布，
再决定要不要 `on`。

**`training.adam_beta2`。** 默认 0.999 给 `exp_avg_sq` 大约 1000 步的记忆，正是它把一次
尖峰拉长成几百步的学习率压制。稠密 DSpark 配方用 0.95。

**MoE 草稿模型额外两条。** `training.expert_parallel_size` 是最小显存选项，但 EP=8 在
八卡上等于 DP=1——复制的 attention / mHC / 共享专家部分完全没有吞吐扩展，显存允许就
优先 EP=4/DP=2 或 EP=2/DP=4。`training.optimizer_cpu_offload` 只有 MoE 草稿模型需要
（fp32 master + Adam moments 就能把 61 GiB 的卡吃满），代价是每步一次 host 往返；开了
就把 `OMP_NUM_THREADS` 设成 `核数 / nproc_per_node`，别让八个 rank 跑 AdamW 时互相抢核。

### 3.4 热启动 vs 断点续训

两个字段完全不同：

- `model.draft_checkpoint_path`：**只load权重**的热启动。
- `training.resume_from`：完整续训（含 optimizer / scheduler / step）。

热启动要求草稿模型**结构完全一致**。**目标模型同架构不代表草稿模型能互相热启动**：
两代 27B 目标模型可以逐字段相同（连 index.json 的 total_size 都一样），但如果两个
recipe 的草稿模型一个是 24 头 / 4 KV / head_dim 256、另一个是 32 头 / 8 KV / 128，
attention 张量就对不上。判断依据是两边的 `configs/*.json`，不是目标模型。

不确定的时候，训完用 `compare_draft_to_official.py` 验一下热启动到底有没有生效——
随机初始化和真微调差好几个数量级，而 serving 的接受率分不出这两者。

---

## 4. `scripts/` 其余脚本

### 4.1 数据生产与清洗

| 脚本 | 用途 |
| --- | --- |
| `prepare_data.py` | 公开数据集 → SpecForge 对话 JSONL。支持 ultrachat / sharegpt / eaglechat / perfectblend 系列 / magpie / opc 等预设，`--sample-size`、`--split-eval`。 |
| `regenerate_train_data.py` | 拿一组在跑的 SGLang / vLLM server 用目标模型重新生成回答，让草稿模型对齐目标模型的输出分布。`--server-address` 可以给多个做负载分摊，`--resume` 断点续跑，`--reasoning save` 保留思维链。**agent 轨迹用 `--regen-last-turn`**：tool response 回答的是原模型发的 tool call，逐轮重生成会让它们答非所问，所以这个模式保留整个前缀（system / user / 历史 tool call / tool response）原样，连同行里的 `tools` 发一次，只追加目标模型接下来写的那一轮（tool call 或最终回答）。行的最后一条必须是 `user` 或 `tool`，结尾的 assistant 当参考答案丢掉；前缀按发出去的样子写回（去掉历史 reasoning）。服务端带 tool parser（vLLM：`--enable-auto-tool-choice --tool-call-parser qwen3_coder`）拿结构化 `tool_calls`，否则 `--tool-choice none` 让调用留在 `content` 里；`--return-token-ids` 额外存下 vLLM 实际 prefill 和采样的 token id，供 `check_chat_format_consistency.py --last-turn` 对拍。产物抓特征时走 `--last-turn-data-path`。 |
| `build_agent_distill_prompts.py` | 把 OpenAI 格式的 agent 轨迹（`<input>/<category>/轨迹数据/<session>.json`）切成 `--regen-last-turn` 的输入：每个 assistant 轮都是一个切点，它之前的消息就是 prompt，`split_type` 标 `tool_call` / `final_answer`。`--max-per-trajectory` 限每条轨迹取几个切点，`--seed` 打乱。 |
| `evaluate_agent_distill.py` | 不需要目标模型和特征，在抓特征之前就判 `--regen-last-turn` 的产出值不值得存。每一遍（如一遍 greedy、两遍采样）各自统计：成功 / 报错 / 跳过和主要失败原因；tool_call vs final_answer 以及和原轨迹的选择一致率（不一致不算错，蒸馏要的就是目标自己的选择）；tool call 按 schema 校验（未知工具、缺必填 / 多余参数、类型、`true/false/null` 会被模板渲染成 Python 字面量）；长度和贴近 `--max-tokens` 的比例；推理 / 正文的重复循环、思考模式下空推理、回答语言与用户不一致。多遍之间在共享 prompt 上比完全相同、轮型相同、调用相同和文本相似度，看采样比 greedy 多带来多少。给 `--tokenizer-path` 时按 token 计长度，`--count-prompt-tokens` 顺带估离线特征磁盘。 |
| `normalize_thinking_field.py` | 把塞在 `content` 里的思维链搬到 `reasoning_content`。蒸馏语料常见形态是「思考 + 裸 `</think>` + 答案」挤在一个字符串里，外加一个空的 `thinking` 字段——Qwen3.6 的模板碰巧能救，但救得静默且有损，而且只要 `reasoning_content` 存在但为空就彻底失效。`--verify` 会逐行证明改写前后渲染出同样的 token，拆不干净的行进 `--skipped-file-path`，不瞎猜。 |
| `expand_reasoning_conversations.py` | 把对话级的 JSONL 拆成「一次 assistant 生成 = 一行训练样本」。 |
| `convert_conversations_to_preformatted.py` | 对话 JSONL → 预渲染 `text` JSONL。用目标 tokenizer 自己的模板渲染，`reasoning_content` 和 `tool_calls` 走训练同一套 parser，顶层 tool schema 也会传给 `apply_chat_template`。 |

### 4.2 数据体检（上机前跑这几条）

| 脚本 | 用途 |
| --- | --- |
| `check_chat_format_consistency.py` | **训推一致性的主力工具。** 训练是 teacher forcing，数据集的 token 流**就是**训练信号；serving 用同一个模板但 `add_generation_prompt=True`、assistant 文本由目标模型自己产出。这个脚本把两边都渲染出来逐 token diff。默认模式扫全语料统计各类渲染风险，`--show --record N` 打印单条：训练文本、loss mask 区间、serving prompt、以及两条 token 流第一次分叉的位置。`--last-turn` 用于 `--regen-last-turn` 的 agent 行：serving prompt 是除最后一条外的全部消息（带 `tools`），只监督最后一个 assistant 轮；行里有 `regen_token_ids` 时直接和服务端实际用的 token 对拍。 |
| `diagnose_label_agreement.py` | 读离线 DSpark 特征和目标的 `lm_head`，对每个被监督的 label 比较它和 `argmax(lm_head(target_last_hidden_states[t-1]))`（训练用的同一个 teacher）。用这个目标 greedy 重生成的数据应当几乎处处一致，数值上的近似平局只占一两个百分点；某个领域或位置段明显偏低，说明那部分不是这个目标 greedy 写出来的（重生成时用了非无损投机、权重不同、模板不一致），草稿模型在学目标永远不会验证通过的 token。按 CoT / NoCoT、推理区 / 正文区（以 `</think>` 为界）、label 在本轮内的偏移拆分，另报样本长度、多轮占比、锚点覆盖率、重复循环标记。`--workers` 个 DataLoader 进程读盘预处理，主进程只在卡上跑 lm_head。 |
| `probe_target_agreement.py` | 问目标模型「这份语料你认不认」。格式一致只说明布局对得上，不说明这些文本是目标模型会产出的文本。`--mode teacher-force`（默认）把整条 token 流带 `echo` 发给 vLLM 读 prompt logprobs，在 loss mask 区域内、以 `</think>` 为界分别报 NLL / PPL / 语料 token 恰好是目标模型 argmax 的比例。最后这个数是**诊断指标，不是接受率上限**：DSpark 蒸馏的是目标的分布、serving 时的上下文也由目标自己生成，所以它偏低并不直接封顶接受率；它说明的是语料不是这个目标 greedy 写出来的，以语料 token 为 label 的那部分监督在教目标不会给出的 token（逐位置拆分见 `diagnose_label_agreement.py`）。`--mode freerun` 则是让它从 `<think>\n` 开始自己贪心解码，对比它实际吐的 token。 |
| `filter_trainable_conversations.py` | 用真实的 tokenizer + 模板 + `--max-length` 过一遍，只留下 loss mask 里有 N 个**连续**可训练 token 的行。默认 N=2，正好是 DSpark 的锚点下限。抓特征前必跑。 |
| `validate_regenerated_data.py` | 重生成数据的结构校验：角色交替、空内容、重复行、`--expect-reasoning` / `--expect-non-reasoning` 断言。 |
| `stat_preformatted_tokens.py` | 预渲染 JSONL 的 token 长度分布。定 `--max-length` 之前看一眼。 |
| `conversation_validation.py` | 不是命令行工具，是上面几个脚本共用的校验函数。 |

### 4.3 容量估算

| 脚本 | 用途 |
| --- | --- |
| `estimate_offline_storage.py` | **抓特征前必跑。** 完整复现 prepare 对每一行做的事（JSONL 加载、模板渲染与 loss mask、`--max-length` 截断、`--minimum-valid-tokens`、DSpark 的相邻两 token 过滤），再按 DSpark 的落盘 schema 算体积——还会复现 shuffle 顺序、DP 分片和 `drop_last`，所以 `--batch-size > 1` 的 padding 放大也算得准。DeepSeek-V4 bf16 下是每 token 32784 字节。另一半用处是 `--output-dir`：把 prepare 用不了的行（超长、渲染失败、不可训练）剔掉后重写一份数据集，让 prepare 一遍过。 |
| `estimate_dspark_offline_storage.py` | 同类，但从预渲染数据的实际长度出发，支持 `--compression-ratio`、`--keep-rate`、`--archive-overhead-bytes` 这些更细的假设。 |

### 4.4 特征目录体检

| 脚本 | 用途 |
| --- | --- |
| `scan_offline_feature_eligibility.py` | 扫已经存在的 `.ckpt` / `.ckpt.gz` 树，检查在给定 `--max-length` 下还有多少样本满足「截断后仍有相邻两个监督 token」。不把 hidden states 读进训练进程。`--invalid-paths-output` 会把不合格的文件路径列出来。**改了训练 `data.max_length` 之后跑一遍**，就知道会掉多少样本。 |

### 4.5 导出与上机

这一串是 DeepSeek-V4 DSpark 上 vLLM-Ascend 踩出来的，顺序大致是：

| 脚本 | 用途 |
| --- | --- |
| `prepare_dspark_serving_config.py` | `export_to_hf` 写出来的目录 `config.json` 里是 SpecForge 的架构名（`DeepseekV4DSparkDraftModel` / `deepseek_v4_dspark`），vLLM 在进到 DSpark 代码之前就会解析失败。这个脚本原地改成 serving 认的名字，训练侧的原版留在旁边的 `config.json.specforge-training`，还能交回 `AutoDraftModel.from_pretrained`。 |
| `export_dspark_ascend_w8a8.py` | BF16 草稿目录 → 昇腾 ModelSlim W8A8。**不是可选项**：BF16 草稿目录能干净加载、参数全填满，然后接受率低于 1%（2026-09-03 实测）；同样的权重按 INT8 从独立目录出就和 same-checkpoint 基线完全对齐（200 条 gsm8k 上 55.8% vs 55.4%）。只做发布 recipe 的最后一级 `linear_quant`，不重跑 QuaRot——那是一次性的基变换，已经烘进 0731 权重里了，再转一次就转过头了。 |
| `check_dspark_serving_names.py` | vLLM-Ascend 的 DSpark loader 对认不出的张量名是静默 `continue`，而 vLLM 自己的「参数未加载」兜底对这类模块不生效——于是一个 BF16 草稿可以带着从没被填过的参数干净启动。这个脚本只读 safetensors header，镜像那套 remap，报出「映射到虚无的名字」和「撞到同一个参数上的名字」。 |
| `diff_dspark_serving_config.py` | 逐字段对比草稿 config 和目标 config。same-checkpoint 模式下草稿的 `hf_config` 直接取自目标；换成独立草稿目录后这些字段就全由我们负责了，而大部分字段改了**不改变任何张量形状**——不会报错，只是让草稿模型变废。字段清单按 vLLM-Ascend 实际会读的那些列。 |
| `compare_draft_to_official.py` | 回答一个问题：热启动到底生效没有。随机初始化的草稿模型在每个张量上的 relative L2 都接近 sqrt(2)，真从官方权重微调出来的低好几个数量级。**看 `relative_l2` 不要看 `cosine`**——余弦对大矩阵上优化器真正造成的位移几乎不敏感，而且在半亿元素上用 float32 算本身就不可靠（实测在 bit 完全相同的张量上读出过 1.22）。 |
| `audit_deepseek_v4_dspark_checkpoint.py` | 官方 V4 DSpark checkpoint 的只读结构 + 量化审计：读 safetensors header，列出所有 `mtp.*` 张量，和 meta device 上的 SpecForge 模型对名字和形状；不加 `--metadata-only` 还会抽一个 FP4 expert 和一个 block-FP8 投影跟 DeepSeek `convert.py` 的等价实现对拍。不修改任何文件。 |

`warm_start_from_mtp.py`：Qwen3.8-Flash-Next 的 MoE 草稿从目标自带的 MTP 层热启动。读目标目录里
`mtp.layers.0.*`（官方 BF16，或把 MTP 原样透传成 BF16 的 W8A8 导出都行），把 attention（含输出门）、
q/k norm（目标是 `x*(1+w)`、草稿是 `x*w`，拷贝时加 1）、router、路由专家（`gate_up_proj` 拆成
`gate_proj`/`up_proj`）和共享专家拷进草稿的每一层，其余（`fc`、层 norm、Markov / confidence head）
保持随机初始化，写成预训练目录，训练时 `model.draft_checkpoint_path=<目录>`；EP 下每个 rank 只加载
自己那份专家。64 专家组必须指明从哪些 MTP 专家开始：`--expert-ids`（逗号列表或 JSON 文件）或
`--expert-selection stride`（等间隔）。只用 CPU；draft 直接按 BF16 构造（512 专家组 24.3 GiB，64 专家组 3.7 GiB），再加读入的 MTP 层约 4.8 GiB，512 专家组按峰值约 32 GiB 主机内存准备。

### 4.6 评测集构造

| 脚本 | 用途 |
| --- | --- |
| `build_dsv4_completion_testset.py` | 领域 SFT 对话 → DeepSeek-V4 的 `/v1/completions` 测试集。每条源记录最多出一个样本：最后一个 assistant 轮是生成目标，之前的全部消息按 vLLM 渲染 DeepSeek-V4 chat 请求的方式拼成一个字符串，评测时原样发给 `/v1/completions`。渲染调的是 `specforge/data/encoding_dsv4.py`（vLLM `deepseek_v4_encoding.py` 的逐字拷贝），并复现 vLLM 的请求侧处理（思考开关、reasoning effort 映射、tools 放置、`--default-chat-template-kwargs`）。和官方 0731 encoder 不同的两处请求侧选择可切：`--tools-placement`、`--effort-semantics`。`--mode thinking / no_thinking / default / both`；`default` 按服务端默认参数解析成实际模式并写进文件名。只保留目标长度 > `--min-target-tokens`（默认 100）的记录；`--bos auto` 保证服务端看到的恰好是一个 BOS（逐条校验）。数据里的 Qwen 式 `/think` `/no_think` 对 V4 只是普通文本，默认保留并计数，`--qwen-think-switch strip` 去掉。 |

### 4.7 设备与算子探针

| 脚本 | 用途 |
| --- | --- |
| `probe_npu_fusion_attention.py` | 在昇腾机器上跑，回答 `torch_npu.npu_fusion_attention` 能不能替掉 DSpark 的 SDPA。逐条验：op 在不在、`atten_mask` 的极性、`pse` 是在 `scale` 之前还是之后加、**梯度到不到 `pse`**（可学习的 per-head `attn_sink` 是训练参数，悄悄吞掉它的梯度的路径再快也不能用）、非零 sink 下前向和梯度对不对、context 全被 mask 掉的 block 还留不留那个未屏蔽的零值 sink。每一条都和本文件里的参考实现对拍，所以挂了就是算子的问题。 |

### 4.8 端到端闸门 `scripts/gates/`

`scripts/gates/README.md` 里是一份「单样本过拟合」验证流程：用目标模型重生成十条样本 →
在上面把 DSpark 训到过拟合 → 导出、起 SGLang、验证一个完整的 16 token draft block 被全盘接受。
换模型、换算法、改动训练路径之后拿它做最短的闭环。

| 文件 | 用途 |
| --- | --- |
| `gates/_e2e_common.sh` | 共用 shell 函数。`gate_report_tcp_ports` 会把 capture / serving / Mooncake 的端口占用一次性列出来（只报告，不杀进程）。 |
| `gates/run_dflash_chat_serving_gate.py` | DFlash 系的 chat serving 闸门。 |
| `gates/normalize_dflash_export.py` | 闸门用的导出归一化。 |

### 4.9 环境补丁

| 脚本 | 用途 |
| --- | --- |
| `apply_sglang_spec_capture_patch.sh` | 给**已安装的** sglang（site-packages）打 spec-capture 补丁。幂等性是按**内容**判的不是按存在判的：应用过的补丁文本记在树旁边，补丁改了就先反向撤销旧的再打新的，不会在缓存的 venv / runner 上留一个过期版本。打补丁之前就存在的树，只有反向 dry-run 证明和当前补丁逐字节一致才会被接管，其余情况直接报错退出。默认按已安装的 sglang 版本自动选 `v0.5.14` / `v0.5.18` 目录（其他版本必须显式 `--target`），`--reverse` 撤销。0.5.18 + 昇腾 Mooncake 还要手动叠加 `patches/sglang/v0.5.18/spec-capture-ascend-mount.patch`（0.5.14 的补丁里已经包含）。 |

---

## 5. 关于这份文档的位置

放在 `scripts/README.md`，理由：

- 三条主线里有两条（`prepare_hidden_states.py`、`build_vocab_mapping.py`）就在这个目录，
  第三条（`specforge train`）的上下文也全在这里——找工具的人第一眼会看的就是这。
- 仓库根的 `README.md` 是本 fork 的首页（分支构成、模型适配状态、新增能力总览、
  文档导航），只讲"有什么、去哪看"；具体怎么跑写在这里。合并上游时根 README
  冲突一律保留我们的版本，上游介绍在首页末尾留一段摘要。
- `docs/` 是 sphinx 文档树，有自己的 toctree 和风格；往里塞一份中文作业手册要连带动
  `index.rst`。
- `examples/configs/README.md` 已经在管 recipe 目录的索引，两边职责不重叠。

相关的其他文档：

- `examples/configs/README.md`——recipe 目录索引，命名规则
- `docs/sections/basic_usage/training.md`——训练配置字段的完整说明、方法/拓扑支持矩阵
- `docs/sections/basic_usage/data_preparation.md`——数据准备
- `scripts/gates/README.md`——单样本过拟合端到端验证
- `my_docs/`——每次适配的过程记录和结论（按日期命名）
