# DeepSeek-V4 多数据集离线准备与官方 encoder 适配

本文记录 2026-09-10 ~ 09-14 对 `prepare_hidden_states.py` 和 `deepseek-v4` 数据预处理的改动：
为什么要改、渲染和 loss mask 的最终契约、新的命令行用法，以及用真实 tokenizer 做的验证。

## 1. 改之前的问题

目标是把三份数据一起做离线特征：

| 文件 | 内容 | 希望的监督范围 |
|---|---|---|
| `cot.jsonl` | user → assistant（带 `reasoning_content`） | 所有 assistant 轮 |
| `nocot.jsonl` | user → assistant（无 reasoning） | 所有 assistant 轮 |
| `trace_final_answer.jsonl` | system(带 tools) → user → 多轮 tool call / tool 结果 → 最终回答 | 只有最后一个 assistant（前面各轮是别的模型写的） |

旧链路对这三份数据有四处问题，其中三处是静默的：

1. **trace 被整条丢掉。** 它用 OpenAI 的 `messages` 字段，`safe_conversations_generator`
   只读 `conversations`，于是得到空对话，被 `preprocess_conversations` 跳过。
2. **tools schema 丢失。** trace 的 tools 挂在 system 消息上，`GeneralParser` 只取
   system 的 `content`。
3. **tool call、tool 结果、reasoning 全丢。** DeepSeek-V4 的 checkpoint tokenizer 没有
   `chat_template`（`tokenizer_config.json` 里确实没有这个字段），所以总是走
   `GeneralParser` 的 fallback，而 fallback 只拼每条消息的 `content`。
4. **prepare 不能按文件区分监督范围。** 只接受一个 `--data-path`，也没有
   `--train-only-last-turn`（在线训练的 `data.train_only_last_turn` 有，离线准备没有）。

luwan233 的 [fg11991/specforge#1](https://github.com/fg11991/specforge/pull/1) 在 `ThinkingParser`
里加了一个 fallback：tokenizer 没有 chat_template 时手写拼接，只给最后一个 assistant 加
`<think>…</think>`。它修了第 3 条里的 reasoning，但 serving 端（vLLM）并不走 jinja 模板，而是一份
专门的 Python encoder，手写 fallback 只能近似它。已知差异：不渲染 tool call、tool 结果和 tools
schema；历史轮和无 reasoning 的轮少了 `</think>`；没有"声明了 tools 就保留全部 reasoning"的规则。
所以本次不再近似，而是把 serving 的 encoder 原样拷进来，单独做一个 parser：`ThinkingParser`
是 qwen3 / kimi 等"调 tokenizer 模板"的共用路径，DSV4 根本不经过 tokenizer 模板，放进去只会让
共用路径多一条特殊分支。PR #1 测试想守住的行为（无 tools 的多轮只保留最后一轮 reasoning）仍然成立。

## 2. 渲染：和 vLLM 的 `deepseek_v4` tokenizer mode 逐字一致

serving 用 vLLM-Ascend（vLLM 0.27，`--tokenizer-mode deepseek_v4`）。vLLM-Ascend 没有 patch 这条
渲染链路：每个 chat 请求都由 vLLM 的 `vllm/tokenizers/deepseek_v4.py` 调
`deepseek_v4_encoding.encode_messages` 渲染成字符串，再 `encode(..., add_special_tokens=False)`。
训练数据用同一个 encoder、按同样的请求处理渲染，target 采出来的 hidden states 才和推理时一致。

- `specforge/data/encoding_dsv4.py`：原样拷贝 vLLM `vllm/tokenizers/deepseek_v4_encoding.py`
  （commit `3d04f15ac`，只加了一段来源说明）。以后从 vLLM 那份同步，不要在这里改。
- `DeepSeekV4Parser`（`parser_type="deepseek-v4"`）按 vLLM 处理请求的方式清洗字段，再调 encoder：
  - `reasoning_content` 改名为 `reasoning`（vLLM `ChatCompletionRequest._normalize_messages_before`）。
  - system 消息上的 `tools` 当作请求级 `tools`：vLLM 只在 developer 消息上保留 tools，trajectory
    的 tools 在 serving 时是请求参数；`DeepseekV4Tokenizer.apply_chat_template` 总是在最前面**新插
    一条** system 消息放 tools，排在原来的 system prompt 之前。行级 `tools` 同样处理。
  - 只要有一个 assistant 带非空 reasoning 就用 thinking 模式（相当于请求开了 `enable_thinking`），
    否则用 chat 模式；`drop_thinking=True`、`reasoning_effort=None`（不加 max 前缀），都是 vLLM 的
    默认值。nocot 行里的 `think: true` 字段不参与判断。
  - `tool` 消息由 encoder 合并成 `<｜User｜><tool_result>…</tool_result>`；`tool_calls` 渲染成 DSML 块。

reasoning 保留规则由 encoder 决定，和 serving 完全一致：

| 数据 | 渲染结果 |
|---|---|
| 单轮带 reasoning | `<bos><｜User｜>Q<｜Assistant｜><think>R</think>A<eos>` |
| 单轮无 reasoning | `<bos><｜User｜>Q<｜Assistant｜></think>A<eos>` |
| 多轮、无 tools | 最后一个 user 之前的 assistant 丢 reasoning：`…<｜Assistant｜></think>A1<eos><｜User｜>Q2<｜Assistant｜><think>R2</think>A2<eos>` |
| 声明了 tools | 每一轮 reasoning 都保留（encoder 看到 tools 就关掉 `drop_thinking`） |

## 3. loss mask 契约

每个 user 轮末尾由模板写入 `<｜Assistant｜>` 加一个 prompt 侧的 `<think>`（thinking）或
`</think>`（chat / 被丢弃 reasoning 的历史轮）。这个分隔符不是模型生成的，所以监督从它后面
开始，一直到 `<｜end▁of▁sentence｜>`（含）：

- 监督：reasoning 正文、模型自己输出的 `</think>`、answer、DSML 工具调用块、eos。
- 不监督：system（含 tools schema）、user、`<tool_result>`、prompt 侧的 `<think>` / `</think>`。

这里和旧模板（以及 PR #1）有一处刻意的不同：旧模板用 `ignore_token` 把所有 `<think>` /
`</think>` 都排除，模型在 reasoning 结束时生成的 `</think>` 也没有监督，drafter 在这个位置
学不到东西。现在只排除 prompt 侧那个。

`--train-only-last-turn` / `--last-turn-data-path` 只监督最后一个 assistant span。

## 4. `prepare_hidden_states.py` 新用法

```bash
torchrun --nproc_per_node=8 scripts/prepare_hidden_states.py \
  --strategy dspark \
  --target-model-path <DeepSeek-V4 checkpoint> \
  --draft-model-config configs/deepseek-v4-flash-dspark.json \
  --data-path cot.jsonl nocot.jsonl \
  --last-turn-data-path trace_final_answer.jsonl \
  --output-path ./cache/hidden_states/dsv4-mix-0910 \
  --chat-template deepseek-v4 \
  --max-length <覆盖 trace 长度> \
  --minimum-valid-tokens 10 \
  --tp-size 8 --batch-size 1 \
  --sglang-attention-backend ascend \
  --trust-remote-code
```

| 参数 | 含义 |
|---|---|
| `--data-path P [P ...]` | 监督每个 assistant 轮 |
| `--last-turn-data-path P [P ...]` | 只监督最后一个 assistant 轮 |
| `--train-only-last-turn` | 让 `--data-path` 的文件也只监督最后一轮（和训练配置 `data.train_only_last_turn` 同义） |
| `--shuffle-seed`（默认 42） | 每个文件内部 shuffle 和跨文件交错都用这个 seed |
| `--no-shuffle` | 按命令行顺序拼接，不交错（文件内部仍然 shuffle） |
| `--print-samples` | rank 0 在每个文件分词过滤后打印前 5 条处理结果：渲染后的对话（监督区间用 `<<LOSS>>…<</LOSS>>` 标出）和游程编码的 loss mask。上机采特征前先用它确认渲染对不对 |

流程：每个文件单独加载、单独分词（各自有 processed-dataset 缓存），打印每个文件的行数、保留
样本数、监督 token 数；然后合并、按 seed 交错、按 `--num-samples` 截断；vocab mapping 用合并后的数据生成。

需要注意的行为变化：

- **`--num-samples` 截的是合并后的数据集**，所以各文件按比例保留。代价是即使只要少量
  样本，也会先把所有文件分完词。原来无 filter 时是在分词前截取原始数据的前 N 行。
- **缓存 key 变了。** 新 key 包含文件路径、大小、mtime、监督模式、seed，以及 DSV4 渲染版本号
  （`_RENDERER_VERSIONS`）；所以第一次运行会重新分词，就地改过的文件也不会命中旧缓存。
- **`dataset_manifest.json`。** 输出目录里会记录数据来源、模式、seed、样本数。特征文件按
  样本下标命名，已存在的会被跳过，所以脚本拒绝往"manifest 不一致"或"有特征但没有 manifest"
  的目录里续跑，要求换一个新的 `--output-path`。
- 离线训练本身每个 epoch 还会再 shuffle（`launch.py`）。prepare 阶段交错的作用是让很长的
  trace 样本均匀分到各 DP rank，以及让 `--num-samples` 截到的是混合样本。

`scripts/filter_trainable_conversations.py` 也支持 `messages` 字段了。先过滤再准备时，trace
文件用 `--train-only-last-turn` 单独跑一次。

## 5. 和 vLLM 请求路径逐 token 核对

在本机模拟 vLLM 处理一个 OpenAI 请求的全过程：`reasoning_content` 改名、`chat_utils` 的消息解析和
tool_calls 参数解析、`DeepseekV4Tokenizer.apply_chat_template` 插 tools，encoder 直接 import vLLM 的
`deepseek_v4_encoding.py`；再用 vLLM 同款 `TokenizersBackend` 加载 HF `deepseek-ai/DeepSeek-V4-Flash`
的 `tokenizer.json` 分词。对每个 assistant 轮 i，vLLM 送进 target 的 prompt 是 `render(req[:i])`，
target 接着生成到 `render(req[:i+1])` 为止；训练侧必须输入 `render(req)` 本身，并且恰好监督这些生成区间。

| 数据 | 模式 | input_ids 与 vLLM 一致 | 监督区间 = vLLM 生成的 token | 总 token | 监督 token |
|---|---|---|---|---|---|
| cot | 所有轮 | 是 | 是 | 2349 | 2333 |
| nocot | 所有轮 | 是 | 是 | 179 | 144 |
| trace | 只最后一轮 | 是 | 是 | 24451 | 3576（1 段） |
| trace | 所有轮（对照） | 是 | 是 | 24451 | 7490（4 段，前 3 段以 DSML 工具调用 + eos 结尾） |

`<think>`、`</think>`、`<｜Assistant｜>`、`<｜User｜>`、bos、eos 都是单个 token，所以 prompt 的
token 永远是整条对话 token 的前缀。

第一版照 SGLang 的做法把 tools 接在 system prompt 后面，同一个核对下 trace 的
input_ids 与 vLLM 不一致；vLLM 是在最前面单独插一条 system 放 tools。这一版已改正。

这个核对依赖两条对 serving 请求的假设，数据本身看不出来：

- 带 reasoning 的样本在 serving 时是开着 thinking 发的（`enable_thinking=True` 或非 `none` 的
  `reasoning_effort`），且没有用 `reasoning_effort=max/xhigh`（那会在开头多一段 Reasoning Effort 前缀）。
- agent 在多轮 tool call 时把上一轮的 reasoning 以 `reasoning_content` / `reasoning` 回传。没回传的话，
  serving 端历史轮会渲染成 `<think></think>`，和训练里带完整 reasoning 的上下文不同。

**trace 样本有 24451 token。** 截断是从右边截，而最后一轮在最末尾：`--max-length 4096`
会把要监督的最后一轮整个截掉，这条样本随即被 `--minimum-valid-tokens` / DSpark
loss-mask filter 过滤。`--max-length` 至少要覆盖 trace 的长度；每个文件打印的样本数能
直接看出被截掉了多少。

## 6. 代码位置

- `specforge/data/encoding_dsv4.py`：原样拷贝的 vLLM 0.27 DSV4 encoder（本身只含编码部分）
- `specforge/data/parse.py`：`DeepSeekV4Parser`；`GeneralParser._encode_with_loss_mask`（从 `parse` 里原样抽出来，行为不变）
- `specforge/data/template.py`：`deepseek-v4` 切到新 parser 和新 span 规则
- `specforge/utils.py`：`safe_conversations_generator` 支持 `messages`
- `scripts/prepare_hidden_states.py`：多数据源、交错、manifest
- `scripts/filter_trainable_conversations.py`：支持 `messages`
- 测试：`tests/test_data/test_deepseek_v4_parser.py`、`tests/test_scripts/test_prepare_hidden_states_sources.py`

## 7. 上机后补充的注意事项（09-12 ~ 09-14）

1. **`--batch-size` 用 1。** batch 大于 1 时，collator 的 padding 会被一起采集保存：每个特征文件的长度
   变成同一 batch 里最长的那条，磁盘按最长样本付费；而且 `DataLoader(drop_last=True)` 会丢掉每个
   rank 最后一个不满的 batch。bs=32 还直接把 SGLang 的 KV 池撑爆过（`Prefill out of memory. Try to
   allocate 509888 tokens. Available tokens: 117888`）。
2. **训练的 `data.max_length` 不能比 prepare 的 `--max-length` 小太多。** 训练侧的 normalizer 会按
   `data.max_length` 从右边截（保留开头），last-turn 样本的监督在末尾，截没了就报
   `offline DFlash-family samples require two consecutive supervised tokens` 并中断训练。
   09-14 的这个报错就是 prepare 用 32768、训练用 recipe 默认的 4096 造成的。两边保持一致最省事。
3. **多个数据源是按顺序处理的。** 日志里先看到 `--data-path` 的文件分词完，才开始 `--last-turn-data-path`
   的文件，不是漏处理。
4. **`role: tool` 的消息可以正常处理。** encoder 会把连续的 tool 消息合并进
   `<｜User｜><tool_result>…</tool_result>`，不参与监督。
5. 长度过滤、磁盘估算见 `02_离线特征磁盘估算与长度过滤.md`。
