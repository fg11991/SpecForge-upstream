# DSpark online 训练:tige 多节点上机实录与踩坑清单

- 日期:2026-08-13(排障与记录:2026-08-14)
- 平台:tige / MoXing,昇腾 NPU,每节点 8 卡
- 代码:`feat/dspark-vocab-mapping`
- 模型:Qwen3.6-27B(target)+ DSpark draft
- 规模:capture 5 节点(10 个 TP=4 server)+ 训练 3 节点(24 rank)
- 前置文档:[`2026-08-11_DSpark_Online训练_单机打通与tige上机方案.md`](2026-08-11_DSpark_Online训练_单机打通与tige上机方案.md) —— 本文是那份方案第三部分的**执行结果**

> **行号基准**:本文所有 `file.py:NNN` 取自 `690f5d8`(`dsv4-dspark-moe`)。
> 上机跑的 `feat/dspark-vocab-mapping` 与之**有偏移** —— 实测同一处
> `producer must be a direct single process` 检查,上机报 `launch_plan.py:741`,
> 本文档基准是 `launch_plan.py:794`。**按符号名 grep,不要按行号跳转。**

---

## 0. 三句话

1. 08-11 方案里的两 job rendezvous 脚本在 tige 上跑通了,端到端链路(capture → Mooncake → producer → consumer → 训练步)在 **2 capture + 2 train** 和 **5 capture + 3 train** 两个规模下都走通。
2. 全程共踩 8 个坑,**没有一个是算法或数据问题**,全部是环境注入、脚本 rendezvous、配置加载顺序这三类工程问题。
3. 第一个故障(server 被 SIGKILL)**至今没有闭环解释**,见 §4.3;其余 7 个都定位到了代码依据。

---

## 1. 背景:这次要验证什么

08-11 的方案文档给出了两 job 架构和脚本骨架,但结尾"尚未验证"表里有四项,本次上机要打掉的是前两项:

| 项 | 本次结果 |
|---|---|
| 多节点 Mooncake 跨机传输(此前只验过单机 loopback) | **已通过**,2+2 与 5+3 两个规模 |
| 脚本 rendezvous 机制 | **已通过**,但踩了 4 个坑,见 §3.2 |
| online/offline 数值一致性 | 仍未做 |
| 27B 长跑下 capture/训练配比是否真是 4:1 | 仍未做 |

架构不变:job1 = mooncake_master + N×sglang capture server + producer(node0),
job2 = consumer(每节点 8 rank)。地址通过共享盘 `RUN_ROOT` 传递。

---

## 2. 全流程时间线

按实际发生顺序,每一步的现象和处置。**这一节是排障路径,可复用的最终流程见 §7。**

| # | 现象 | 处置 | 详见 |
|---|---|---|---|
| 1 | worker 节点两个 server 都 `Killed`,master 看起来正常 | 补 CANN `set_env.sh` + `PYTHONPATH` 后可启动 | §3.1 / §4.3 |
| 2 | 起 server 时控制台无任何输出,不知道进行到哪 | 重定向改 `tee` + health 循环打进度 | §3.3 |
| 3 | server 全起来了、4 个 `.url` 都在,但 `.cluster_ready` 不生成 | `CAPTURE_NNODES` 默认 5、实际 2 节点 | §3.2 |
| 4 | 同上,第二次 | 复制错 config 文件 | §3.2 |
| 5 | producer 起不来:`producer must be a direct single process` | tige 注入了 5 个 torchrun 环境变量,需全部 `unset` | §3.4 |
| 6 | producer 停在 `drive_producer enter` 不动 | **正常**,它在阻塞等 consumer 握手 | §3.5 |
| 7 | 2+2 冒烟"跑起来了"但只走了 3 步 | 63 refs / quantum 16,尾部 15 条被 drop_last 丢弃 | §3.6 |
| 8 | 改 5+3 后 `--plan` 报 `master_addr is required when nnodes > 1` | YAML 必须自洽,CLI override 是事后叠加 | §3.7 |
| 9 | consumer 8 个 rank 全在 `waiting ... buffered=0` | producer 还在 tokenize,未开始发请求 | §3.8 |

最终状态:producer 完成 tokenize(42968 → 38790 条),filter 耗时 21 秒,进入等待 consumer 握手。

---

## 2.5 关键代码落点

排障过程中确认过的位置,按主题组织。**行号基准见文首警告。**

### 启动与角色解析

| 位置 | 符号 | 时机 | 做什么 |
|---|---|---|---|
| `launch_plan.py:31` | `_DIST_ENV` | — | `("RANK","WORLD_SIZE","LOCAL_RANK","MASTER_ADDR","MASTER_PORT")` |
| `launch_plan.py:180` | `_distributed_state()` | 计划期 | 5 个变量**全在**→ 判定"我在 torchrun 里";**部分在**→ 抛 `distributed environment is incomplete` |
| `launch_plan.py:794` | — | 计划期 | `role == "producer"` 且 `WORLD_SIZE > 1` → 抛 `producer must be a direct single process` |
| `launch_plan.py:809` | — | 计划期 | `distributed=True` 时 consumer 走 `LaunchPlan("worker", ...)`,**不 self-launch torchrun**,只跑单 rank |

### 配置加载与校验

| 位置 | 符号 | 做什么 |
|---|---|---|
| `schema.py:1041` | `load_config()` | **两步**:`Config.from_file(path)` 先独立跑完整校验,`apply_overrides()` 之后才叠加 |
| `schema.py:267` | `_validate_topology` | `nnodes > 1` 且 `master_addr` 为空 → 报错 |
| `schema.py:166` | `_exactly_one_source` | `train_data_path` / `prompts_path` / `hidden_states_path` 恰好设一个 |
| `schema.py:980` | `Config.mode` | `"offline" if data.hidden_states_path else "online"` —— **没有别的开关** |
| `schema.py:432` | `peer_wait_timeout_s` | 默认 `None` = 无限等 |
| `StrictConfigModel` | — | `extra="forbid"`,多一个 key 就 fail |

### 流控与派发

| 位置 | 符号 | 做什么 |
|---|---|---|
| `launch.py:1008` | quantum 等待循环 | producer 阻塞等 `channel.consumer_quantum()`,**循环内不打任何日志** |
| `launch.py:1029` | 水位校验 | 握手后校验 `in_flight_high/low_watermark >= consumer_quantum` |
| `launch.py:1634` | `publish_consumer_quantum()` | `quantum = dp_size × batch_size × accumulation_steps`,**consumer 算、producer 读** |
| `launch.py:867` | docstring | `watermark can overshoot by up to N × producer_concurrency × lease` |
| `ref_distributor.py:25` | docstring | 不足一个完整 window 的尾巴 **drop_last 丢弃** |
| `ref_distributor.py:314` | — | `end-of-stream leaves N refs, fewer than one optimizer window` |

### 数据准备(producer 侧)

| 位置 | 符号 | 做什么 |
|---|---|---|
| `assembly.py:399` | cache_key 选择 | `cfg.data.cache_key` 非空 → **跳过** `_prompt_cache_key()` |
| `assembly.py:345` | `_prompt_cache_key` | `hashlib.sha256()` **整个 jsonl 文件**,静默无进度条 |
| `assembly.py:403` | — | `min_loss_tokens` 来自 `algorithm.providers.model.minimum_loss_tokens()`,**无 config 开关** |
| `assembly.py:413` | — | `num_proc = cfg.data.build_dataset_num_proc`,默认 8 |
| `prompt_builder.py:97` | `_prepare_raw_prompts(...)` | raw 路径下 `loss_mask_filter` 硬编码传 `None` |
| `prompt_builder.py:127` | — | 因上一条恒成立,`dataset.select(range(limit))` 会执行 → `max_prompts` **在 tokenize 之前**截断 |
| `prompt_builder.py:185` | `__getitem__` | 逐条复验 min_loss_tokens,不满足直接 `raise ValueError` |

### 角色字段归属

`runtime.*` 的读取路径是 `disaggregated.py:591`(`if role == "producer"`)→ `:601` `_online_flow_window(cfg)` → `:220` 读 `cfg.runtime.in_flight_high_watermark`,`:666/:675` 读 `producer_concurrency` / `producer_lease`。**全部在 producer 分支内**。

### Ascend 相关

| 位置 | 做什么 |
|---|---|
> **以下取自本分支(`feat/dspark-vocab-mapping`)的 patch。** 该文件在不同分支间
> **内容不同,不只是行号偏移** —— `dsv4-dspark-moe` 上的同一文件多出 `dspark` 取值
> 和 Ascend CPU-mount 逻辑。核对 patch 行为时务必确认当前分支。

| 位置 | 做什么 |
|---|---|
| `spec-capture.patch:289` | `if spec_capture_method == "dflash"` → 置 `dflash_use_aux_hidden_state` + `dflash_family_use_aux_hidden_state`;**`else` → 置 `eagle_use_aux_hidden_state`**。是 if/else,不是白名单校验 |
| `spec-capture.patch:325` | `spec_capture_method` 的 help 原文:`'eagle3' or 'dflash'` —— 本分支**没有** `dspark` 取值 |
| `spec-capture.patch:21` | `last_hidden_states_to_store = hidden_states if (capture_hidden_mode.is_full() and aux_hidden_states is not None) else None` —— **不看 capture_method** |
| `spec-capture.patch:534` | 请求里要了 `last_hidden` 却没捕获到 → 直接 `raise`,不静默返回空 |
| `spec-capture.patch:429/432` | 直接把 `MOONCAKE_GLOBAL_SEGMENT_SIZE` / `MOONCAKE_LOCAL_BUFFER_SIZE` 传给 `store.setup()`。**本分支没有 Ascend `allocate_and_mount_segment` 那段**,`local_buffer_size` 不会被强制置 0 |

---

## 3. 踩坑清单

### 3.1 环境:CANN + PYTHONPATH 必须显式 source

**现象**:worker 节点两个 server 进程被 `Killed`,无任何 Python traceback。

**处置**:online 的 server 脚本漏了 offline training 脚本里已有的两行:

```bash
set +u
source /usr/local/Ascend/cann-9.0.0/set_env.sh 2>/dev/null || \
  source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || \
  echo "WARN: set_env.sh not found"
export PYTHONPATH=/usr/local/python3.11.15/lib:$PYTHONPATH   # 必须在 set_env 之后
set -u
```

补上后 server 可正常启动。**但这不构成对 SIGKILL 的解释**,见 §4.3。

**顺带**:探针探的是 `which python3`(`/bin/python3`,3.10.12),而脚本实际跑的是 `python`
(`/usr/local/python3.11.15`)。**探针一直在探错对象**,"环境是好的"这个判断从头到尾没有证据支撑。

### 3.2 rendezvous:三个独立的坑

`.cluster_ready` 是**纯 shell 约定**,`grep -rn cluster_ready` 在代码里零命中。它由 capture job 的 node0 在数够 `.node*.ready` 后 touch,training job 靠它决定何时读 `*.url`。

| 坑 | 表现 | 修 |
|---|---|---|
| `CAPTURE_NNODES` 写死/默认值与实际节点数不符 | server 全好、`.url` 全有,但 `.cluster_ready` 永不出现,training job 无限等 | 必须等于 capture job 实际节点数;循环里打 `ready nodes: N/M` |
| 共享盘残留 | 上次的 `.mooncake_ready` 让 worker 跳过等待、读到**旧 IP**;残留 `.url` 把死掉的 server 塞进 `server_urls` | node0 每次 `rm -rf "$RUN_ROOT"` 重建,或每次换 `RUN_TAG` 目录 |
| 全是隐藏文件 | `ls` 看不到 `.cluster_ready`,误判"没生成" | 用 `ls -la`;`[[ -f ... ]]` 不受影响 |

**计数只看文件数,不校验 rank 号**,所以卡住时可以手动补空 `.ready` 文件救场(`.url` 列表不受影响,因为那是另一组 glob)。但补出来的文件会残留,下次必须清。

**清理引入的新竞态**:node0 `rm -rf` 与 worker 读取存在时序缝隙。处置是 worker 侧不只看文件在不在,`source mooncake.env` 后再 `curl` 一下 metadata server —— 旧 IP 探不通就继续等。不依赖时钟同步。

### 3.3 可见性:重定向吞掉一切

原脚本 `> "$LOG_DIR/server-N-i.log" 2>&1 &`,控制台什么都看不到;而 `mooncake_master` 每 10 秒刷一屏 metrics,把仅有的输出也淹了。

```bash
# server:同时进文件和控制台,加前缀区分
2>&1 | tee "$RUN_ROOT/logs/server-${NODE_RANK}-${i}.log" | sed "s/^/[srv${NODE_RANK}-${i}] /" &

# mooncake_master:反过来,赶进文件别刷屏
> "$RUN_ROOT/logs/mooncake_master.log" 2>&1 &
```

**判读规则**:日志里有 traceback = 环境/配置问题;日志戛然而止、外面一行 `Killed` = 被信号杀。

副作用:`tee` 之后 `$!` 拿到的是 `sed` 的 pid 而非 python 的。

### 3.4 tige 注入的 torchrun 环境变量(最隐蔽的一个)

tige 对多节点 job 会注入 `_DIST_ENV` 那 5 个变量,于是 specforge 认定"我是 torchrun 的一个 rank":

- **producer**:`WORLD_SIZE > 1` → 直接抛 `producer must be a direct single process`
- **consumer**:更麻烦,不报错,而是走 `launch_plan.py:809` 的 worker 分支,**不 self-launch torchrun,只跑单 rank** —— 静默地把 24 卡训练变成 1 卡

**必须 5 个全清**,清一部分会撞 `distributed environment is incomplete`:

```bash
# producer(server 脚本 node0)
env -u RANK -u WORLD_SIZE -u LOCAL_RANK -u MASTER_ADDR -u MASTER_PORT \
  specforge train -c "$CONFIG_PATH" --role producer "deployment.disaggregated.server_urls=[$URLS]"

# consumer(training 脚本):先存值再清,因为 CLI override 还要用
TRAINER_MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
TRAINER_MASTER_PORT="${MASTER_PORT:-29510}"
TRAINER_NNODES="${NNODES:-1}"
TRAINER_NODE_RANK="${NODE_RANK:-0}"
unset RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR MASTER_PORT
```

offline training 脚本里那句 `unset LOCAL_RANK RANK WORLD_SIZE` 只清 3 个 —— 那是给外部
torchrun 重设用的,**照搬到 online 会留下 `MASTER_ADDR`/`MASTER_PORT` 触发 incomplete**。

### 3.5 producer 停在 `drive_producer enter` 是正常的

`launch.py:1008` 的等待循环**不打任何日志**,`progress_interval=30` 的进度输出在握手之后才生效。
现象就是停在那一行不动,而 `peer_wait_timeout_s` 默认 `None` = 永远等。

握手成功的标志:`[producer-timing] ... consumer optimizer window ready quantum=N`。

**建议显式设 `peer_wait_timeout_s`**,否则 consumer 挂了 producer 会无声挂着。

### 3.6 drop_last:样本数不足一个 window 的尾巴会被丢

```
ref-distributor: end-of-stream leaves 15 refs, fewer than one optimizer window
(required global quantum=16: dp_size=16 * refs_per_rank_step=1)
```

2+2 冒烟时 `max_prompts=64` → filter 后 63 条,`quantum = 16` → 只派发 3 个完整 window(48 条),
**训练实际只跑了 3 步就 end-of-stream**。当时看到 FSDP `state_dict_type` 警告刷屏,
误以为"正常在训练",其实是在存 checkpoint 收尾。

这是 `ref_distributor.py:25` 明确的设计语义,不是 bug。**冒烟的样本数必须远大于 quantum,
否则"跑通了"这个结论没有意义。**

### 3.7 YAML 必须自洽,CLI override 救不了它

`load_config()` 是两步:先 `Config.from_file(path)` 独立跑完整校验,再 `apply_overrides()`。
所以 YAML 里写 `nnodes: 3` 而 `master_addr` 留空,会在**读 YAML 阶段**就失败,
根本走不到 CLI 传的 `deployment.trainer.master_addr=...`。

修法是补占位值(和 `server_urls: http://127.0.0.1:30000`、`mooncake_*: 127.0.0.1` 同理):

```yaml
  trainer:
    nnodes: 3
    nproc_per_node: 8
    master_addr: 127.0.0.1     # 占位,运行时被 CLI override
    master_port: 29510
```

**为什么不写 `nnodes: 1` 当占位**:那样万一 CLI 漏传 `nnodes`,会静默降级成单节点训练,
`quantum` 从 24 变成 8,跑得起来但拓扑是错的。写 `3` + 假 addr 则会连不上而明确失败。

### 3.8 配置字段有角色归属,不是所有 override 都在两边生效

同一份 YAML 被两个 job 各读一次,**CLI override 只对自己那个进程生效**。

| 类别 | 字段 | 后果 |
|---|---|---|
| **producer-only** | `data.*` 全部、`training.num_epochs`、`runtime.*` | 加到 training 脚本的 override 里**静默无效** |
| **consumer-only** | `deployment.trainer.*`、`training.max_steps/learning_rate/save_interval/num_anchors/batch_size/accumulation_steps`、`output_dir`、`run_id`、`tracking`、`consumer_state_dir` | — |
| **两边都读,必须一致** | `model.*`、`deployment.disaggregated.control_dir/backend/mooncake_*`、`data.max_length` | 不一致 = 静默错 |

实际踩到的:training 脚本里传 `runtime.in_flight_high_watermark=64` 对 consumer 完全没作用
(consumer 不读 `runtime.*`),当时没出问题只是因为 YAML 里恰好也是 64。

**quantum 这条链有校验兜底**:consumer 按实际拓扑算并发布,producer 是**读**不是自己算,
再校验自己的水位够不够(`launch.py:1029`),不够会明确报错。所以通过 CLI 改 `nnodes` 是安全的。

**实操建议**:CLI override 只留给运行时才知道的值(`server_urls`、`master_addr`、`nnodes`、
`node_rank`),其他一律改 YAML,一次改完两边都对。

---

## 4. 证据强度

### 4.1 已验证(有日志/代码双重支撑)

| 结论 | 证据 |
|---|---|
| 跨机 Mooncake 传输可用 | 2+2 和 5+3 两个规模下 producer→consumer 链路都通,consumer 收到 refs 并完成训练步 |
| **本分支上 `--spec-capture-method` 必须是 `dflash`** | `patch:289` 是 `if == "dflash" ... else eagle3`,本分支无 `dspark` 取值;DSpark 属 dflash family(`dspark/providers.py:11` 导入 `dflash_family_data`),走 `dflash_family_use_aux_hidden_state` 这条线 |
| `dflash` 能正确捕获 DSpark 所需的 `last_hidden` | `patch:21` 的产出条件只看 `capture_hidden_mode.is_full() and aux_hidden_states is not None`,**与 capture_method 无关**;`patch:534` 对缺失是硬报错;上机 `verify_capture_specs` 通过并完成 3 个训练步 |
| `_DIST_ENV` 5 个变量的判定逻辑 | `launch_plan.py:180` 代码 + 上机实际报错文本吻合 |
| `load_config` 先校验 YAML 后叠加 override | `schema.py:1041` 代码 + `--plan` 实际报错吻合 |
| drop_last 语义 | `ref_distributor.py:25` docstring + 上机日志 `leaves 15 refs` 吻合 |
| filter 是轻的一步 | 上机实测 42968 条 21 秒完成 |
| `runtime.*` 为 producer-only | `disaggregated.py:591→601→220` 调用链在 producer 分支内 |

### 4.2 仅代码推理,未上机实测

| 结论 | 强度 |
|---|---|
| `max_prompts` 在 tokenize 之前截断 | 读代码:`prompt_builder.py:97` 硬编码 `loss_mask_filter=None` → `:127` 的 select 恒执行。与 2+2 冒烟"只处理 64 条"的现象一致,但未专门验证 |
| 设 `data.cache_key` 可跳过整文件 sha256 | 读代码 `assembly.py:399`,**未实测**过省了多少时间 |
| `build_dataset_num_proc` 提高能线性加速 | 未实测。上机只跑过默认 8 |
| vocab mapping 必须同时换裁剪版 draft config | 读代码 `planning.py:241/253`;当前 draft config `draft_vocab_size` 缺省 = 不裁剪,**该路径本次完全没走过** |
| consumer 在 `distributed=True` 时只跑单 rank | 读代码 `launch_plan.py:809`。**未故意触发验证过** |

### 4.3 未闭环:第一次 SIGKILL 的真实根因

**这是本文档最需要保留的不确定性。**

- **事实**:worker 节点两个 server 被 `Killed`(bash 对 SIGKILL 的措辞),补上 CANN `set_env.sh` + `PYTHONPATH` 后可正常启动。
- **矛盾**:环境缺失的正常表现是 `ModuleNotFoundError` traceback + 退出码 1,bash **不会打印任何东西**。SIGKILL 说明是被外部杀死的。**"补 PYTHONPATH 就好了"解释不了这个信号。**
- **当时的另一条假设**:host 内存 OOM。每节点并发起 2 个 TP=4 的 27B server,估算加载峰值 ≈ 2 × 4 × (13.5 GiB 分片 + ~3 GiB 运行时) ≈ 132 GiB,叠加 `MOONCAKE_GLOBAL_SEGMENT_SIZE=32 GiB` × 2 server 的 Mooncake 段。
  (注:本分支 `patch:429` 把该值直接传给 `store.setup()`,段落在何种内存上由 vendor Mooncake 决定,未在本环境确认;`dsv4-dspark-moe` 上那段"显式 mount 成 CPU 段"的逻辑**不在本分支**。)
- **为什么没能证实或证伪**:`server-*.log` 的尾部内容和 `dmesg | grep -i oom` **始终没有拿到**。

**可能是两个原因叠加**(环境缺失让某个 TP 子进程异常,平台随后清理整组进程;同时内存本就紧张)。
下次若复现,先做这两件事:

```bash
tail -60 "$RUN_ROOT"/logs/server-*.log
dmesg -T | grep -i -E "oom|killed process" | tail -20
free -g; cat /sys/fs/cgroup/memory.max
```

---

## 5. 验证做到哪一步

**做了**:
- 2 capture + 2 train:端到端跑通,但只走 3 步(§3.6),仅证明链路连通
- 5 capture + 3 train:10 个 server 全部 health 通过,producer 完成 tokenize
  (42968 → 38790 条),进入等待 consumer 握手
- 全流程脚本(清理 → mooncake → server → 端点公布 → producer/consumer)在两个规模下可复现

**没做**:
- **5+3 规模下的完整训练长跑** —— 本次记录截止到 producer 握手前
- online / offline 数值一致性对拍(同一 prompt 两条路各采一次,`target_last_hidden_states` 逐元素比,bf16 容差 2e-2)
- capture/训练算力配比校正 —— 文档估算 27B 需要约 4:1,本次 5:3 ≈ 1.67:1,**capture 大概率是瓶颈**,但没有实测数据
- 聚合带宽是否成为瓶颈(`mooncake_protocol` 全程用 `tcp`,未试 `rdma`)
- vocab mapping 路径(需换裁剪版 draft config)
- `producer_concurrency` / `producer_lease` 调优 —— 全程用 1 / 4,未试更大值

**上机验收顺序建议**:先确认 `consumer optimizer window ready quantum=N` 出现(握手成功),
再看 consumer 是否连续出 step 日志(链路持续),最后才看 loss/acc 曲线。
端到端指标正常会掩盖中间环节的错误。

---

## 6. 容量与性能

**已实测**:

| 项 | 数值 |
|---|---|
| filter 阶段 | 42968 条 / 21 秒(`num_proc=8`) |
| 数据集实际规模 | 42968 条 → filter 后 38790 条 |
| 27B TP=4 server 加载时间 | 数分钟量级(health 循环观测) |

**估算(未实测,推导依据在括号里)**:

| 项 | 估算 | 依据 |
|---|---|---|
| 单样本 feature | ~126 MB | `L(2048) × (5 aux + 1) × hidden(5120) × 2 bytes` |
| 3 训练节点的 quantum | 24 | `dp_size(3×8) × batch_size(1) × accumulation_steps(1)` |
| 38790 条能跑多少步 | 1616 步 | `38790 ÷ 24`,`num_epochs: 1` |
| 每步跨机流量 | ~3 GB | `24 × 126 MB` |
| 聚合带宽需求 | ~1.5 GB/s ≈ 12 Gbps(按 2s/step) | 25GbE 会接近上限 |
| Mooncake 段总容量 | 320 GiB(10 server × 32 GiB) | 需求 `HWM(64) × 126MB × 3 ≈ 24 GB`,充裕 |
| overshoot 上界 | `workers × concurrency × lease` = 10×1×4 = 40 | `launch.py:867` |

**已知的一次性成本**:producer 每次启动要对整个 jsonl 做 sha256(`assembly.py:345`,静默无进度条),
以及首次 tokenize。后者结果缓存在 `cache_dir`,**只要该目录不删就只付一次** ——
所以 `cache_dir` 必须放在 `RUN_ROOT` 之外(server 脚本会 `rm -rf "$RUN_ROOT"`)。

---

## 7. 怎么用

### 7.1 目录约定

```
RUN_ROOT   = .../online/smoke/online_log     # 每次 attempt 被 node0 rm -rf 重建
  ├── mooncake.env / .mooncake_ready / .cluster_ready
  ├── endpoints/node<rank>-<i>.url  +  .node<rank>.ready
  └── logs/server-<rank>-<i>.log  +  mooncake_master.log
CONTROL_DIR = .../online/smoke/control       # 每次 attempt 一并清空,必须在共享盘
CONFIG_PATH = .../online/xxx-online.yaml     # 必须在 RUN_ROOT 之外,否则被删
cache_dir   = .../online/cache               # 必须在 RUN_ROOT 之外,跨 attempt 复用
consumer_state_dir = /tmp/...                # 必须节点本地(SQLite/WAL)
```

### 7.2 job1(capture)关键段

```bash
# 1) node0 独占清理,放在 git fetch 之前,把 worker 读到旧文件的窗口压到最小
if [[ "${NODE_RANK}" == "0" ]]; then
  guard_path "$RUN_ROOT" RUN_ROOT          # rm -rf 前必须校验路径前缀
  rm -rf "$RUN_ROOT" "$CONTROL_DIR"
  mkdir -p "$RUN_ROOT/logs" "$EP_DIR" "$CONTROL_DIR"
fi

# 2) CANN 环境(§3.1)
# 3) node0 起 mooncake_master,日志进文件(§3.3)
# 4) 所有节点等 .mooncake_ready + curl 探活(§3.2)
# 5) 起 server,tee 到控制台(§3.3);health 通过后写 .url,最后 touch .ready
# 6) node0 数够 CAPTURE_NNODES 个 .ready → touch .cluster_ready → 起 producer,
#    env -u 清 5 个变量(§3.4)
```

### 7.3 job2(训练)关键段

```bash
while [[ ! -f "$RUN_ROOT/.cluster_ready" ]]; do sleep 10; done
source "$RUN_ROOT/mooncake.env"
# 先存值再 unset 5 个(§3.4)
rm -rf "$CONSUMER_STATE_DIR"; mkdir -p "$CONSUMER_STATE_DIR"
URLS=$(cat "$EP_DIR"/*.url | awk '{printf "\"%s\",", $0}' | sed 's/,$//')

specforge train -c "$CONFIG_PATH" --role consumer --node-rank "${TRAINER_NODE_RANK}" \
  "deployment.trainer.nnodes=${TRAINER_NNODES}" ... --plan   # 先 dry run
```

**`--role consumer` 下 specforge 自己 self-launch torchrun,不要再套一层外部 torchrun。**

**先跑 `--plan`**:几秒出结果、不起进程,把配置错误一次抓完。本次 §3.7 那个错就是它挡下来的,
否则要等十几分钟加载完 27B 才报。

### 7.4 容易静默失效的五个参数

| 参数 | 坑 |
|---|---|
| **`--spec-capture-method`** | 本分支**只能是 `dflash`**。`patch:289` 是 `if == "dflash" ... else eagle3`,不是白名单校验 —— 写 `dspark`(或任何拼错的值)会**静默**装成 EAGLE3 的 hook。DSpark 走的是 dflash family 那条线 |
| `data.max_prompts` | 冒烟用完必须删,否则样本数不足一个 window 会被 drop_last(§3.6) |
| `data.cache_key` | 一旦显式设置,换数据集/改 `max_length`/`chat_template` **必须手动改 key**,否则静默读旧缓存 |
| `--spec-capture-aux-layer-ids` | 必须等于 draft config 的 `dflash_config.target_layer_ids`。换 draft config 时最容易漏 |
| `runtime.*` | 加到 training 脚本的 override 里静默无效(§3.8) |

> `MOONCAKE_LOCAL_BUFFER_SIZE`:本分支不会把它强制置 0(§2.5),上机用的 1 GiB 是有效值。
> 若参考 `dsv4-dspark-moe` 分支的文档把它改成 0,在本分支上是**未验证**的改动。

---

## 8. 遗留

按风险排序。

| # | 事项 | 阻塞上线? |
|---|---|---|
| 1 | **§4.3 的 SIGKILL 未闭环** —— 下次复现必须抓 `server-*.log` 尾部和 `dmesg` | 是。根因不明意味着可能在长跑中随机复发 |
| 2 | 5+3 完整长跑未做,capture/训练配比未校正(估算需 4:1,当前 1.67:1) | 是。配比不对会让 24 个训练 rank 长期等数据 |
| 3 | online/offline 数值一致性对拍从未做过 | 是。这是"online 训出来的模型可信"的前提 |
| 4 | 聚合带宽未实测,`mooncake_protocol` 仍是 `tcp` | 否,但可能是长跑的隐性瓶颈 |
| 5 | vocab mapping 路径未走通(需换裁剪版 draft config,两个文件一起改) | 否,取决于是否要用 64000 词表 |
| 6 | `producer_concurrency`/`lease` 未调优(当前 1/4) | 否 |
| 7 | 数据文件名 `qwen3_6_600k_distill_4096.jsonl` 实际只有 42968 条 —— 需确认是否指错文件 | 需确认。若本意是全量 600k,当前跑的数据量差一个量级 |
| 8 | 脚本中 git 凭证为明文 URL | 是(安全)。建议改用 credential helper 或环境变量注入 |

---

## 附:一句话速查

| 症状 | 先看这里 |
|---|---|
| server `Killed` 无 traceback | §3.1 + §4.3;先抓 `dmesg` 和 server 日志尾部 |
| `.cluster_ready` 不生成 | §3.2;看 `ready nodes: N/M` 这行的分子分母 |
| `producer must be a direct single process` | §3.4;`env -u` 清 5 个变量 |
| producer 停在 `drive_producer enter` | §3.5;正常,去起 consumer |
| `master_addr is required when nnodes > 1` | §3.7;YAML 补占位 `master_addr` |
| consumer 一直 `waiting ... buffered=0` | §3.8;去看 producer 在哪一步 |
| 训练"跑通了"但只有几步 | §3.6;样本数 vs quantum |
| 改了参数没生效 | §3.8 的字段归属表 |
