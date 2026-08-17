# DSpark online 训练:稳定性与启动耗时治理

面向:要在 tige 上跑 SpecForge online(disaggregated)训练的人
时间:2026-08-15 ~ 08-17
分支:`feat/dspark-vocab-mapping`
规模:capture 5 节点(10 个 TP=4 的 Qwen3.6-27B server)+ 训练 3 节点(24 rank)

前置文档:
- [`2026-08-11_DSpark_Online训练_单机打通与tige上机方案.md`](2026-08-11_DSpark_Online训练_单机打通与tige上机方案.md) —— 架构与两 job 方案
- [`2026-08-13_DSpark_Online训练_tige多节点上机实录.md`](2026-08-13_DSpark_Online训练_tige多节点上机实录.md) —— 上机踩坑过程(那份记录过程,本文记录治理结论)

---

## 一句话

online 链路本身是通的,但 producer 有两个 bug 让它"启动极慢 + 跑不满一小时必崩";
修掉之后启动从 80 分钟静默降到秒级,capture 吞吐从 1.94 提到 9.67 样本/秒,
训练侧单卡效率达到 offline 的 96%(每卡每样本 2.7s vs 2.6s)。

---

## 治理前的三个症状

| 症状 | 表现 |
|---|---|
| 启动极慢 | `filter` 进度条 100% 之后**静默 80 分钟**才进入握手,没有任何日志或进度条 |
| worker 静默死亡 | 10 个 capture worker 陆续消失,没有任何错误日志,最后只剩 1 个在干活,吞吐掉到 1/5 |
| 随机崩溃 | 跑十几分钟到几小时后 `RuntimeError: producer byte accounting does not match the channel: consumed advanced by -599` |

三者其实是**两个根因**:第一个独立,后两个是同一个 bug 的不同阶段表现。

---

## 根因一:启动期把整个数据集物化成 Python 对象

### 机制

`_prepare_raw_prompts` 在 tokenize 完成后立刻调 `_materialize_prompt_tasks`,
用**单线程 Python 循环**把每条 arrow 行转成 Python int list 并全部驻留;
`launch.py` 还会在 `prompt_epochs > 1` 时再 `list(prompts)` 一次。

这段代码在 `build_disagg_online_producer` 的第一条日志**之前**执行,
没有进度条、没有日志 —— 所以表现为"filter 跑完就没动静了"。

### 实测

96 万条样本、`max_length=4096`:

- producer 进程 RSS **73.3 GB**(`ps -eo pid,rss` 实测)
- filter 结束后静默约 **80 分钟**
- 数据量再涨会直接撞内存墙

小数据集(4 万条)只需 ~7.7 GB、几十秒,所以早期冒烟完全没暴露这个问题。

### 修复

cherry-pick 上游 `3e27ad2 fix(runtime): stream large online prompt datasets`:

- `prompt_builder.py` 返回 `_ProcessedPromptSequence`(lazy 随机访问),
  `__len__` 仍是 O(1),取到哪条才转哪条
- `launch.py` 删掉 `prompt_epochs > 1` 时的 `list(prompts)`,
  改为按 `prompt_ingest_batch_size=4096` 分块 ingest

**任何数据量、任何 epoch 数都不再全量物化。**

### 怎么确认生效

producer 日志里 `pending=` 稳定在 4096 以内波动(而不是等于数据集总条数),
就说明分块 ingest 在工作。

---

## 根因二:跨节点读计数文件的瞬时失败被当成致命错误

### 数据流

producer 和 consumer 是两个节点上的独立进程,靠共享盘上一个文件通信:

```
producer(capture node0,单进程)
   │ 写 refs.jsonl
   ▼
consumer dp_rank0 的 RefDistributor      ← 唯一写者
   │ 分发到 inbox-rank0..N.jsonl → 各 rank 训练 → ack → 汇总
   │ 写 refs.jsonl.consumed_count(写 tmp + os.replace,原子)
   ▼
producer 每 0.2s 读一次                   ← 唯一读者
```

### 机制

写入端是正确的(单写者 + 原子发布)。问题在读取端:

```python
def consumed_remote(self) -> int:
    try:
        with open(self.path + _CONSUMED_SUFFIX) as f:
            return int(f.read() or "0")
    except (FileNotFoundError, ValueError):
        return 0            # ← 读失败静默返回 0
```

`os.replace` 的原子性是单文件系统内的保证。读写跨节点经共享挂载时,
读者可能瞬时看到文件缺失(目录项缓存未刷新)或读到 0 字节(属性/数据缓存不同步),
两种都落进那个 `except`,**返回 0**。于是:

```python
delta = consumed - accounted_consumed = 0 - 599 = -599
if delta < 0: raise RuntimeError(...)      # 零容忍
```

报错里那个 `-599` 其实就是 `accounted_consumed` 取负,**不是真的倒退了 599 条**。

### 为什么必然发生

每个 rollout worker 的主循环每轮都调一次 `resident_bytes()` → 读一次该文件:

```
10 worker × 5 次/秒 ≈ 50 次读/秒
```

单次命中窗口的概率极低,但基数足够大就是必然。**实测约每 100 步撞一次。**

### 为什么表现成"静默死亡"

异常逃出 `run_worker` 后被这个 guard 接住:

```python
def run_worker_guarded(w):
    try:
        run_worker(w)
    except BaseException as exc:
        fatal.append((w.worker_id, exc))    # 只塞进 list,一行日志都不打
...
for t in threads: t.join()                  # 等所有线程结束
if fatal: raise fatal[0][1]                 # 全结束了才抛第一个
```

所以中招的 worker 悄无声息退出,主线程一直卡在 `join` 上等最后一个幸存者。
**"worker 静默死亡"和"最终崩溃"是同一个 bug 的前后两幕。**

### 修复

负 delta 从致命降级为跳过本次对账 + 告警,`accounted_consumed` 保持不变,
下次成功读取一次性结清积压:

```python
if delta < 0:
    state["negative_delta_streak"] += 1
    logger.warning("consumed counter went backwards (delta=%d, streak=%d); ...")
    if state["negative_delta_streak"] > _NEGATIVE_DELTA_STREAK_LIMIT:   # 100
        raise RuntimeError("consumed counter persistently inconsistent: ...")
    return state["resident_bytes"]
state["negative_delta_streak"] = 0
```

保留两道防线:
- `delta > len(published_sizes)`(消费数超过发布数)仍然抛 —— 那才是真正不可能的状态
- 连续 100 次为负(约 20 秒不间断失败)仍然抛 —— 那不是抖动是真坏了

**这个修复的安全性依赖"单写者"这个事实**:写入端是 `dp_rank == 0` 独占 + `os.replace`,
文件里任何时刻都是一个合法的单调递增值。所以读到负 delta 唯一的可能就是本次读失败,
跳过它绝不会漏账。如果是多写者互相覆盖,这个修复就是危险的。

### 上机验证

跑到 300+ 步时:

```
$ grep -c "went backwards" /tmp/job.log
3
$ grep -oE "streak=[0-9]+" /tmp/job.log | cut -d= -f2 | sort -n | uniq -c
      3 1
$ grep -cE "capture call failed|dropping rollout worker" /tmp/job.log
0
```

**3 次告警,streak 全部为 1**(下一轮 0.2s 后立刻自愈),worker 零死亡。
修复前这 3 次就是 3 个 worker 的死刑。

---

## 效果

| 指标 | 治理前 | 治理后 |
|---|---|---|
| 启动(96 万条,缓存未命中) | filter 后静默 ~80 分钟 | 消失 |
| producer RSS | 73.3 GB | 不再全量物化 |
| 吞吐 | 1.94 样本/s(9 个 worker 已死) | **9.67 样本/s** |
| `leased`(在租 prompt 数) | 8(单 worker) | **152**(≈ 上限 160) |
| 每步耗时(24 卡训练) | 14.31s | **2.7s** |
| 稳定性 | 十几分钟到几小时必崩 | 300+ 步无异常 |

### 与 offline 的对比:必须按单卡算

`batch_size=1`,每个 rank 每步处理 1 个样本,所以两边规模不同时不能直接比每步秒数:

| | 训练卡数 | 每步样本 | 每步耗时 | **每卡每样本** | 总吞吐 |
|---|---|---|---|---|---|
| offline | 64(8 节点) | 64 | 2.6s | **2.6s** | 24.6 样本/s |
| online | 24(3 节点) | 24 | 2.7s | **2.7s** | 8.9 样本/s |

- **单卡效率几乎相同(2.6 → 2.7,慢 3.8%)** —— 这 3.8% 就是 Mooncake 跨机拉
  feature 相对本地读 `.ckpt` 的全部额外开销。online 没有引入额外的计算成本。
- **总吞吐差 2.77 倍,纯粹是卡数差(64/24 = 2.67)**。不要误读成"3 节点达到了
  8 节点的效果" —— 跑完同样的数据,这套配置要花 2.77 倍的时间。

之前的 14.31s/步 不是 online 架构的代价,是 capture 断供后 consumer 在干等。

### 更准确的说法:等效 batch size 从 64 降到 24

规模差异的本质不是"每步慢了",而是**等效 batch size 变小**。代码里这个量有个
显式名字 —— optimizer-step quantum(`launch.py:1641`):

```python
channel.publish_consumer_quantum(
    dp_size * batch_size * accumulation_steps,
    allow_existing=resume_from is not None,
)
```

三个因子的含义:

| 因子 | 出处 | 含义 |
|---|---|---|
| `dp_size` | `launch.py:208` `dist.get_world_size(group)` | 数据并行组大小,`tp_size=1` 时就是训练卡数 |
| `batch_size` | 配置 | 每个 rank 每个 micro-step 的样本数 |
| `accumulation_steps` | 配置 | 多少个 micro-step 合成一次 optimizer step |

`accumulation_steps` 的语义在 `controller.py:324-331`:

```python
loss = out.loss / self.accumulation_steps          # 梯度按累积步数平均
self._micro += 1
stepped = self._micro % self.accumulation_steps == 0
self.backend.backward(loss, is_boundary=stepped)   # 非边界步 no_sync,不做梯度归约
grad_norm = self.backend.step() if stepped else None   # 只在边界执行 optimizer.step()
```

所以 `dp_size × batch_size × accumulation_steps` 就是**一次参数更新所平均的样本数**,
即等效 batch size。两边的数值:

| | dp_size | batch_size | accumulation_steps | 等效 batch |
|---|---|---|---|---|
| offline(8 节点) | 64 | 1 | 1 | **64** |
| online(3 节点) | 24 | 1 | 1 | **24** |

**这不只是吞吐问题,它改变了优化过程本身**:

- 梯度噪声变大(每次更新平均的样本少了 2.67 倍)
- `learning_rate: 6.0e-4` 是在等效 batch 64 下调出来的;按 linear scaling rule
  大致对应 `2.25e-4`
- `grad_spike_ratio: 10.0` 这类基于梯度范数统计的阈值,判据也会跟着变

如果目标是**出模型**(而非仅验证链路),超参需要按新的等效 batch 重新考虑,
否则 loss 曲线与 offline 那版对不上时,分不清是 online 链路的问题还是超参没跟着调。

想保持等效 batch 不变有两条路:

| 做法 | 代价 |
|---|---|
| 训练扩到 8 节点 64 卡 | 需要约 13 个 capture 节点才喂得饱(见下一节) |
| `accumulation_steps: 3`,24 卡拉回等效 batch 72 | 不需额外资源,但 `quantum` 变成 72,`in_flight` 水位必须跟着提 |

第二条要注意 `launch.py:1027` / `:1035` 的硬校验 —— `hwm` 和 `lwm` **都必须 ≥ quantum**,
否则握手后立刻报错:

```
producer in-flight high watermark 64 is smaller than the consumer's
global optimizer-step quantum 72
```

### 配比

```
capture 供给 9.67 样本/s
consumer 需求 24 ÷ 2.7 = 8.9 样本/s      ← 余量仅 8%
```

5 capture : 3 train ≈ **1.67 : 1**,比 08-11 文档估算的 4:1 宽松得多,但余量偏薄,
capture 侧抖动会让 consumer 等。

**扩容时按训练卡数线性缩放**:训练扩到 8 节点 64 卡,需求变成 24.6 样本/s,
需要约 `5 × 24.6/9.67 ≈ 13` 个 capture 节点 —— `13 : 8 ≈ 1.6 : 1`,与实测比例吻合。
用当前的 5 个 capture 节点去喂 64 卡训练,consumer 会立刻退化成等数据。

---

## 顺带治理的脚本层问题

这些不是代码 bug,是多节点脚本的工程缺陷,同样会让人损失几小时:

| 问题 | 表现 | 处置 |
|---|---|---|
| 共享盘残留文件 | 新 job 读到上一轮的 `mooncake.env` / `*.url` / `.cluster_ready`,连到已释放的机器 | 从 hostname 提取 `JOB_ID` 写进 `mooncake.env`,两边校验一致才放行 |
| mooncake 起不来但不拦 | `mooncake_master` 秒退,脚本照样 `touch .mooncake_ready`,全体带着死地址往下跑 | 起完检查进程存活 + 35551/35880 双端口监听,不通就 FATAL |
| 探活只测了一半 | 只 curl 35880(metadata),而客户端真正要连的是 35551(RPC) | 两个端口都探 |
| `NODE_RANK` 缺失静默跳过 | node0 分支整个被跳过,不清理也不起 mooncake,却没有任何报错 | `: "${NODE_RANK:?FATAL}"` + 开头打印全部关键变量 |
| 日志被重定向吞掉 | server 输出进文件、`mooncake_master` 刷屏,控制台什么都看不到 | server 用 `tee` 同时进文件和控制台并加前缀;mooncake 反过来赶进文件 |
| `CAPTURE_NNODES` 与实际节点数不符 | 端点全就绪但 `.cluster_ready` 永不出现,training job 无限等 | 循环里打印 `ready nodes: N/M` |
| 残留进程占资源 | 上一轮的 sglang 占着 NPU 显存,新 server 起不来 | 启动前 `pkill -f sglang.launch_server` 等 |

---

## 运维要点

**跑之前**
- `data.cache_dir` 必须在 `$RUN_ROOT` 之外(脚本会 `rm -rf "$RUN_ROOT"`),
  tokenize 缓存跨 attempt 复用,能省掉整个数据准备阶段
- 设 `data.cache_key` 可跳过每次启动对整个 jsonl 做 sha256;
  代价是换数据集必须手动改这个字符串
- `data.build_dataset_num_proc` 默认才 8,按节点核数调大(只影响 tokenize/filter)

**跑起来之后定期看**
```bash
grep -oE "streak=[0-9]+" /tmp/job.log | cut -d= -f2 | sort -n | uniq -c
grep -cE "capture call failed|dropping rollout worker" /tmp/job.log
grep "published refs" /tmp/job.log | tail -3
```

- streak 一直是 1 → 一切正常;开始出现 10+ → 共享盘压力上来了,值得注意
- worker 死亡计数应恒为 0
- `produced` 差值 ÷ `elapsed` 差值 = 实时吞吐,对照 `quantum ÷ 每步秒数` 判断
  瓶颈在 capture 还是训练

**还没做的**
- online / offline 数值一致性对拍(同一 prompt 两条路各采一次,bf16 容差 2e-2)
- `mooncake_protocol` 仍是 `tcp`,未试 `rdma`
- `num_epochs=6` 在 online 下意味着把 27B 的 prefill 做 6 遍;
  若目标是"固定数据训 6 轮",offline 在算力上明显更划算
- **超参未按新的等效 batch(24,offline 是 64)重新标定** —— 若要与 offline
  那版模型对比效果,这是必须先解决的变量

---

## 附:本文引用的代码位置

行号取自 `feat/dspark-vocab-mapping` @ `4a4417f`。文件在分支间内容可能不同,
按符号名 grep 更可靠。

| 位置 | 内容 |
|---|---|
| `launch.py:1641` | `publish_consumer_quantum(dp_size * batch_size * accumulation_steps)` —— 等效 batch 的定义 |
| `launch.py:208` | `dp_rank, dp_size = dist.get_rank(group), dist.get_world_size(group)` |
| `launch.py:1027` / `:1035` | `hwm` / `lwm` 必须 ≥ quantum 的硬校验 |
| `launch.py:1076` | `reconcile_consumed_locked()` —— 负 delta 的处理(本次修复点) |
| `launch.py:1348` | `run_worker_guarded` —— 把 worker 异常收进 `fatal` 且不打日志 |
| `controller.py:324-331` | `accumulation_steps` 的梯度累积语义 |
| `streaming_ref_channel.py:298` | `consumed_remote()` —— 读失败静默返回 0(根因) |
| `streaming_ref_channel.py:343` | `mark_consumed()` —— 写 tmp + `os.replace` 原子发布 |
| `launch.py:1629` | `RefDistributor` 构造,被 `if dp_rank == 0` 守卫(单写者的依据) |
| `prompt_builder.py` | `_ProcessedPromptSequence` —— lazy 序列(streaming fix) |
| `ref_distributor.py:25` | 不足一个 window 的尾部按 drop_last 丢弃 |
