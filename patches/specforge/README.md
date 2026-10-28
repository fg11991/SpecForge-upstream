# SpecForge 自身代码的可回退补丁

这里放的是打在**本仓库自己的代码**上的补丁，和 `patches/sglang/` 不同——那边打的是装好的 sglang。

放成补丁而不是直接改源码，是为了让一次上机验证可以随时回到未改动的状态，
比较「改动前 / 改动后」的行为，而不用切分支或 revert 提交。

## 用法

从仓库根目录执行：

```bash
# 应用
git apply patches/specforge/0001-sglang-0.5.18-max-total-tokens-via-constructor.patch

# 回退
git apply -R patches/specforge/0001-sglang-0.5.18-max-total-tokens-via-constructor.patch

# 先检查能不能干净应用（不改文件）
git apply --check patches/specforge/0001-...patch
```

## 0001-sglang-0.5.18-max-total-tokens-via-constructor.patch

**解决的问题。** 在 sglang **0.5.18** 上，对**混合注意力** target（`layer_types`
里既有 `full_attention` 又有 `linear_attention`/滑窗的模型，例如 Qwen3.8-27B、
DeepSeek-V4-Flash）跑 `scripts/prepare_hidden_states.py --target-backend sglang`
时，每个 rank 都会报：

```
File "specforge/offline_capture/sglang_backend/capture.py", line 84,
    in _widen_max_total_tokens_for_hybrid_swa
  server_args.max_total_tokens = needed
File ".../sglang/srt/server_args.py", line 9032, in __setattr__
AttributeError: server_args.max_total_tokens assigned after resolution;
  server_args is read-only -- use get_context().override(source, ...) to change
  resolved config; a value one runner owns travels as a constructor argument.
```

**为什么必然触发。** `prepare_hidden_states.py` 的 `_sglang_kwargs` 无条件把
`max_total_tokens` 设为 `batch_size * max_length`，所以它永远非 0；混合模型上
sglang 会给出 `swa_full_tokens_ratio < 1`（Qwen3.8-27B 实测 0.8）。于是
`needed = ceil((requested + page_size) / ratio)` 恒大于 `requested`，函数末尾的
赋值一定会执行。换 `SPECFORGE_SGLANG_BACKEND=v0514` 也一样——
`v0514/capture.py:82` 是同一行代码。调参绕不过去。

0.5.14 上这个赋值是合法的，所以这个问题只在 0.5.18 上出现。

**改法。** 把「算」和「用」拆开：

- `_widen_max_total_tokens_for_hybrid_swa` → `_needed_max_total_tokens_for_hybrid_swa`，
  **返回**加宽后的值（无需加宽时返回 `None`），不再给 `server_args` 赋值；
- `OfflineSGLangCaptureBackend.build` 里把构造 `ServerArgs` 的那段抽成一个局部
  闭包，先构造一次读出 `swa_full_tokens_ratio` 和 `page_size`，需要加宽时再用
  `max_total_tokens=needed` 重新构造一个。

之所以要构造两次：这两个字段只能从**已解析**的 `ServerArgs` 上读到，而解析后又
不允许再改。两次构造都只做配置解析，不加载权重。

数值行为和改动前完全一致（同一个 `needed` 公式），`v0514` 后端未改动。

**同时更新的测试**（否则会红）：

- `tests/test_offline_capture/test_sglang_capture_hooks.py` 的 `_widen` 辅助方法
  改为读返回值，`None` 时回落到 `server_args.max_total_tokens`，各条断言的语义不变；
- `tests/test_offline_capture/test_sglang_backend_versions.py::test_both_backends_keep_the_fork_capture_fixes`
  的文本断言由 `_widen_max_total_tokens_for_hybrid_swa(server_args)` 放宽为
  `max_total_tokens_for_hybrid_swa(server_args)`，这样两个后端都能匹配——守卫的
  本意（加宽逻辑还在）保留，只是允许 0.5.18 那份用不同的方式应用结果。
