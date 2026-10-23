# SGLang patch inventory and supported version

SpecForge pins `sglang==0.5.18` by default; this fork's Ascend stack still runs
0.5.14, which keeps its own patch and offline backend (below). A separately versioned patch supports
the Kimi K3 SGLang fork at the current validated `kimi-k3` branch tip `9acd9cb`
(and its original `f8493a4` integration point). There are deliberately separate
SGLang integration surfaces.

## Online: external spec-capture server

Online training uses one of these source-specific patches:

| Target | Patch | Capture methods |
|---|---|---|
| SGLang v0.5.18 | [`patches/sglang/v0.5.18/spec-capture.patch`](../../patches/sglang/v0.5.18/spec-capture.patch) | EAGLE3, DFlash, DSpark |
| SGLang v0.5.14 / `inkling-support` (CUDA, ROCm, and Ascend; the fork's Ascend stack) | [`patches/sglang/v0.5.14/spec-capture.patch`](../../patches/sglang/v0.5.14/spec-capture.patch) | EAGLE3, DFlash, DSpark |

`scripts/apply_sglang_spec_capture_patch.sh` picks the directory from the
installed version (`--target` overrides). The v0.5.14 patch already mounts the
Ascend Mooncake segment at `location=cpu`; on v0.5.18 that fix is the separate
[`spec-capture-ascend-mount.patch`](../../patches/sglang/v0.5.18/spec-capture-ascend-mount.patch),
applied on top of the main patch by hand.
| Kimi K3 SGLang `9acd9cb` (`f8493a4` compatible) | [`patches/sglang/kimi-k3-f8493a4/spec-capture.patch`](../../patches/sglang/kimi-k3-f8493a4/spec-capture.patch) | EAGLE3, DFlash, DSpark |

The patch adds `--enable-spec-capture` and a server-side sink that:

1. captures requested auxiliary and final hidden states during prefill;
2. writes tensors into Mooncake using `MooncakeFeatureStore`'s key layout
   from a background writer thread (one `batch_put_from` RPC per scheduler
   batch), off the scheduler's critical path; and
3. returns only key, shape, and dtype metadata in
   `meta_info["spec_capture"]`, and only after every feature object of the
   request has been durably published — a response therefore guarantees the
   refs it names are readable.

Capture transfers overlap the next target prefill instead of blocking it:
the aux/last-hidden D2H rides the overlap scheduler's `copy_to_cpu` copy
stream, per-request tensors stay zero-copy views into the batch-level host
buffer, and the scheduler retains at most
`SGLANG_SPEC_CAPTURE_MAX_PENDING_BATCHES` (default 2) in-flight batches
before it blocks on the oldest — bounding pinned-host memory while keeping
backpressure. The idle loop never enters the sleeper while a transfer is
outstanding, so a lone in-flight response cannot deadlock a waiting
producer. Set `SGLANG_SPEC_CAPTURE_TIMING=1` to log per-stage
materialize/register/put timings and queue-to-stream latency.

The client boundary is
[`adapters/server_capture.py`](adapters/server_capture.py). Algorithm-owned
providers map generic server artifacts (`aux`, `last_hidden`, passthrough
inputs) to training feature names. No trainer or producer process imports
SGLang model-runner internals or loads a target model.

The default patch is dry-run validated against the v0.5.18 tag. Capture requests
carry a unique `extra_key`, so every training sample executes a full prefill even
when radix cache support is present. Managed-local launch preserves the
historical disabled-cache default; hybrid targets that require the unified radix
tree set `model.sglang_disable_radix_cache: false`.

For targets that declare `logits_mup_width_multiplier`, the SGLang model passes
an LM-head-scaled hidden state into the logits processor. The capture patch
restores the pre-head-scale post-norm representation because SpecForge folds
the same multiplier into the frozen target head used during training.

Apply the default patch with `scripts/apply_sglang_spec_capture_patch.sh`, or
the K3 patch with
`scripts/apply_sglang_spec_capture_patch.sh --target kimi-k3-9acd9cb`.
The default patch includes the Ascend Mooncake mount path: when either Ascend
visibility variable is present, the sink calls `store.setup()` with zero
wildcard buffers and explicitly mounts `MOONCAKE_GLOBAL_SEGMENT_SIZE` at
`location="cpu"`.  There is no second Ascend overlay to apply.  This keeps the
configured global segment capacity while avoiding the transfer engine's
unsupported `location:*` registration on Ascend.

When upgrading an already patched installation, reverse the exact patch text
that was originally applied before applying the current patch.  In particular,
the current patch cannot safely be used to reverse a tree carrying the older
`068009f` patch: the asynchronous sink changed substantially.  The deployment
runbook is recorded in
[`my_docs/2026-08-12_0812_upstream_组合风险核实与修复.md`](../../my_docs/2026-08-12_0812_upstream_组合风险核实与修复.md).
On the default patch, `--spec-capture-method dspark` rides the DFlash aux
plumbing (`set_dflash_layers_to_capture`), which stock v0.5.18 models, including
Inkling, implement; DSpark and DFlash capture the same aux/last-hidden artifacts,
so managed-local DSpark launches work unchanged. The K3 patch instead routes
`--spec-capture-method dspark` to the model's dedicated
`set_dspark_layers_to_capture` hook. It also keeps 64K capture correct by using
64-bit Triton pointer arithmetic, scale-stable residual scoring, and a generic
Marlin reduction fallback when the token dimension exceeds CUDA grid.y's
65,535 limit. The server-capture unit and GPU gates must pass before updating
either supported source revision.

## Offline: dedicated local capture

[`../offline_capture`](../offline_capture) is used exclusively by
`scripts/prepare_hidden_states.py`. Its `sglang_backend` owns the local,
version-pinned APIs required for offline EAGLE3 preprocessing:

| Dependency | Upgrade risk |
|---|---|
| `CaptureHiddenMode.FULL` and logits-processor replacement | hidden-state output fields or pruning behavior may change |
| `set_eagle3_layers_to_capture` / `set_dflash_layers_to_capture` / `set_dspark_layers_to_capture` | strategy-specific layer-selection APIs may move |
| `ScheduleBatch`, `ForwardBatch`, and `ModelRunner` construction | constructor and memory-pool setup may change |
| splitting captured states by request input length | token packing conventions may change |
| DP-attention/model-parallel initialization patches | distributed group signatures may change |

This package computes no logits and supports text EAGLE3, DFlash, Domino, and
K3 DSpark state capture needed by the preprocessing script. It does not provide
HF/custom backends, VLM capture, online rollout, or a general target-engine
factory.

For targets that expose only `set_dflash_layers_to_capture`, offline DSpark
capture falls back to that hook.  A target's native
`set_dspark_layers_to_capture` remains the first choice, and the backend still
fails before capture when neither hook is available.

The offline backend has one implementation per SGLang API:
`specforge/offline_capture/sglang_backend/` drives 0.5.18
(`ModelRunner(ps=ParallelState)`, keyword-only `ForwardBatch.init_new`,
`Req.set_extend_range`) and `sglang_backend/v0514/` keeps the 0.5.14 one.  The
installed version picks it; `SPECFORGE_SGLANG_BACKEND=v0514|current` overrides.

DeepSeek-V4 differs between the two.  Stock v0.5.14 wires aux capture into
`deepseek_v2.py` (V2/V3/V32) but not into `deepseek_v4.py`:
`DeepseekV4ForCausalLM` already carries `capture_aux_hidden_states` and already
forwards an aux list, but `DeepseekV4Model` never collects one and no setter is
defined, so offline DSpark preparation fails in `set_capture_layers()` before
the first forward.  The server patches above do not fix this — they touch only
server-side plumbing, and offline preparation does not use them at all.  On
0.5.14 apply
[`patches/sglang/v0.5.14/apply_deepseek_v4_capture.py`](../../patches/sglang/v0.5.14/apply_deepseek_v4_capture.py)
to the installed SGLang tree; it is anchored, idempotent, and reversible, and
its module docstring records the three V4-specific hazards (deferred fused-mHC
`hc_post`, mHC stream folding, and the `hidden_states_before_norm` preference in
`_get_hidden_states_to_store` that would otherwise overwrite the aux
concatenation).  Stock v0.5.18 ships the same capture natively
(`DeepseekV4ForCausalLM.set_dspark_layers_to_capture`: explicit layer ids,
`hc_post` completed under fused mHC, streams folded with `mean(dim=1)`), so it
needs no applier; the fork's MoE drafter passes its own layers (40, 41, 42).
The two paths have not yet been cross-checked on one NPU sample.

`tests/test_runtime/test_sglang_0518_compat.py` guards the patched 0.5.18 API
seams, `tests/test_runtime/test_sglang_0514_compat.py` the 0.5.14 ones,
seams, and
`tests/test_offline_capture/test_sglang_backend.py`
provides the GPU smoke coverage for dense and MoE offline capture.
