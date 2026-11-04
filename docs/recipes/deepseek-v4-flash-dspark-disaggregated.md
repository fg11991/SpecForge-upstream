# DeepSeek-V4-Flash DSpark disaggregated training

Continues training the released three-stage MoE DSpark drafter from
`deepseek-ai/DeepSeek-V4-Flash-DSpark`. Both
`configs/deepseek-v4-flash-dspark.json` and its compatibility name
`configs/deepseek-v4-flash-dspark-moe.json` select that architecture: block size 5,
three draft stages, target capture layers **40, 41, 42** and feature width **12288**.
Every training recipe sets `model.draft_checkpoint_path` to load released weights.
When using a local release, override both target and draft checkpoint paths.

The external-server examples use a dedicated four-device trainer (EP=1, DP=4)
with CPU optimizer offload, eager attention and the continuation learning rate
`2e-4`. Online consumers currently support data parallelism only: every rank
holds the complete MoE draft, so provision device memory for its weights,
gradients and activations, and host RAM for four copies of the optimizer state.
For eight-way expert sharding on Ascend, use the offline EP=8 recipe.
Provision capture servers separately and replace loopback endpoints with
reachable addresses. The former dense-draft single-node layout and throughput
measurements do not apply to this MoE configuration. These revised online
recipes have not been validated on B200 or MI355X hardware.

For offline Ascend training, use
`examples/configs/offline/colocated/deepseek-v4-flash-dspark-moe-npu.yaml`.
The original path `examples/configs/deepseek-v4-flash-dspark-offline-npu.yaml`
is a compatibility symlink to the same recipe. Prepare features using
`--strategy dspark --draft-model-config configs/deepseek-v4-flash-dspark.json`.
The `-moe.json` spelling is equivalent. Features previously captured from
`[1,11,21,31,41]` must be regenerated into a new directory: they lack layers 40
and 42 and cannot be repaired by slicing their 20480-wide tensors.

The flow is the standard disaggregated setup
(`docs/basic_usage/disaggregated_training.md`); what is DeepSeek-V4-specific:

- **Capture hook**: SGLang `v0.5.18` patched with
  `scripts/apply_sglang_spec_capture_patch.sh --target v0.5.18`, launched
  with `--spec-capture-method dspark`. The generic DFlash capture is not
  equivalent for V4: the inter-layer residual is the widened mHC tensor, so
  capture must use the model's own `set_dspark_layers_to_capture` hook.
- **Chat encoding**: the recipes use `deepseek-v4`, matching the existing
  Ascend continuation recipe and vLLM serving renderer. Use the same template
  for data preparation and training.
- **B200 MoE**: `--moe-runner-backend flashinfer_mxfp4` (the routed experts
  are fp4; the default MoE path cannot run them), with
  `FLASHINFER_USE_CUDA_NORM=1 FLASHINFER_USE_CUDA_QUANT=1` exported to work
  around CuTe-DSL kernel miscompiles on some nvidia-cutlass-dsl pins.

## Data

`python scripts/prepare_data.py --dataset sharegpt` writes
`cache/dataset/sharegpt_train.jsonl`, which the recipe points at.

## Capture servers (separate capture host)

```bash
mooncake_master \
  --enable_http_metadata_server=true \
  --http_metadata_server_host=0.0.0.0 \
  --rpc_port=35551 \
  --http_metadata_server_port=35880 \
  --metrics_port=35903 \
  --default_kv_lease_ttl=5m
```

`--default_kv_lease_ttl=5m` and `MC_TRANSFER_TIMEOUT=300` (on server and
trainer) are required for multi-hundred-MB feature objects; the Kimi K3
runbook explains the failure modes. Then one server per GPU pair (repeat
with `CUDA_VISIBLE_DEVICES=2,3 --port 30001`; for separate hosts replace
`127.0.0.1` with the capture node's routable IP):

```bash
export MOONCAKE_MASTER_SERVER_ADDR=127.0.0.1:35551
export MOONCAKE_METADATA_SERVER=http://127.0.0.1:35880/metadata
export MOONCAKE_LOCAL_HOSTNAME=127.0.0.1
export MOONCAKE_PROTOCOL=tcp
export MC_TRANSFER_TIMEOUT=300
export MOONCAKE_GLOBAL_SEGMENT_SIZE=$((200 << 30))
export MOONCAKE_LOCAL_BUFFER_SIZE=$((1 << 30))
export FLASHINFER_USE_CUDA_NORM=1
export FLASHINFER_USE_CUDA_QUANT=1
CUDA_VISIBLE_DEVICES=0,1 python -m sglang.launch_server \
  --host 0.0.0.0 \
  --port 30000 \
  --model-path deepseek-ai/DeepSeek-V4-Flash-DSpark \
  --trust-remote-code \
  --skip-tokenizer-init \
  --tp-size 2 \
  --mem-fraction-static 0.88 \
  --context-length 8704 \
  --max-running-requests 8 \
  --chunked-prefill-size -1 \
  --max-prefill-tokens 8704 \
  --moe-runner-backend flashinfer_mxfp4 \
  --enable-spec-capture \
  --spec-capture-method dspark \
  --spec-capture-aux-layer-ids 40 41 42
```

## Trainer (four dedicated devices)

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 specforge train \
  -c examples/configs/online/disaggregated/external/deepseek-v4-flash-dspark.yaml
```

Supply `HF_TOKEN` and `WANDB_API_KEY` through the environment, not YAML.

## On AMD MI355X

Use [`deepseek-v4-flash-dspark-amd.yaml`](../../examples/configs/online/disaggregated/external/deepseek-v4-flash-dspark-amd.yaml),
this recipe with the capture-server fields changed for ROCm, inside the
`lmsysorg/sglang:v0.5.18-rocm720-mi35x` container from the
[AMD ROCm tutorial](../sections/basic_usage/AMD/amd_rocm.md). Everything above
applies, with three changes to each capture-server command:

- drop `FLASHINFER_USE_CUDA_NORM=1` and `FLASHINFER_USE_CUDA_QUANT=1`;
- add `export AITER_BF16_FP8_MOE_BOUND=0`, the setting SGLang's own AMD
  DeepSeek-V4 tests use; without it the server fails on the first MoE batch
  under 256 tokens;
- replace `--moe-runner-backend flashinfer_mxfp4` with
  `--attention-backend dsv4 --page-size 256 --swa-full-tokens-ratio 0.15 --disable-radix-cache`.

Set `HIP_VISIBLE_DEVICES` alongside `CUDA_VISIBLE_DEVICES`. Check memory and
checkpoint loading with a short run before a full training job; the old dense
recipe's timing and memory results are not validation of this MoE continuation.

## Fresh attempts

Use a new output/control/consumer-state directory for a fresh attempt and,
whenever a capture server was restarted, use a fresh Mooncake namespace
(restart `mooncake_master`, or
override `deployment.disaggregated.store_id=<unique-attempt-id>`): the
producer dedups against keys already registered in the master, and keys whose
replicas lived in a dead server's segment poison the consumer with
`get_into failed` errors.
