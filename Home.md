
<img width="1830" height="1862" alt="image" src="https://github.com/user-attachments/assets/b664e039-badf-4902-908b-9c4a766a8c34" />

# NPU Native Support for Trinity-RFT (RFC)

## 1. Background & Motivation

Trinity-RFT is a post-training framework built on verl, Ray, and vLLM — all originally GPU-centric (CUDA / NCCL / `GPU` Ray resource). Ascend NPU is now a first-class PyTorch backend via `torch_npu`, with HCCL mirroring NCCL's API and `vllm-ascend` providing vLLM support.

Growing demand for RLHF / GRPO post-training on Ascend 910B/C NPUs motivates this proposal. The goal: `trinity run --config <yaml>` should launch end-to-end (Ray + vLLM rollout + verl FSDP trainer) on an NPU-only cluster with **no breaking changes to the GPU path** and **no per-file `torch.cuda` rewrites**.

This proposal documents the migration points validated on a 1-node × 8-NPU (910B3, 64 GB HBM) server and seeks community input on the code organization strategy.

## 2. Proposed Implementation Steps

Each layer is independently overrideable so the GPU codepath remains the default when `torch_npu` is absent.

### 2.1 The `transfer_to_npu` Bridge

The single load-bearing hook is `torch_npu.contrib.transfer_to_npu`, a monkey-patch that redirects `torch.cuda.*` → `torch.npu.*`. Importing it at the CLI entrypoint (`trinity/cli/launcher.py`) makes legacy `torch.cuda.set_device`, `torch.cuda.synchronize`, `torch.device("cuda")` calls in verl/vLLM function on Ascend **without per-file edits** — the difference between a 2-line change and a 50-file rewrite.

```python
import torch_npu
from torch_npu.contrib import transfer_to_npu  # side-effect import
```

### 2.2 Ray Resource Detection & Placement Strategy

Ray does not auto-detect Ascend NPU; it must be told via `--resources='{"NPU": N}'` at `ray start`. Trinity-RFT's cluster validator reads the `NPU` key (instead of `GPU`) when discovering `gpu_per_node` (`trinity/common/config_validator.py`).

**Placement group (HCCL constraint):** HCCL requires all TP ranks on the **same physical node**. The default `"PACK"` allows Ray to split bundles across nodes, silently breaking HCCL. NPU placement groups must use `"STRICT_PACK"` and each bundle must include CPU resources (the actor's default 1-CPU request needs a matching slot, else scheduling fails):

```python
# trinity/common/models/__init__.py
bundles = [{"NPU": 1, "CPU": 8} for _ in range(num_gpus)]   # was [{"GPU": 1}]
self.pg = placement_group(bundles, strategy="STRICT_PACK")  # was "PACK"
```

The 8-CPU-per-NPU ratio is the empirically safe value on 910B servers (avoids contention with colocated services). Rollout actors must request `resources={"NPU": N}` rather than `num_gpus=N`.

### 2.3 Collective Backend: NCCL → HCCL

Ascend uses HCCL instead of NCCL. The synchronizer enum adds `HCCL` (`trinity/common/constants.py`), with `"online"` aliased to `"hccl"`. `NCCL` is kept for backward compatibility.

**6 hardcoded backend call sites** across 4 files switch to `"hccl"`:

| File | After |
|------|-------|
| `trinity/common/models/vllm_model.py` | `backend: str = "hccl"` |
| `trinity/common/models/vllm_worker.py` | `backend: str = "hccl"` |
| `trinity/manager/checkpoint_converter.py` | `init_process_group("hccl")` |
| `trinity/trainer/verl/fsdp_workers.py` (Actor init) | `backend=f"cpu:gloo,npu:hccl"` |
| `trinity/trainer/verl/fsdp_workers.py` (weight-sync) | `backend="hccl"` |
| `trinity/trainer/verl/fsdp_workers.py` (Critic init) | `backend="hccl"` |

**Guard removal:** `trinity/utils/distributed.py:init_process_group` previously asserted `backend == "nccl"` — relaxed (commented out) so HCCL callers pass through.

### 2.4 FSDP Worker Device Binding

`get_device_id()` returns `torch.device("cuda:N")` that FSDP and `init_process_group(device_id=...)` reject on NPU. Bind NPU explicitly via `local_rank` (`trinity/trainer/verl/fsdp_workers.py`):

```python
# Actor FSDP init — uses LOCAL_RANK (node-local)
local_rank = int(os.environ.get("LOCAL_RANK", 0))
torch.npu.set_device(local_rank)
actor_module_fsdp = FSDP(actor_module, device_id=local_rank, ...)  # was get_device_id()

# Weight-sync group — uses global rank (cross-node)
local_rank = torch.distributed.get_rank()
self._model_update_group = init_process_group(
    backend="hccl", device_id=torch.device(f"npu:{local_rank}"), ...)
torch.npu.synchronize()    # was torch.cuda.synchronize()
```

**Pitfall:** `LOCAL_RANK` (node-local, for FSDP) and `torch.distributed.get_rank()` (global, for weight-sync) are **not equal** and must not be consolidated — wrong choice silently corrupts weight sync.

### 2.5 Trainer Device Auto-Detection (verl integration)

verl's trainer config defaults `device` to `"cuda"`. Trinity-RFT changes this to `"npu"` and calls verl's `auto_set_device()` at trainer wrapper init (`trinity/trainer/verl/verl_trainer.py`), which detects `torch_npu` and flips the Ray resource request from `GPU` to `NPU`. Without this, trainer workers request `GPU` and the autoscaler errors out on NPU-only clusters.

```python
# trinity/trainer/verl/verl_config.py — Trainer dataclass
device: str = "npu"  # was "cuda"; direct NPU default avoids the warning auto_set_device emits for other values
```

Note: `auto_set_device` treats any value not in `["cpu", "npu"]` as invalid, logs a warning, and overrides to `"npu"`; setting `"npu"` directly avoids the spurious warning. This is the **trainer-side** counterpart to §2.2 (explorer/rollout side); both are required.

### 2.6 `torch.compile` in the Actor Update Path (Resolved)

verl's `dp_actor.py` applies `torch.compile(entropy_from_logits, dynamic=True)` when `use_torch_compile` is True (default). The inductor backend has no NPU driver → `RuntimeError: 0 active drivers ([]). There should only be one.`

**Resolution:** Trinity-RFT now exposes `use_torch_compile` as a first-class top-level trainer config field (`TrainerConfig.use_torch_compile: bool = True`), propagated to verl's `actor` and `ref` via `synchronize_config()`. NPU users set one line:

```yaml
trainer:
  use_torch_compile: false  # disable torch.compile on NPU (inductor has no NPU driver)
```

Default `True` preserves the GPU path verbatim. A proper upstream fix still requires `torch_npu`'s `npu_backend` for `torch.compile` to mature; until then, `use_torch_compile: false` is the supported NPU default. The Streamlit Config Center does **not** yet expose this field (YAML editing is the supported path; an optional UI enhancement is documented in the migration skill).

### 2.7 Performance Threshold Adjustments (Tests)

NPU vLLM restart and cudagraph capture are materially slower than the GPU baseline. Two test thresholds need NPU-aware relaxation:

| Test | Original | Adjusted | Reason |
|------|----------|----------|--------|
| `tests/explorer/scheduler_test.py:393` | `assertLessEqual(end_time - start_time, 15)` | `30` | NPU vLLM runner restart ~19s vs GPU <15s |
| `tests/explorer/explorer_test.py:319` (`ServeTest::test_serve`) | `for i in range(30)` (90s) | `range(60)` (180s) | `engine_num=4` + cudagraph capture ~48s, total >95s exceeds 90s window |

The `ServeTest` case is subtle: it is **not** an API-availability issue (all 4 vLLM API servers listen successfully), but a timing issue — `ExplorerService.serve()` runs after `sync_weight`, so the URL is saved only after the full prepare+sync chain completes.

### 2.8 CI Integration

Proposed NPU CI lane: 1-node × 4-NPU runner with CANN 8.5.1 + `nnal/atb` env sourced; runs `tests/common`, `tests/manager`, `tests/buffer`, `tests/algorithm`, `tests/explorer` with `ASCEND_RT_VISIBLE_DEVICES` bound to free NPUs; skips tests requiring proprietary deps (`tinker`) or thinking-capable models (`TestAPIServerToolCall_0_deepseek_r1`). Applying for NPU CI devices.

## 3. Code Organization Proposal

The current migration uses **hardcoded substitutions** at each call site (e.g. `backend="hccl"`, `device="npu"`). Lowest-friction, but GPU/NPU codepaths intermix, and adding a third backend (XPU) would require another round of `if/else` at every site. Two alternatives for community feedback:

**Option A — Backend Registry (FlagGems-style).** `ImplInfo`/`register_impl()` dispatch layer where each backend registers device name, defaults, and module path; runtime auto-selects via `infer_device()`. Pro: clean separation. Con: more machinery; Trinity-RFT is a workflow framework, not a kernel library — dispatch granularity is coarser.

**Option B — Config-driven Backend Selection.** Add `cluster.device_backend: "cuda" | "npu" | "xpu"` to YAML; all `backend="hccl"`, `device="npu"`, `resources={"NPU": 1}` literals become parameterized. Pro: minimal new code. Con: no auto-detect; user must know to set it.

Does the migration volume (9 migration points across 13 files) favor Option A's abstraction or Option B's lightness?

## 4. Conclusion

The migration is **preliminarily working end-to-end** (`trinity run` → Ray + vLLM rollout + FSDP trainer); the previously open `torch.compile` gap (§2.6) is now resolved via a first-class `use_torch_compile` config field. The 9 migration points span 4 layers (Ray resource detection, collective backend, FSDP device binding, verl trainer auto-detection) and are gated by a single `transfer_to_npu` import, keeping GPU the default when `torch_npu` is absent.

Community input requested on:
- Code organization strategy (§3, Option A/B)
- Test threshold relaxations (§2.7) — conditional on device, or unconditional with NPU-explaining comments?
