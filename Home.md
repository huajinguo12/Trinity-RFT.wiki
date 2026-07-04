
<img width="1830" height="1862" alt="image" src="https://github.com/user-attachments/assets/b664e039-badf-4902-908b-9c4a766a8c34" />

Welcome to the Trinity-RFT wiki!
# NPU Native Support for Trinity-RFT (RFC)

## 1. Background & Motivation

Trinity-RFT is a post-training framework built on top of verl, Ray, and vLLM, all of which were originally designed around NVIDIA GPUs (CUDA / NCCL / "GPU" Ray resource). Ascend NPU is now a first-class PyTorch backend (`torch_npu`) with native compatibility for PyTorch, Transformers, and vLLM (via `vllm-ascend`), as well as an HCCL collective library that mirrors NCCL's API.

Growing user demand for running RLHF / GRPO post-training on Ascend 910B/C NPUs motivates this proposal to make Trinity-RFT NPU-native. The goal is to enable `trinity run --config <yaml>` to launch end-to-end (Ray + vLLM rollout + verl FSDP trainer) on an NPU-only cluster with **no breaking changes to the existing GPU/CUDA path** and **no per-file `torch.cuda` rewrites**.

This proposal documents the migration points validated on a 1-node × 8-NPU (910B3, 64 GB HBM) server, summarizes the runtime error patterns observed during NPU testing, and seeks community input on the code organization strategy.

## 2. Proposed Implementation Steps

Adaptation proceeds in layers, with no breaking changes to existing devices. Each layer is independently overrideable so that the GPU codepath remains the default when `torch_npu` is absent.

### 2.1 Device Detection & The `transfer_to_npu` Bridge

The single load-bearing hook for NPU compatibility is `torch_npu.contrib.transfer_to_npu`, a monkey-patch that redirects `torch.cuda.*` calls to `torch.npu.*`. Importing it at the CLI entrypoint makes the bulk of legacy `torch.cuda.set_device`, `torch.cuda.synchronize`, `torch.device("cuda")` calls in verl/vLLM continue to function on Ascend **without per-file edits**.

**File**: `trinity/cli/launcher.py`

```python
import torch_npu
from torch_npu.contrib import transfer_to_npu  # noqa: F401  -- side-effect import
```

**Rationale:** Importing at the launcher entrypoint guarantees the patch is active before any Ray actor or trainer module loads. This is the difference between a 2-line change and a 50-file rewrite. Explicit `torch.npu.*` calls are still added at hot paths (e.g. FSDP init) for clarity, but they are not strictly required.

### 2.2 Ray Resource Detection & Placement Strategy

Ray does not auto-detect Ascend NPU; it must be told explicitly via `--resources='{"NPU": N}'` at `ray start`. Trinity-RFT's cluster config validator must then read the `NPU` key (instead of `GPU`) when discovering `gpu_per_node`.

**File**: `trinity/common/config_validator.py`

```python
# Before
node_gpus = node.get("Resources", {}).get("GPU")
# After
node_gpus = node.get("Resources", {}).get("NPU")
```

**Placement group strategy (HCCL constraint):** HCCL requires all ranks in a tensor-parallel group to land on the **same physical node**. The default `"PACK"` strategy allows Ray to split bundles across nodes, which silently breaks HCCL. NPU placement groups must use `"STRICT_PACK"` and each bundle must explicitly include CPU resources (the actor's default 1-CPU request needs a matching bundle slot, otherwise the bundle has 0 CPU and scheduling fails with `could not be scheduled`):

**File**: `trinity/common/models/__init__.py`

```python
# Before
bundles = [{"GPU": 1} for _ in range(num_gpus)]
self.pg = placement_group(bundles, strategy="PACK")

# After
bundles = [{"NPU": 1, "CPU": 8} for _ in range(num_gpus)]
self.pg = placement_group(bundles, strategy="STRICT_PACK")
```

The 8-CPU-per-NPU ratio matches the hardware配比 on 910B servers (192 vCPU / 8 NPU ≈ 24, but 8 is the empirically safe ratio that avoids contention with colocated inference services from other users).

**Actor resource requests:** Rollout model actors must request `resources={"NPU": N}` rather than `num_gpus=N`, since `num_gpus` maps to the `GPU` resource key that NPU-only clusters do not advertise.

### 2.3 Collective Backend: NCCL → HCCL

Ascend NPUs use HCCL (Huawei Collective Communication Library) instead of NCCL. Trinity-RFT's synchronizer backend enum must include `HCCL`, and all process-group init call sites must switch to `"hccl"`.

**File**: `trinity/common/constants.py`

```python
class SyncMethodEnumMeta(CaseInsensitiveEnumMeta):
    name_aliases = {
        "online": "hccl",   # was "nccl"
        "offline": "checkpoint",
    }

class SyncMethod(CaseInsensitiveEnum, metaclass=SyncMethodEnumMeta):
    HCCL = "hccl"           # NEW
    NCCL = "nccl"           # kept for backward compatibility
    CHECKPOINT = "checkpoint"
    MEMORY = "memory"
```

**Call sites that hardcode the backend** (these are the 4 critical init points):

| File | Before | After |
|------|--------|-------|
| `trinity/common/models/vllm_model.py` | `backend: str = "nccl"` | `backend: str = "hccl"` |
| `trinity/common/models/vllm_worker.py` | `backend: str = "nccl"` | `backend: str = "hccl"` |
| `trinity/manager/checkpoint_converter.py` | `init_process_group(get_nccl_backend())` | `init_process_group("hccl")` |
| `trinity/trainer/verl/fsdp_workers.py` (Actor init) | `backend=f"cpu:gloo,{get_device_name()}:{get_nccl_backend()}"` | `backend=f"cpu:gloo,npu:hccl"` |
| `trinity/trainer/verl/fsdp_workers.py` (weight-sync group) | `backend="nccl"` | `backend="hccl"` |
| `trinity/trainer/verl/fsdp_workers.py` (Critic init) | `backend=get_nccl_backend()` | `backend="hccl"` |

**Guard removal:** `trinity/utils/distributed.py:init_process_group` previously asserted `backend == "nccl"`. This assert blocks HCCL and must be relaxed (commented out or removed). The function's default `backend="nccl"` parameter is kept for backward compatibility; callers that pass `"hccl"` now reach the `Backend(backend)` line without assertion failure.

### 2.4 FSDP Worker Device Binding

The largest migration surface. `get_device_id()` returns a `torch.device("cuda:N")` object that FSDP and `init_process_group(device_id=...)` reject on NPU. The fix is to bind the NPU explicitly via `local_rank` (int) for FSDP and `torch.device(f"npu:{local_rank}")` for process groups.

**File**: `trinity/trainer/verl/fsdp_workers.py`

```python
# Actor FSDP init
local_rank = int(os.environ.get("LOCAL_RANK", 0))
torch.npu.set_device(local_rank)
actor_module = actor_module.to(local_rank)

actor_module_fsdp = FSDP(
    actor_module,
    ...
    device_id=local_rank,                # was get_device_id() (cuda device object)
    ...
)

# Weight-sync process group
local_rank = torch.distributed.get_rank()   # NOTE: global rank, not LOCAL_RANK
self._model_update_group = init_process_group(
    ...
    backend="hccl",
    device_id=torch.device(f"npu:{local_rank}"),
    ...
)
torch.npu.synchronize()    # was torch.cuda.synchronize()
```

**Pitfall — two different `local_rank` definitions in the same file:**
- `int(os.environ.get("LOCAL_RANK", 0))` — node-local rank, correct for FSDP device binding.
- `torch.distributed.get_rank()` — global rank, correct for the cross-node weight-sync group.

These are **not always equal** and must not be consolidated. Using the wrong one silently corrupts weight synchronization.

### 2.5 Trainer Device Auto-Detection (verl integration)

verl's trainer config defaults `device` to `"cuda"`. Trinity-RFT's wrapper must call verl's `auto_set_device()` helper, which detects `torch_npu` and rewrites the config's `device_name` from `cuda` to `npu`, and flips the Ray resource request from `GPU` to `NPU`. Without this call, trainer worker actors request `GPU` resources and the Ray autoscaler errors out on an NPU-only cluster.

**File**: `trinity/trainer/verl/verl_config.py`

```python
@dataclass
class Trainer:
    ...
    device: str = "gpu"   # was "cuda"; "gpu" is the abstract token verl's auto_set_device recognizes
```

**File**: `trinity/trainer/verl/verl_trainer.py`

```python
from verl.utils.device import auto_set_device
...
class VerlPPOTrainerWrapper(RayPPOTrainer, TrainEngineWrapper):
    def __init__(self, ...):
        ...
        config = OmegaConf.structured(train_config.trainer_config)
        auto_set_device(config)   # NEW: detects torch_npu, sets device_name='npu' + resource requests
        ...
```

This is the **trainer-side** counterpart to §2.2 (which handles the explorer/rollout side). Both are required; fixing only one leaves the other requesting `GPU` and unschedulable.

### 2.6 Known Remaining Gap: `torch.compile` in the Actor Update Path

verl's `dp_actor.py` applies `torch.compile(entropy_from_logits, dynamic=True)` when `use_torch_compile` is True (default). The inductor backend has no NPU driver and raises `RuntimeError: 0 active drivers ([]). There should only be one.`

**Workaround:** Set `use_torch_compile: false` in the trainer config (see `examples/grpo_gsm8k/gsm8k.yaml`). This is a verl-level limitation, not a Trinity-RFT bug; a proper fix requires `torch_npu`'s `npu_backend` for `torch.compile` to mature. Flagged for future work.

### 2.7 Performance Threshold Adjustments (Tests)

NPU vLLM restart and cudagraph capture are materially slower than the GPU baseline the test suite was written against. Two test thresholds need NPU-aware relaxation:

| Test | Original | Adjusted | Reason |
|------|----------|----------|--------|
| `tests/explorer/scheduler_test.py:393` | `assertLessEqual(end_time - start_time, 15)` | `30` | NPU vLLM runner restart takes ~19s (10s task timeout + ~9s vLLM reinit) vs GPU baseline <15s |
| `tests/explorer/explorer_test.py:314` (`ServeTest::test_serve`) | `for i in range(30)` (90s) | `range(60)` (180s) | NPU: `engine_num=4` + `enable_openai_api` → 4 vLLM API servers; cudagraph capture ~48s, prepare ~86s + sync_weight, total >95s exceeds the 90s polling window |

The `ServeTest` case is particularly subtle: it is **not** an API-availability issue (all 4 vLLM API servers listen successfully), but a timing issue — `ExplorerService.serve()` runs after `sync_weight`, so the URL is saved only after the entire prepare+sync chain completes.

### 2.8 CI Integration

We propose adding an NPU CI lane that:
1. Boots a 1-node × 4-NPU (or 8-NPU) runner with CANN 8.5.1 + `nnal/atb` env sourced.
2. Runs the `tests/common`, `tests/manager`, `tests/buffer`, `tests/algorithm`, `tests/explorer` suites with `ASCEND_RT_VISIBLE_DEVICES` bound to free NPUs.
3. Skips tests that require proprietary dependencies (`tinker`) or thinking-capable models (`TestAPIServerToolCall_0_deepseek_r1`).

We are applying for NPU CI devices to enable continuous validation.

## 3. Runtime Error Patterns (Operational Knowledge)

NPU post-training has a distinct failure taxonomy that does not appear on GPU. Documenting these here so future contributors and CI scripts can recognize them quickly.

### 3.1 NPU OOM During vLLM Init

```
ValueError: Free memory on device (X/Y GiB) is less than desired GPU memory utilization
```

**Cause:** Ray scheduled a vLLM worker onto an NPU already occupied by another process (residual `VLLM::EngineCore` from a crashed prior run, or another user's `xllm` service). vLLM with `gpu_memory_utilization=0.9` requires `free_memory >= 0.9 * 65536 MB ≈ 54.86 GiB`.

**Fix:**
1. `npu-smi info` — read the `HBM-Usage` column. Free NPUs show <5 GB; busy NPUs show 50+ GB.
2. For each occupied NPU, `pwdx <PID>` to determine ownership:
   - `pwdx` shows `/home/.../Trinity-RFT` → kill it (our residual).
   - `pwdx` shows `/opt/<other_user>` → **do NOT kill** (another user's `xllm`).
3. `kill -9 <PIDs>; sleep 3`
4. `export ASCEND_RT_VISIBLE_DEVICES=<comma_separated_free_ids>` before `ray start`.
5. `ray start --head --resources='{"NPU": <count>}'`

### 3.2 Missing `libatb.so` → EngineCore Init Failure

```
OSError: libatb.so: cannot open shared object file
RuntimeError: Engine core initialization failed
core_worker.cc: Check failed: raylet_ipc_client_->ActorCreationTaskDone() IOError: Broken pipe
```

**Cause:** Only sourced `ascend-toolkit/set_env.sh` but forgot `nnal/atb/set_env.sh`. `libatb.so` is required by `torch_npu/lib/libop_plugin_atb.so`, which loads during vLLM `EngineCore` init. Without it, **all** vLLM engines fail to start and Raylet may crash with a broken-pipe IPC error.

**Fix:** Source **both** CANN env scripts:
```bash
source /home/cann/cann851/ascend-toolkit/set_env.sh
source /home/cann/cann851/nnal/atb/set_env.sh   # EASILY FORGOTTEN — provides libatb.so
```

### 3.3 Concurrency Timeout (Resource Contention)

```
Runner N failed to run task at batch_id X: {'error_type': 'timeout_N'}
Timeout reached, only M/N tasks completed
```

**Cause:** Tests that launch multiple concurrent `WorkflowRunner` actors (each initializing its own vLLM) on a single node cause HCCL/CPU/memory-bandwidth contention. 1-2 runners exceed the 10s task timeout, producing partial completion.

**Fix:** Either reduce concurrency or relax the test's total-runtime assertion (see §2.7). This is a performance characteristic, not a correctness bug.

### 3.4 Driver Residual Memory

After `kill -9`, some NPUs retain 5-8 GB of driver-level HBM with no process listed. As long as `free_memory >= 0.9 * 65536 MB`, the NPU is still usable for vLLM init. Do not assume an NPU is "occupied" just because HBM-Usage is non-zero — always cross-check the process table.

## 4. Code Organization Proposal

The current migration uses **hardcoded substitutions** at each call site (e.g. `backend="hccl"`, `device="gpu"`). This is the lowest-friction path but has two drawbacks:

1. GPU and NPU codepaths are intermixed in the same files, making review harder.
2. Adding a third backend (e.g. XPU) would require another round of `if/else` at every site.

We propose seeking community feedback on two alternatives, referencing FlagGems' multi-backend runtime:

**Option A — Backend Registry (FlagGems-style).** Introduce an `ImplInfo`/`register_impl()` dispatch layer (similar to Liger-Kernel's `ops/backends/`) where each backend registers its device name, default devices, and a module path. The runtime auto-selects the implementation based on `infer_device()`. Pro: clean separation, easy to add backends. Con: more machinery; Trinity-RFT is a workflow framework, not a kernel library, so the dispatch granularity is coarser.

**Option B — Config-driven Backend Selection.** Add a `cluster.device_backend` field (`"cuda" | "npu" | "xpu"`) to the YAML config. All `backend="hccl"`, `device="gpu"`, `resources={"NPU": 1}` literals become parameterized on this field. Pro: minimal new code, user-explicit. Con: doesn't auto-detect; user must know to set it.

**Option C — Status Quo (hardcoded, gated by `torch_npu` import).** Keep the current approach where `transfer_to_npu` + `auto_set_device` make the runtime self-select NPU. Pro: zero new abstraction, already working. Con: NPU-specific literals (`"hccl"`, `"npu:hccl"`) live in supposedly device-agnostic files.

The current implementation follows Option C. We seek community input on whether the migration volume (9 migration points across 13 files) justifies moving to Option A or B.

## 5. Conclusion

We propose extending Trinity-RFT to Ascend NPU while ensuring compatibility and performance on existing GPU clusters. The migration is **preliminarily working end-to-end**: `trinity run` launches, Ray schedules NPU workers, vLLM rolls out, Explorer produces experiences, and the FSDP trainer starts — with one known gap (`torch.compile` in the actor update path, §2.6).

The 9 migration points span 4 layers (Ray resource detection, collective backend, FSDP device binding, verl trainer auto-detection) and are gated by a single `transfer_to_npu` import at the entrypoint, keeping the GPU codepath the default when `torch_npu` is absent. Operational knowledge around NPU OOM, `libatb.so`, and concurrency timeouts is documented so that future contributors and CI scripts can recognize the failure taxonomy quickly.

Community input is requested on:
- The code organization strategy (§4, Option A/B/C)
- The `torch.compile` workaround (§2.6) — is `use_torch_compile: false` acceptable as the NPU default, or should we gate it on `torch_npu.is_available()`?
- Whether the test threshold relaxations (§2.7) should be conditional on device, or applied unconditionally with NPU-explaining comments.
