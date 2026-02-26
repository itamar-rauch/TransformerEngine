# UBLib: API Design, Unit Tests, and Benchmarking Suite

## Context

We are extracting GPU communication primitives from TransformerEngine into a standalone
library called **caliperlib**. The library contains two backends:

- **UBNext** (SM 9.0+: Hopper, GB200, Blackwell and newer): Latency-optimized for small
  messages. Uses PyTorch symmetric memory, multicast hardware (`MULTIMEM_LD/ST`), Lamport
  polling, CGA/PDL, fused residual+RMSNorm. ~1,555 LOC. Architecture-agnostic where
  possible — requires multicast-capable NVLink, not a specific GPU generation.
- **Legacy UB** (broader GPU support): Bandwidth-optimized for large messages. Two kernel
  families coexist:
  - **UC path** (pre-Hopper compatible): Direct peer memory access via `commbuff` pointer
    arrays with rotating peer access pattern. Reduce-Write (RW) and Reduce-Reduce (RR)
    variants. Strided/atomic/FP8 variants, P2P send/recv.
  - **MC path** (Hopper+, gated by `use_mc && !UB_SKIPMC`): Hardware multicast via
    `MULTIMEM_LD/ST`, same instructions as UBNext. MC allreduce, reducescatter, allgather.
  - IPC sockets for multi-process setup, optional MPI bootstrap.
  - MNNVL support via CUDA fabric handles in `userbuffers-host.cpp`.

**What we extract:** Raw communication primitives from both backends + SymmAllocator/SymmTensor.
**What stays in TE:** GEMM overlap classes (CommOverlapBase, CommOverlapP2P) — they're tightly
coupled to TE's GEMM pipeline.

**The goal:** A clean library that TE can depend on. A **separate benchmarking repo**
(`caliperlib-bench`) depends on caliperlib as an external package and benchmarks all operations.
The user selects backend via an explicit API argument.

---

## 1. Library Structure

```
caliperlib/
├── pyproject.toml
├── setup.py                          # torch CUDAExtension build
├── caliperlib/
│   ├── __init__.py                   # Top-level: Backend enum, available_backends()
│   │
│   ├── ubnext/                       # Backend 1: SM 9.0+, symmetric memory
│   │   ├── __init__.py               # Re-exports: SymmAllocator, SymmTensor, ops
│   │   ├── allocator.py              # SymmAllocator class (pure collectives)
│   │   ├── tensor.py                 # SymmTensor class
│   │   ├── fused.py                  # DETACHABLE: fused residual+RMSNorm ops
│   │   ├── ops.py                    # Module-level convenience fns (TE compat)
│   │   └── _capsule.py               # to_capsule() helper
│   │
│   ├── legacy/                       # Backend 2: Ring collectives, broader GPU
│   │   ├── __init__.py               # Re-exports
│   │   ├── communicator.py           # Python wrapper around C communicator struct
│   │   └── types.py                  # Enums, constants
│   │
│   └── _common.py                    # Hardware detection, backend availability
│
├── csrc/                             # C++/CUDA sources
│   ├── include/caliperlib/
│   │   ├── ubnext.h                  # UBNext C API (5 functions)
│   │   ├── userbuffers.h             # Legacy communicator struct + ops
│   │   └── common.h                  # CUDACHECK, shared macros
│   ├── ubnext.cu                     # UBNext CUDA kernels
│   ├── userbuffers.cu                # Legacy CUDA kernels (ring RW/RR, strided, FP8)
│   ├── userbuffers-host.cpp          # Legacy host: communicator create/destroy, IPC
│   ├── ipcsocket.cc                  # IPC socket support
│   ├── ipcsocket.h
│   └── bindings.cpp                  # pybind11: both backends
│
└── tests/                            # See Section 3
```

### Source Files to Extract

| caliperlib destination | TE source | Notes |
|---|---|---|
| `caliperlib/ubnext/allocator.py` | `pytorch/cpp_extensions/symm_allocator.py` (lines 146-511) | SymmAllocator class, remove `get_ub` import |
| `caliperlib/ubnext/tensor.py` | `pytorch/cpp_extensions/symm_allocator.py` (lines 21-143) | SymmTensor class |
| `caliperlib/ubnext/ops.py` | `pytorch/cpp_extensions/symm_allocator.py` (lines 513-681) | Module-level functions + global `_allocator_map` |
| `caliperlib/ubnext/_capsule.py` | `pytorch/cpp_extensions/symm_allocator.py` (lines 13-19) | `to_capsule()` helper |
| `csrc/ubnext.cu` | `common/ubnext.cu` | 5 CUDA kernels, redefine CUDACHECK locally |
| `csrc/include/caliperlib/ubnext.h` | `common/include/transformer_engine/ubnext.h` | Remove `#include "transformer_engine.h"` |
| `csrc/userbuffers.cu` | `common/comm_gemm_overlap/userbuffers/userbuffers.cu` | UC/MC collective kernels + host wrappers |
| `csrc/userbuffers-host.cpp` | `common/comm_gemm_overlap/userbuffers/userbuffers-host.cpp` | Communicator create/destroy, IPC |
| `csrc/include/caliperlib/userbuffers.h` | `common/comm_gemm_overlap/userbuffers/userbuffers.h` | communicator struct, all C function decls |
| `csrc/ipcsocket.cc/h` | `common/comm_gemm_overlap/userbuffers/ipcsocket.cc/h` | IPC sockets |
| `csrc/bindings.cpp` | `common/util/pybind_helper.h` (lines 142-196) | Extract UBNext bindings; add legacy bindings |

---

## 2. Public API Design

### 2.1 Top-Level (`caliperlib.__init__`)

```python
from enum import Enum

class Backend(Enum):
    UBNEXT = "ubnext"    # SM 9.0+, symmetric memory, latency-optimized
    LEGACY = "legacy"    # Broader GPU, bandwidth-optimized

def available_backends() -> list[Backend]:
    """Detect available backends based on hardware + CUDA version."""

# Sub-package access
from . import ubnext
from . import legacy
```

### 2.2 UBNext Backend (`caliperlib.ubnext`)

**SymmAllocator** — primary explicit API. Pure collectives only; fused ops are in
a separate submodule (see 2.2b).

```python
class SymmAllocator:
    def __init__(self, size_bytes: int, device: torch.device,
                 dist_group: ProcessGroup): ...

    # Memory management
    def create_tensor(self, shape, dtype=torch.bfloat16) -> Optional[SymmTensor]: ...
    def allocate(self, nbytes) -> Tuple[Optional[int], Optional[torch.Tensor]]: ...
    def free(self, ptr: int): ...

    # Pure collective operations (no fusion)
    def allreduce(self, tensor_in, smlimit=0, cgasize=0) -> torch.Tensor: ...
        # Auto-selects mc/lamport/uc based on size and HW
    def allreduce_mc(self, tensor_in, smlimit=0, cgasize=0) -> torch.Tensor: ...
    def allreduce_lamport(self, tensor_in, smlimit=0, cgasize=0) -> torch.Tensor: ...
    def allreduce_uc(self, tensor_in, smlimit=0, cgasize=0) -> torch.Tensor: ...
    def allgather(self, tensor_in, smlimit=0) -> SymmTensor: ...
    def alltoall(self, tensor_in, smlimit=0) -> SymmTensor: ...

    # Properties
    @property
    def pool_size(self) -> int: ...
    @property
    def world_size(self) -> int: ...
    @property
    def rank(self) -> int: ...
    @property
    def multicast_available(self) -> bool: ...
```

**SymmTensor** — `torch.Tensor` subclass with pool-backed memory:

```python
class SymmTensor(torch.Tensor):
    def __new__(cls, pool, offset, shape, dtype, allocator): ...
    def __del__(self): ...          # returns memory to allocator
    def view(self, *shape): ...     # returns new SymmTensor, same backing memory
```

### 2.2b Fused Operations (`caliperlib.ubnext.fused`) — DETACHABLE

Fused ops (residual + RMSNorm) are in a separate submodule. This entire submodule
can be removed without affecting the core collective API. It calls the same CUDA
kernels but passes non-null `gamma`/`residual_in` parameters to enable fusion paths.

```python
# caliperlib/ubnext/fused.py — can be removed independently
def allreduce_fused(
    allocator: SymmAllocator,
    tensor_in: SymmTensor,
    hidden_size: int,
    residual_in: Optional[torch.Tensor] = None,
    residual_out: Optional[torch.Tensor] = None,
    gamma: Optional[torch.Tensor] = None,       # enables RMSNorm fusion
    eps: Optional[float] = None,
    smlimit: int = 0,
    cgasize: int = 0,
) -> torch.Tensor: ...
```

**Note:** The C kernels support fusion conditionally (`gamma != nullptr` enables
RMSNorm, `residual_in != nullptr` enables residual add). The Python split is purely
organizational — the kernel code itself doesn't need to change.

### 2.2c Module-level convenience functions (TE compatibility)

Global `_allocator_map` registry for TE backward compat. These call into the pure
collective API + fused API as needed.

```python
def request_allocator(dist_group, shape=None, dtype=torch.bfloat16) -> None: ...
def get_sym_tensor(shape, dtype, dist_group) -> Optional[SymmTensor]: ...
def allreduce(tensor_in, gamma=None, eps=None, smlimit=0, cgasize=0) -> SymmTensor: ...
def free_residual(tensor_in) -> None: ...
def restore(tensor, dist_group) -> SymmTensor: ...
def mem_stats() -> Dict: ...
```

### 2.3 Legacy Backend (`caliperlib.legacy`)

Python wrapper around the C `communicator` struct and raw collective operations.
No GEMM overlap classes — just communication primitives.

```python
class Communicator:
    """Wraps the legacy userbuffers communicator."""

    def __init__(self, rank: int, num_ranks: int,
                 local_rank: int, num_local: int,
                 node_id: int, num_nodes: int,
                 allgather_fn=None, barrier_fn=None,
                 use_mpi: bool = False): ...

    # Buffer management
    def register_buffer(self, size_bytes: int, allocate: bool = True) -> int: ...
    def get_buffer_ptr(self, handle: int) -> int: ...

    # Collectives (the bandwidth-optimized ops)
    def allgather_inplace(self, handle, offset, elements,
                          stream=None) -> None: ...
    def reducescatter_inplace(self, handle, offset, elements,
                              stream=None) -> None: ...
    def reducescatter_out(self, output, handle, offset, elements,
                          stream=None) -> None: ...
    def reducescatter_strided(self, output, handle, offset,
                              row_elements, col_elements,
                              stride_elements, stream=None) -> None: ...
    def reducescatter_strided_atomic(self, output, handle, offset,
                                     row_elements, col_elements,
                                     stride_elements, num_chunks,
                                     counters, stream=None) -> None: ...

    # FP8 variants
    def reducescatter_fp8(self, output, scale, handle, offset,
                          elements, fp8_type, stream=None) -> None: ...

    # P2P
    def send(self, src_handle, src_offset, dst_handle, dst_offset,
             bytes, peer, stream=None) -> None: ...
    def recv(self, src_handle, src_offset, dst_handle, dst_offset,
             bytes, peer, stream=None) -> None: ...
    def sendrecv(self, src_handle, dst_handle, send_offset,
                 recv_offset, bytes, send_peer, recv_peer,
                 stream=None) -> None: ...

    # Sync helpers
    def producer(self, atomic_ptr, chunk_id, stream) -> None: ...
    def consumer(self, atomic_ptr, chunk_id, stream) -> None: ...
    def reset_counters(self, atomic_ptr, num_chunks, allgather,
                       stream) -> None: ...

    # Properties
    @property
    def rank(self) -> int: ...
    @property
    def size(self) -> int: ...
    @property
    def local_rank(self) -> int: ...
    @property
    def supports_multicast(self) -> bool: ...

    def destroy(self) -> None: ...
```

### 2.4 TE Re-Integration

TE changes are minimal — thin wrappers that re-export caliperlib:

**`pytorch/cpp_extensions/symm_allocator.py`** becomes:
```python
from caliperlib.ubnext import SymmAllocator, SymmTensor
from caliperlib.ubnext.ops import (
    request_allocator as ubsymm_request_allocator,
    get_sym_tensor as ubsymm_get_sym_tensor,
    allreduce as ubsymm_allreduce,
    free_residual as ubsymm_free_residual,
    restore as ubsymm_restore,
    mem_stats as ubsymm_mem_stats,
)
from caliperlib.ubnext._capsule import to_capsule
```

No changes needed in `linear.py`, `layernorm_linear.py`, `layernorm_mlp.py` — they
import from `cpp_extensions` which re-exports from caliperlib.

**`pyproject.toml`**: Add `caliperlib>=0.1.0` to dependencies.

---

## 3. Unit Test Plan

### 3.1 Test Structure

```
tests/
├── conftest.py                           # Shared fixtures, skip markers
│
├── test_symm_tensor.py                   # Single-GPU: SymmTensor lifecycle
├── test_allocator_pool.py                # Single-GPU: Pool alloc/free/merge
├── test_capsule.py                       # Single-GPU: PyCapsule helper
├── test_backend_detection.py             # Single-GPU: available_backends()
│
└── distributed/                          # Multi-GPU (launched via srun/mpirun)
    ├── conftest.py                       # run_distributed_test() helper
    │
    ├── test_ubnext_allreduce.py          # 3 allreduce variants
    ├── test_ubnext_allgather.py          # Multicast allgather
    ├── test_ubnext_alltoall.py           # Unicast alltoall
    ├── test_ubnext_fused_ops.py          # Residual + RMSNorm fusion
    ├── test_ubnext_cuda_graphs.py        # Graph capture/replay
    ├── test_ubnext_convenience.py        # Module-level functions (global registry)
    │
    ├── test_legacy_collectives.py        # Legacy allgather, reducescatter
    ├── test_legacy_p2p.py               # Legacy send/recv/sendrecv
    ├── test_legacy_fp8.py               # Legacy FP8 variants
    ├── test_legacy_strided.py           # Strided/atomic reducescatter
    │
    └── _workers/                         # Worker scripts for subprocess tests
        ├── _run_ubnext_op.py
        └── _run_legacy_op.py
```

### 3.2 Single-GPU Tests

**`test_symm_tensor.py`** (no distributed setup, uses mock pool):

| Test | What It Validates |
|------|-------------------|
| `test_create_basic_shapes` | Shapes (1,), (8,8), (4,16,32) create valid tensors |
| `test_dtype_support` | bf16, fp32, fp16 all work |
| `test_view_reshape` | `.view(new_shape)` returns SymmTensor, same data_ptr |
| `test_del_returns_memory` | After `del tensor`, allocator free list grows |
| `test_refcount_tracking` | Multiple views; memory freed only when all deleted |
| `test_data_ptr_in_pool` | `data_ptr()` falls within pool bounds |
| `test_fill_and_read` | Write and readback produce correct values |
| `test_clone_is_regular` | `.clone()` returns regular torch.Tensor |

**`test_allocator_pool.py`** (no distributed setup):

| Test | What It Validates |
|------|-------------------|
| `test_allocate_fits` | Basic allocation succeeds |
| `test_allocate_returns_none_when_full` | Exhausted pool returns None |
| `test_free_and_reallocate` | Free + re-allocate reuses offset |
| `test_merge_adjacent_free` | Adjacent free blocks merge correctly |
| `test_graph_vs_nongraph_pools` | Graph-mode allocs from graph pool, eager from non-graph |
| `test_reg0_reserved` | First 1024 bytes never allocated to users |
| `test_fragmentation_recovery` | Alloc A,B,C; free A,C; merged space usable |
| `test_pool_size_env_override` | `NVTE_UB_SYMM_POOL_SIZE` env var works |
| `test_graph_pool_share_env` | `NVTE_UBNEXT_GRAPH_POOL_SHARE` controls split |

### 3.3 Multi-GPU Tests

All multi-GPU tests use the subprocess pattern:
1. Outer pytest file calls `run_distributed_test(script, num_procs, args)`
2. Helper launches `srun --ntasks=N --gpus-per-node=N _workers/_run_*.py`
   (or falls back to `mpirun -np N` if Slurm is unavailable in dev environments)
3. Worker detects rank via `SLURM_PROCID` / `OMPI_COMM_WORLD_RANK`, initializes
   `torch.distributed`, runs op, compares vs reference, prints PASS/FAIL
4. Outer test asserts on return code + stdout

**UBNext allreduce** (`test_ubnext_allreduce.py`):

| Test | Reference | Sizes |
|------|-----------|-------|
| `test_allreduce_mc_large` | `torch.distributed.all_reduce` | 2M, 8M, 16M elements |
| `test_allreduce_lamport_small` | `torch.distributed.all_reduce` | 64, 1K, 512K, 1M elements |
| `test_allreduce_uc_fallback` | `torch.distributed.all_reduce` | 1K, 1M elements |
| `test_allreduce_ranks_2_4_8` | same | Parametrized by GPU count |
| `test_allreduce_random_seeds` | same | 3 different seeds |
| `test_allreduce_chunked` | same | nchunks=2, nchunks=4 |

**UBNext fused ops** (`test_ubnext_fused_ops.py`):

| Test | Reference |
|------|-----------|
| `test_fused_residual_only` | Manual `all_reduce` then `+=` residual |
| `test_fused_rmsnorm` | Manual `all_reduce` → `+= residual` → `rmsnorm` |
| `test_fused_hidden_sizes` | hidden_size = 1024, 4096, 8192 |
| `test_fused_vs_unfused_numerics` | Compare fused kernel output vs sequential ops |

**UBNext allgather/alltoall**:

| Test | Reference |
|------|-----------|
| `test_allgather_basic` | `torch.distributed.all_gather` |
| `test_allgather_shapes` | (B, H) for various B |
| `test_alltoall_basic` | Manual all-to-all via send/recv |

**UBNext CUDA graphs** (`test_ubnext_cuda_graphs.py`):

SymmAllocator maintains a separate "graph pool" (90% of total) because CUDA graph
replay requires stable memory addresses — tensors allocated during capture must not
be reallocated between replays. These tests verify the graph pool logic works:

| Test | What It Validates |
|------|-------------------|
| `test_allreduce_in_graph` | Capture → replay → verify correctness |
| `test_graph_multiple_replays` | 10 replays produce correct results |
| `test_graph_pool_allocation` | Graph-mode allocs use graph pool (fixed offsets) |

**Legacy collectives** (`test_legacy_collectives.py`):

| Test | Reference |
|------|-----------|
| `test_allgather_inplace` | `torch.distributed.all_gather` |
| `test_reducescatter_inplace` | `torch.distributed.reduce_scatter` |
| `test_reducescatter_strided` | Manual reference |
| `test_reducescatter_atomic` | Manual reference |

**Legacy P2P** (`test_legacy_p2p.py`):

| Test | Reference |
|------|-----------|
| `test_send_recv` | Manual copy verification |
| `test_sendrecv_ring` | Ring pattern correctness |

**Legacy FP8** (`test_legacy_fp8.py`):

| Test | Reference |
|------|-----------|
| `test_reducescatter_fp8` | Dequant → reduce → compare |

### 3.4 Correctness Strategy

- **Reference:** `torch.distributed` collectives (NCCL backend)
- **Tolerances:** bf16 `atol=0.001, rtol=0.02`; FP8 `atol=0.0625, rtol=0.125`
- **Comparison:** `torch.testing.assert_close()`
- **Edge cases:** Zero tensors, near-max bf16 values, pool exhaustion, zero-element shapes

---

## 4. Benchmarking Suite

Separate repo: **`caliper-bench`**. See **Section 7** for full design
(nccl-tests-compatible CLI, output format, Slurm/MPI launch, comparison modes).

---

## 5. TE Regression Testing Strategy

Extracting SymmAllocator into caliperlib must not break any existing TE functionality.

### 5.1 What TE Tests Already Validate

| TE Test File | What It Tests | Launch |
|---|---|---|
| `test_linear_comms.py` | SymmAllocator allreduce (lamport, simple), fused RMSNorm+residual, `--comm_type ubnext/sym` | `srun` |
| `test_fused_linear_comms.py` | Fused MLP pipeline with `--comm_type ubnext_add_rms` | `srun` |
| `test_comm_gemm_overlap.py` | Old UB GEMM+comm overlap (all overlap modes) | `srun` / `mpirun` |

These tests compare against `torch.distributed.all_reduce` (NCCL) as reference.
After extraction, these **same TE tests must pass unchanged** — that's the primary
regression gate.

### 5.2 TE Integration Verification Plan

**Step 1 — caliperlib standalone tests pass:**
```bash
cd caliperlib && pytest tests/           # single-GPU
cd caliperlib && pytest tests/distributed/ # multi-GPU
```

**Step 2 — Install caliperlib, then run TE's existing tests:**
```bash
pip install -e ./caliperlib
cd transformer_engine

# UBNext path (SymmAllocator via caliperlib)
srun --ntasks=8 --gpus-per-node=8 python \
    tests/pytorch/distributed/test_linear_comms.py \
    --validate --comm_type ubnext --iterations 100

srun --ntasks=8 --gpus-per-node=8 python \
    tests/pytorch/distributed/test_fused_linear_comms.py \
    --comm_type ubnext_add_rms --iterations 100

# Old UB path (legacy primitives via caliperlib)
pytest tests/pytorch/distributed/test_comm_gemm_overlap.py -v
```

**Step 3 — Performance sanity check:**
Compare latency/bandwidth from `caliperlib-bench` against TE's inline timing from
`run_gemm_with_overlap.py --timing-iters 200` to ensure no performance regression.

### 5.3 TE's CI Must Pin to caliperlib Version

TE's `pyproject.toml` should pin `caliperlib>=0.1.0,<0.2.0` (compatible range). TE's CI
pipeline installs caliperlib before running distributed tests. Two options:

- **Option A (recommended initially):** TE CI installs caliperlib from source (`pip install
  git+https://github.com/NVIDIA/caliperlib.git@v0.1.0`) in the test environment.
- **Option B (later):** TE CI installs from PyPI (`pip install caliperlib>=0.1.0`).

---

## 6. CI/CD for caliperlib

### 6.1 GitHub Actions Workflows

**`build.yml`** — On every push/PR:
1. Build `pip install -e .` on Ubuntu + CUDA 12.x container
2. Run single-GPU tests (`pytest tests/test_allocator_pool.py tests/test_symm_tensor.py`)
3. Lint (ruff/flake8) + type check (mypy, optional)

**`distributed-tests.yml`** — On merge to main, or manual trigger:
1. Allocate multi-GPU node (2-8 GPUs)
2. Run `pytest tests/distributed/` (all multi-GPU tests)
3. Requires NVIDIA CI infrastructure (Blossom/Jenkins) or self-hosted runners with GPUs

**`te-integration.yml`** — Nightly or on caliperlib release tags:
1. Install caliperlib from current branch
2. Clone TE, install TE with caliperlib
3. Run TE's `test_linear_comms.py` and `test_fused_linear_comms.py`
4. Gate: all TE tests must pass before caliperlib release

### 6.2 Release Process

1. Tag caliperlib release (e.g., `v0.1.0`)
2. CI builds wheels for CUDA 12.x + Python 3.10/3.11/3.12
3. Run full test suite including TE integration
4. Publish to PyPI (or internal registry)
5. Update TE's dependency pin

---

## 7. caliperlib-bench: nccl-tests-Compatible Benchmarking Suite

### 7.1 Design Goal

Match the `nccl-tests` CLI interface and output format as closely as possible, so
users can directly compare caliperlib results against nccl-tests results.

### 7.2 Repo Structure

```
caliperlib-bench/
├── pyproject.toml                    # depends on: caliperlib, torch
├── caliper_bench/
│   ├── __init__.py
│   ├── __main__.py                   # CLI: python -m caliper_bench
│   ├── runner.py                     # Multi-GPU launch, timing
│   ├── collectives/                  # One module per collective
│   │   ├── all_reduce.py
│   │   ├── all_gather.py
│   │   ├── reduce_scatter.py
│   │   ├── all_to_all.py
│   │   └── sendrecv.py
│   ├── baselines.py                  # NCCL baseline via torch.distributed
│   ├── report.py                     # nccl-tests-compatible output
│   ├── configs.py                    # Default parameter ranges
│   └── _worker.py                    # Worker script (launched by srun/mpirun)
└── tests/
    └── test_smoke.py
```

### 7.3 CLI Interface (nccl-tests-compatible arguments)

```
python -m caliper_bench <collective> [OPTIONS]

Collectives:
  all_reduce       AllReduce (UBNext mc/lamport/uc, Legacy mc/rw/rr)
  all_gather       AllGather (UBNext mc, Legacy mc/uc)
  reduce_scatter   ReduceScatter (Legacy mc/rr, strided, atomic, FP8)
  all_to_all       AllToAll (UBNext uc)
  sendrecv         P2P send/recv (Legacy)

Size sweep (matching nccl-tests):
  -b, --minbytes SIZE     Minimum message size (default: 32M). Accepts K/M/G.
  -e, --maxbytes SIZE     Maximum message size (default: 32M)
  -i, --stepbytes SIZE    Additive step (default: 1M)
  -f, --stepfactor N      Multiplicative factor (overrides -i)

Timing:
  -n, --iters N           Timed iterations (default: 20)
  -w, --warmup_iters N    Warmup iterations (default: 5)

GPU/Process:
  -g, --ngpus N           GPUs per process (default: 1)
  -t, --nthreads N        Threads per process (default: 1)

Data:
  -d, --datatype TYPE     bf16 (default), fp16, fp8
  -o, --op OP             sum (default)

caliperlib-specific — collective parameters:
  --backend BACKEND       ubnext, legacy, nccl, all (default: all)
  --kernel VARIANT        mc, uc, lamport, rw, rr, auto (default: auto)
  --smlimit N             SM count limit for comm kernels (default: 0 = no limit)
  --cgasize N             CGA cluster size (default: 0 = no clustering)
  --num-chunks N          Number of chunks for pipelined ops (default: 1)
  --num-comm-sm N         Communication SMs for legacy backend (default: 16)

Fused operations (detachable, off by default):
  --fused FUSED           none, residual, residual+rmsnorm (default: none)
  --hidden-size N         Hidden dim for fused ops (required if fused != none)

Graph/Correctness:
  -G, --cudagraph N       CUDA graph replays (default: 0 = disabled)
  -c, --check N           Correctness check iterations (default: 1)

Output:
  -J, --output_file PATH  JSON output (if .json extension)
```

### 7.4 Launch Methods

**Single-node via Slurm:**
```bash
srun --ntasks=8 --gpus-per-node=8 \
    python -m caliper_bench all_reduce -b 8 -e 128M -f 2
```

**Multi-node via Slurm:**
```bash
# Interactive:
srun --nodes=2 --ntasks-per-node=8 --gpus-per-node=8 \
    python -m caliper_bench all_reduce -b 8 -e 8G -f 2

# Batch submission:
#!/bin/bash
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --time=00:30:00
srun python -m caliper_bench all_reduce -b 8 -e 8G -f 2 --backend all
```

**MPI (if legacy backend needs MPI bootstrap):**
```bash
mpirun -np 8 python -m caliper_bench all_reduce -b 8 -e 128M -f 2
```

The worker auto-detects the launch method via environment variables
(`SLURM_PROCID` / `OMPI_COMM_WORLD_RANK`) and initializes accordingly.

### 7.5 Examples

```bash
# Sweep allreduce from 8B to 128MB, doubling each step, all backends
srun --ntasks=8 --gpus-per-node=8 \
    python -m caliper_bench all_reduce -b 8 -e 128M -f 2 --backend all

# Vary SM limit for UBNext
srun --ntasks=8 --gpus-per-node=8 python -m caliper_bench all_reduce \
    -b 1M -e 1M --backend ubnext --smlimit 16,32,64

# Legacy reducescatter, vary chunk count
srun --ntasks=8 --gpus-per-node=8 python -m caliper_bench reduce_scatter \
    -b 1M -e 64M -f 2 --backend legacy --kernel rr --num-chunks 1,2,4,8

# Multi-node: 2 nodes × 8 GPUs
srun --nodes=2 --ntasks-per-node=8 --gpus-per-node=8 \
    python -m caliper_bench all_reduce -b 8 -e 8G -f 2

# Compare vs nccl-tests (same sweep, compatible output format):
srun --ntasks=8 --gpus-per-node=8 ./build/all_reduce_perf -b 8 -e 128M -f 2 -g 1
srun --ntasks=8 --gpus-per-node=8 python -m caliper_bench all_reduce -b 8 -e 128M -f 2
```

### 7.6 Output Format (nccl-tests-compatible columns)

```
#
# caliper_bench all_reduce  (8 GPUs, backend=all)
#
#                                                  ubnext                    legacy                    nccl
#       size         count    type   redop     time   algbw   busbw     time   algbw   busbw     time   algbw   busbw  #wrong
#        (B)    (elements)                      (us)  (GB/s)  (GB/s)     (us)  (GB/s)  (GB/s)     (us)  (GB/s)  (GB/s)
           8             4    bf16     sum     4.21    0.00    0.00    28.45    0.00    0.00    12.10    0.00    0.00       0
        1024           512    bf16     sum     4.52    0.23    0.40     6.32    0.16    0.28    13.20    0.08    0.14       0
     1048576        524288    bf16     sum    12.30  85.25  149.18    14.10   74.36  130.14    18.70   56.07   98.13       0
   134217728      67108864    bf16     sum    68.40 1962.2 3433.9    52.10 2576.2 4508.3    82.10 1635.0 2861.3       0
# Avg bus bandwidth    : ubnext=896.4  legacy=1159.7  nccl=769.1
```

Bandwidth formulas match nccl-tests exactly:
- `algBw = size / 1e9 / (time_us / 1e6)`
- `busBw = algBw * 2*(nranks-1)/nranks` (for allreduce)

### 7.7 Comparison Modes

```bash
# Side-by-side: all caliperlib backends vs NCCL
srun --ntasks=8 --gpus-per-node=8 \
    python -m caliper_bench all_reduce -b 8 -e 128M -f 2 --backend all

# UBNext kernel variants
srun --ntasks=8 --gpus-per-node=8 \
    python -m caliper_bench all_reduce -b 8 -e 128M -f 2 \
    --backend ubnext --kernel mc,lamport,uc

# Latency vs bandwidth crossover point
srun --ntasks=8 --gpus-per-node=8 \
    python -m caliper_bench all_reduce -b 64 -e 64M -f 2 \
    --backend ubnext,legacy
```

---

## 8. Implementation Sequence

### Phase 1: Scaffold + UBNext extraction (Week 1)
1. Create caliperlib repo with `pyproject.toml`, `setup.py` (CUDAExtension)
2. Extract `ubnext.cu`, `ubnext.h` → `csrc/`; remove TE includes
3. Extract SymmAllocator, SymmTensor, ops → `caliperlib/ubnext/`; remove `get_ub` import
4. Create `csrc/bindings.cpp` from `pybind_helper.h` lines 142-196
5. Verify `pip install -e .` builds and `import caliperlib.ubnext` works

### Phase 2: Legacy extraction (Week 1-2)
1. Copy `userbuffers.cu`, `userbuffers-host.cpp`, `userbuffers.h`, `ipcsocket.cc/h`
2. Create `caliperlib/legacy/communicator.py` Python wrapper
3. Add legacy bindings to `csrc/bindings.cpp`
4. Verify `import caliperlib.legacy` works

### Phase 3: Unit tests (Week 2-3)
1. Single-GPU tests: allocator pool, SymmTensor lifecycle
2. Multi-GPU UBNext tests: allreduce (3 variants), allgather, alltoall, fused ops
3. Multi-GPU legacy tests: allgather, reducescatter, P2P, FP8
4. CUDA graph tests

### Phase 4: Benchmarking suite — separate repo `caliperlib-bench` (Week 3-4)
1. Create `caliperlib-bench` repo with `pyproject.toml` depending on `caliperlib`
2. CLI (`__main__.py`) with nccl-tests-compatible arguments
3. Implement per-collective modules (all_reduce, all_gather, etc.)
4. Implement nccl-tests-compatible output format
5. NCCL baselines via `torch.distributed`
6. Report: table (stdout), JSON (`-J output.json`)

### Phase 5: TE integration + regression (Week 4-5)
1. Replace `symm_allocator.py` with caliperlib re-exports (Section 2.4)
2. Add `caliperlib>=0.1.0` to TE `pyproject.toml`
3. Remove vendored `ubnext.cu`, `ubnext.h`, pybind11 lines from TE
4. Run TE regression suite (Section 5.2): `test_linear_comms.py`,
   `test_fused_linear_comms.py`, `test_comm_gemm_overlap.py`
5. Performance sanity: compare caliperlib-bench numbers before/after extraction

### Phase 6: CI/CD setup (Week 5)
1. GitHub Actions for caliperlib: build + single-GPU tests on every PR
2. Multi-GPU test workflow (self-hosted or Blossom)
3. TE integration nightly test
4. caliperlib-bench CI: smoke test on merge

---

## 9. Verification Checklist

- **Build:** `pip install -e .` succeeds on CUDA 12+ system
- **Import:** `python -c "import caliperlib; print(caliperlib.available_backends())"` returns backends
- **Single-GPU tests:** `pytest tests/test_allocator_pool.py tests/test_symm_tensor.py`
- **Multi-GPU tests:** `pytest tests/distributed/` (requires 2+ GPUs)
- **Benchmark smoke:**
  `srun --ntasks=2 --gpus-per-node=2 python -m caliper_bench all_reduce -b 1M -e 1M`
- **TE regression (critical):**
  - `srun --ntasks=8 --gpus-per-node=8 python tests/pytorch/distributed/test_linear_comms.py --validate --comm_type ubnext`
  - `srun --ntasks=8 --gpus-per-node=8 python tests/pytorch/distributed/test_fused_linear_comms.py --comm_type ubnext_add_rms`
  - `pytest tests/pytorch/distributed/test_comm_gemm_overlap.py -v`
- **Performance regression:** caliperlib-bench all_reduce busBw within 5% of pre-extraction baseline
