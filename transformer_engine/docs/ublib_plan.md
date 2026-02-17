# UBLib Design Plan — Transport-Aware Architecture

## Project Status Summary

### Where We Are

We completed a thorough investigation of TransformerEngine's UBNext code (the *correct* code to extract — not the old `comm_gemm_overlap/userbuffers/` we originally looked at). We have:

1. **Full understanding of the current implementation** — SymmAllocator, SymmTensor, 5 CUDA kernels, memory pool architecture, REG0 flag layout, synchronization model, fused operation support
2. **Comprehensive diagrams** — 7 Mermaid documents with 47 PNG renders covering architecture, memory allocation, SymmTensor lifecycle, allreduce flow, Lamport sync, full call stack, and other operations
3. **Updated design document** — `ublib_design_ubnext.md` replacing the outdated `ublib_design.md`
4. **Research on NCCL, PyTorch symmetric memory, and multi-node** — including web research on NCCL 2.28 Device API, PyTorch SymmetricMemory roadmap, MNNVL support
5. **Transport abstraction design** — with skeleton APIs for NVLink, MNNVL, and east-west (IB/RoCE)

### What's Straightforward

| Item | Confidence | Notes |
|------|-----------|-------|
| **Code extraction** (Phase 1) | High | Just moving files, minimal changes. ~1,555 LOC total. |
| **SymmAllocator + SymmTensor** | High | Self-contained, clean code. Only dependency is PyTorch. |
| **CUDA kernels** | High | Only TE dependency is one `#include` (for CUDACHECK macro). Trivial to inline. |
| **PyBind11 bindings** | High | 55 lines, already isolated in pybind_helper.h. |
| **NVLink transport** | High | Current implementation works. Just wrap in transport interface. |
| **TE integration** | High | Import path changes + add pip dependency. Existing tests validate. |
| **Build system** | High | `torch.utils.cpp_extension.CUDAExtension` handles CUDA compilation. |

### What Needs More Architectural Decisions

| Item | Uncertainty | Who Should Decide | Key Question |
|------|-----------|-------------------|--------------|
| **East-west (IB/RoCE) implementation** | High | Master architect + team | Hierarchical (NCCL inter-node) vs NCCL GIN vs NVSHMEM? |
| **MNNVL scope** | Medium | Architect | Should MNNVL transport use CUDA driver APIs directly, or wait for PyTorch symmetric memory to support it natively? |
| **Kernel changes for network transport** | High | Architect | Current kernels use `MULTIMEM_LD/ST` — these only work on NVLink. Need fundamentally different kernels for IB/RoCE, or use NCCL for that path entirely? |
| **Repository ownership** | Low | Management | `NVIDIA/ublib` or different org? |
| **Versioning strategy** | Low | Team | Independent releases or tied to TE? Semantic versioning? |
| **PyPI wheel matrix** | Medium | DevOps | Which CUDA versions to build wheels for? How to handle PyTorch version compat? |

### Open Questions for Architect Review

1. **Should UBLib kernels ever run over IB/RoCE, or should we always delegate inter-node to NCCL?**
   - UBNext's kernels fundamentally assume direct GPU memory access (`MULTIMEM_LD/ST`, `commbuff` pointer arrays)
   - Over IB/RoCE, you can't do direct loads — need RDMA or message passing
   - Recommendation: Hierarchical (UBLib intra-domain, NCCL inter-domain), but architect should weigh in

2. **For MNNVL: should the multicast object creation be in Python or C++?**
   - Old userbuffers did it in C++ (`cuMulticastCreate`, `cuMulticastAddDevice`, `cuMulticastBindMem`)
   - Could potentially do it via PyTorch's symmetric memory if/when it supports MNNVL
   - We proposed hybrid: C++ reference impl from old UB + interface for PyTorch native

3. **How should the transport be selected at runtime?**
   - Auto-detect based on hardware topology? (check NVLink, MNNVL fabric, etc.)
   - User-specified via env var or constructor arg?
   - Both? (auto-detect with override)

4. **Should SymmAllocator remain a Python class, or should we move it to C++?**
   - Currently Python with good performance (allocation is not hot path)
   - C++ would allow non-Python consumers
   - For now: keep Python (matches extraction goal), add C++ later if needed

---

## Detailed Technical Plan

### How SymmAllocator Works Today

#### Architecture

UBNext is a 3-layer stack (~1,555 LOC total):

| Layer | File | LOC | Role |
|-------|------|-----|------|
| **Python API** | `pytorch/cpp_extensions/symm_allocator.py` | ~680 | Memory pool, SymmTensor, operation dispatch |
| **C API** | `common/include/transformer_engine/ubnext.h` | ~50 | Extern C function declarations |
| **CUDA Kernels** | `common/ubnext.cu` | ~770 | GPU kernels with multicast/unicast variants |

PyBind11 bindings in `common/util/pybind_helper.h` (lines 143-196) bridge Python↔C++.

#### Initialization Flow

1. **`ubsymm_request_allocator(group, shape, dtype)`** — Called during model `__init__` (from `linear.py:1246`, `layernorm_linear.py`). Accumulates the maximum tensor size needed per process group. Lazy — no allocation happens yet.

2. **`ubsymm_get_sym_tensor(shape, dtype, group)`** — Called on first forward pass. Triggers actual allocation:
   - Computes pool size: `6 × max_tensor_size` (configurable via `NVTE_UB_SYMM_POOL_SIZE`)
   - Creates `SymmAllocator(size_bytes, device, group)`

3. **`SymmAllocator.__init__`** has two paths:
   - **Default path (symmetric memory):**
     ```python
     self.internal_pool = symm_mem.empty(pool_size, dtype=uint8, device=device)
     self.hdl0 = symm_mem.rendezvous(self.internal_pool, dist_group)
     self.mc0_ptr = self.hdl0.multicast_ptr   # NVLink SHARP multicast address
     # Store UC pointers in REG0 (first 1024 bytes of pool)
     self.internal_pool.view(int64)[:world_size].copy_(tensor(self.hdl0.buffer_ptrs))
     ```
   - **Legacy UB path** (`NVTE_USE_UB_FOR_UBNEXT`): Uses the old CommOverlapBase buffer.

   `symm_mem.empty()` uses CUDA VMM APIs (`cuMemCreate`) to allocate memory visible to all peers. `symm_mem.rendezvous()` exchanges handles and maps memory, returning a handle with `multicast_ptr` (NVLS multicast address space) and `buffer_ptrs` (per-rank unicast GPU pointers).

#### Memory Pool Layout

```
Pool (contiguous uint8 tensor, 2MB-aligned)
├── REG0 [0:1024]                          ← Control region
│   ├── UC pointers [0 : world_size*8]     ← buffer_ptrs from rendezvous
│   └── Sync flags [world_size*8 : 1024]   ← 10 int32 flags for kernel sync
├── Graph Pool [1024 : graph_pool_size]     ← 90% of pool (CUDA graph mode)
└── Non-Graph Pool [graph_pool_size : end]  ← 10% of pool (eager mode)
```

REG0 flags (indexed from `uc0ptr + ranks*8`):

| Flag | Name | Used By |
|------|------|---------|
| 0 | `NVLS2_LAMPORT_ID` | Lamport allreduce iteration counter |
| 1 | `NVLS2_LAMPORT_SM_SYNC` | Per-SM sync for Lamport |
| 2 | `NVLS2_LAMPORT_RS_BAR` | Reduce-scatter barrier (Lamport) |
| 3 | `NVLS2_ID` | Standard allreduce iteration counter |
| 4 | `NVLS2_SM_SYNC` | Per-SM sync for standard allreduce |
| 5 | `NVLS2_RS_BAR` | Reduce-scatter barrier |
| 6 | `NVLS2_AG_BAR` | AllGather barrier |
| 7 | `NVLS1_ID` | AllGather/AllToAll iteration counter |
| 8 | `NVLS1_SM_SYNC` | Per-SM sync for gather ops |
| 9 | `NVLS1_BAR` | Barrier for gather ops |

#### Allocation

First-fit allocator with separate free lists per mode (graph vs non-graph). Tracks `(offset, size, refcount)` tuples. Merges adjacent free segments on deallocation.

#### SymmTensor

`torch.Tensor` subclass that views a slice of the pool (`pool[offset:offset+nbytes].view(dtype).view(*shape)`). Reference counted — memory returns to free list when refcount reaches 0. `view()` creates new SymmTensor with same backing memory.

#### Communication Operations

**AllReduce** — The main operation. Decision tree:
- If `numel > 1M`: **`allreduce_simple`** → `ubnext_allreduce_2shot_mc` (multicast, barrier sync)
- If `numel ≤ 1M`: **`allreduce_lamport`** → `ubnext_allreduce_2shot_mc_lamport` (lock-free Lamport sync)
- If multicast unavailable: **`allreduce_uc`** → `ubnext_allreduce_2shot_uc` (unicast fallback)

All use a **2-shot algorithm**: Phase 1 reduce-scatter (each rank gets partial sum), Phase 2 allgather (broadcast results).

Supports **fused operations**: residual addition + RMSNorm in the same kernel. Controlled by `gamma`/`eps` parameters.

**Chunking**: Tensors split into `nchunks` for pipelined execution.

**AllGather** — `ubnext_allgather_mc`: Each rank writes its chunk via `MULTIMEM_ST`, barrier sync.

**AllToAll** — `ubnext_alltoall`: Warp-partitioned unicast writes to each peer's memory.

#### CUDA Kernel Internals

Key PTX instructions (Hopper-only):
- `multimem.ld_reduce.global.add.v4.bf16x2` — Multicast load + hardware reduce across ranks
- `multimem.st.global.v4.f32` — Multicast store, visible to all ranks
- `multimem.red.add.u32` (`ATOMIC_MCINC`) — Atomic multicast increment (barriers)
- `red.global.add.u32` (`ATOMIC_UCINC`) — Unicast global atomic

### Comparison with NCCL

| Aspect | PyTorch `_symmetric_memory` | NCCL |
|--------|---------------------------|------|
| **Level** | Low-level building block | High-level collective API |
| **Scope** | NVLink domain only (currently) | Multi-node (IB, RoCE, NVLink, MNNVL) |
| **Algorithm** | User writes kernels | Built-in ring/tree/SHARP |
| **Multi-node** | Limited (NVSHMEM in PyTorch 2.8+) | Full (MNNVL since NCCL 2.25.2) |
| **IB/RoCE** | Not supported | GIN in NCCL 2.28+ |

**What UBNext does better**: Fused ops (AllReduce+RMSNorm+residual), graph-aware pool allocator, Lamport sync for small tensors, fine-grained SM/CGA control.

**What NCCL does that UBNext cannot**: Multi-node ring/tree, pluggable transports, topology-aware routing, error handling, in-network reduction (SHARP).

### Current Single-Node Limitations

1. `MULTIMEM_LD/ST` — NVLink SHARP only (not IB/RoCE, but works across MNNVL)
2. `ATOMIC_MCINC` — Multicast atomic, NVLink domain only
3. `cudaGridDependencySynchronize()` — Local GPU, not network-aware
4. `commbuff` pointer array — Direct GPU addresses, invalid across IB/RoCE
5. PyTorch `symm_mem.rendezvous()` — Limited to single NVLink domain currently

**Key insight**: For MNNVL, same multicast instructions work (NVLink extends across nodes). For IB/RoCE, kernels fundamentally cannot be used — need different approach.

### Proposed Architecture

```
┌───────────────────────────────────────────────────┐
│          Python API (SymmAllocator, ops)           │
├───────────────────────────────────────────────────┤
│          Algorithm Layer                           │
│  AllReduce(2-shot) | AllGather | AllToAll | Fused  │
├───────────────────────────────────────────────────┤
│          Transport Abstraction                     │
│  NVLink(MC+UC) | MNNVL(fabric) | Network(skeleton)│
├───────────────────────────────────────────────────┤
│          Memory Management                         │
│  Pool Allocator | SymmTensor | symm_mem/NCCL       │
└───────────────────────────────────────────────────┘
```

### Implementation Steps

1. **Create ublib package** — Repository structure, build system, transport abstraction skeleton
2. **Extract core code** — Move SymmAllocator, SymmTensor, kernels, bindings (no behavioral changes)
3. **Implement transport interface** — `base.py` (abstract), `nvlink.py` (current), `mnnvl.py` (hybrid), `network.py` (API only)
4. **Refactor allocator** — Accept Transport instead of hard-coding symmetric memory
5. **Update TE** — Add ublib dependency, update imports, remove vendored code
6. **Add MNNVL reference** — Port fabric handle exchange from old userbuffers-host.cpp

### Decisions Made

- **East-west (IB/RoCE)**: Design API skeleton only, implementation TBD after architect consultation
- **MNNVL**: Hybrid — port old UB fabric code as reference, design interface for PyTorch-native MNNVL

### Files to Create (ublib)

```
ublib/
├── pyproject.toml, setup.py
├── ublib/
│   ├── __init__.py, allocator.py, tensor.py, ops.py
│   └── transport/
│       ├── __init__.py, base.py, nvlink.py, mnnvl.py, network.py
├── csrc/
│   ├── include/ublib/ubnext.h, common.h
│   ├── ubnext.cu
│   └── bindings.cpp
└── tests/
```

### Files to Modify in TE (after ublib exists)

| File | Change |
|------|--------|
| `pytorch/cpp_extensions/symm_allocator.py` | Thin wrapper: `from ublib import *` |
| `pytorch/module/linear.py` | Update imports (lines 57-59) |
| `pytorch/module/layernorm_linear.py` | Update imports |
| `pytorch/module/layernorm_mlp.py` | Update imports |
| `common/ubnext.cu` | Delete (moved to ublib) |
| `common/include/transformer_engine/ubnext.h` | Delete |
| `common/util/pybind_helper.h` | Remove lines 143-196 |
| `pyproject.toml` | Add `ublib>=0.1.0` dependency |

### Verification

1. Unit tests: Allocator, SymmTensor, Transport
2. Multi-GPU: AllReduce correctness vs `torch.distributed.all_reduce`
3. TE integration: Existing test suite passes unchanged
4. Performance: Latency/throughput identical (same kernels)

---

## Sources

- [PyTorch Symmetric Memory docs](https://docs.pytorch.org/docs/stable/symmetric_memory.html)
- [PyTorch SymmetricMemory blog post](https://dev-discuss.pytorch.org/t/pytorch-symmetricmemory-harnessing-nvlink-programmability-with-ease/2798)
- [NCCL Device API](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/deviceapi.html)
- [NCCL GB200 Multi-Node Tuning Guide](https://docs.nvidia.com/multi-node-nvlink-systems/multi-node-tuning-guide/nccl.html)
- [GPU-Initiated Networking for NCCL (paper)](https://arxiv.org/html/2511.15076v1)
- [NCCL v2.28.3 Release](https://github.com/NVIDIA/nccl/discussions/1869)
