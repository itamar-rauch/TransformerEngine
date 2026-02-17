# UBLib Design Document - UBNext Edition

**Date:** 2026-02-17
**Status:** Draft v2.0
**Purpose:** Extract **UBNext** (modern userbuffers) from TransformerEngine into a standalone library

---

## ⚠️ IMPORTANT UPDATE

**Original plan focused on old userbuffers** - this has been superseded.

**We are now extracting UBNext**, the modern implementation that:
- Uses PyTorch symmetric memory (not custom IPC)
- Targets Hopper GPUs with multicast support
- Has much simpler architecture
- Lives in different files than originally documented

---

## Executive Summary

**What:** Extract **UBNext** from TE into standalone library called `ublib`

**What is UBNext?**
- Modern GPU communication library for Hopper (H100/H200)
- Uses PyTorch's `torch.distributed._symmetric_memory`
- Hardware-accelerated multicast operations
- Lock-free Lamport synchronization
- Fused operations (AllReduce + LayerNorm + Residual)

**Why Extract?**
- Make it reusable for multiple projects beyond TE
- Cleaner separation of concerns
- Independent versioning and releases
- Easier to maintain and test

**How:** Python package with CUDA extensions
- Python API: `SymmAllocator` + `SymmTensor`
- CUDA kernels: Multicast/Unicast variants
- PyBind11 bindings for Python↔C++ interface
- Leverages PyTorch's symmetric memory infrastructure

**Key Advantage:** Much simpler than old userbuffers!
- ✅ No MPI dependency
- ✅ No custom IPC sockets
- ✅ No complex bootstrapping
- ✅ PyTorch handles all distributed coordination

---

## Table of Contents

1. [UBNext Architecture Overview](#ubnext-architecture-overview)
2. [Current Implementation](#current-implementation)
3. [What We're Extracting](#what-were-extracting)
4. [Proposed Library Structure](#proposed-library-structure)
5. [API Design](#api-design)
6. [Integration with TransformerEngine](#integration-with-transformerengine)
7. [Distribution Strategy](#distribution-strategy)
8. [Migration Path](#migration-path)
9. [Open Questions](#open-questions)

---

## UBNext Architecture Overview

### High-Level Components

```
┌─────────────────────────────────────────────────────────┐
│                      User Code                          │
│              (PyTorch Model/Transformer)                │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│                  Python API Layer                       │
│  ┌──────────────────────────────────────────────────┐  │
│  │  SymmAllocator                                    │  │
│  │  - Memory pool management                         │  │
│  │  - Tensor allocation/deallocation                 │  │
│  │  - Graph vs non-graph pools                       │  │
│  └──────────────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────────────┐  │
│  │  SymmTensor (torch.Tensor subclass)              │  │
│  │  - Backed by symmetric memory                     │  │
│  │  - Reference counting                             │  │
│  │  - View operations                                │  │
│  └──────────────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────────────┐  │
│  │  Communication Functions                          │  │
│  │  - ubsymm_allreduce()                            │  │
│  │  - allgather_mc()                                │  │
│  │  - alltoall()                                    │  │
│  └──────────────────────────────────────────────────┘  │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│          PyTorch Symmetric Memory                       │
│    torch.distributed._symmetric_memory                  │
│  - symm_mem.empty() - Allocate symmetric memory         │
│  - symm_mem.rendezvous() - Exchange pointers            │
│  - Provides multicast_ptr for hardware acceleration     │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│              PyBind11 Bindings                          │
│  - to_capsule() - Convert pointers to PyCapsule         │
│  - Python-callable C++ functions                        │
│  - Automatic CUDA stream management                     │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│                  C API Layer                            │
│  extern "C" {                                           │
│    void ubnext_allreduce_2shot_mc(...)                 │
│    void ubnext_allreduce_2shot_uc(...)                 │
│    void ubnext_allreduce_2shot_mc_lamport(...)         │
│    void ubnext_allgather_mc(...)                       │
│    void ubnext_alltoall(...)                           │
│  }                                                      │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│                 CUDA Kernels                            │
│  __global__ void                                        │
│    userbuffers_fp16_sum_inplace_gpu_mc<UNROLL>(...)   │
│    userbuffers_fp16_sum_inplace_gpu_uc<RANKS>(...)    │
│    userbuffers_fp16_sum_inplace_gpu_mc_lamport<>(...)  │
│    userbuffers_ag_mc(...)                              │
│    userbuffers_a2a(...)                                │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│              Hopper GPU Hardware                        │
│  - Multicast load/store (MULTIMEM_LD/ST)               │
│  - Atomic multicast increment (ATOMIC_MCINC)           │
│  - NVLink/NVSwitch fabric                              │
│  - Cooperative Thread Arrays (CGA)                      │
└─────────────────────────────────────────────────────────┘
```

### Key Concepts

**1. Symmetric Memory**
- Memory that is accessible by all GPUs in a distributed group
- Enables direct GPU-to-GPU communication without CPU involvement
- PyTorch provides the infrastructure via `torch.distributed._symmetric_memory`

**2. Multicast (MC) vs Unicast (UC)**
- **Multicast**: Hardware-accelerated broadcast on Hopper GPUs
  - Single write reaches all GPUs simultaneously
  - Reduces memory traffic by ~N× for N GPUs
- **Unicast**: Traditional peer memory access
  - Each GPU reads/writes individually
  - Fallback when multicast unavailable

**3. Memory Pool Architecture**
- **REG0** (1KB): Control flags and UC pointer array
- **Graph Pool** (~90%): For CUDA graph mode (fixed addresses)
- **Non-Graph Pool** (~10%): For dynamic allocations

**4. Lamport Synchronization**
- Lock-free coordination using "poisoned" memory markers (0xFFFAFFFA)
- Each GPU polls its own output location
- Avoids global barrier overhead for small tensors
- Speculative allocation overlaps with computation

---

## Current Implementation

### File Locations

**Python Layer:**
```
transformer_engine/pytorch/cpp_extensions/
└── symm_allocator.py              # 681 lines
    ├── class SymmTensor             # Custom tensor subclass
    ├── class SymmAllocator          # Memory pool manager
    ├── ubsymm_request_allocator()   # Request pool size
    ├── ubsymm_get_sym_tensor()      # Allocate tensor
    ├── ubsymm_allreduce()           # AllReduce operation
    ├── ubsymm_free_residual()       # Free internal residual
    └── ubsymm_restore()             # Restore SymmTensor from ptr
```

**C++ Interface:**
```
transformer_engine/common/include/transformer_engine/
└── ubnext.h                        # 47 lines
    ├── ubnext_allreduce_2shot_mc()
    ├── ubnext_allreduce_2shot_uc()
    ├── ubnext_allreduce_2shot_mc_lamport()
    ├── ubnext_allgather_mc()
    └── ubnext_alltoall()
```

**CUDA Implementation:**
```
transformer_engine/common/
└── ubnext.cu                       # 767 lines
    ├── Multicast kernels (MC)
    ├── Unicast kernels (UC)
    ├── Lamport kernels
    ├── AllGather kernel
    └── AllToAll kernel
```

**PyBind11 Bindings:**
```
transformer_engine/common/util/
└── pybind_helper.h                 # Lines 143-196
    ├── Python wrappers for C functions
    └── Automatic CUDA stream handling
```

### Code Statistics

| Component | Lines of Code | Complexity |
|-----------|---------------|------------|
| Python API | ~680 | Medium |
| C++ Header | ~50 | Low |
| CUDA Kernels | ~770 | High |
| PyBind11 | ~55 | Low |
| **Total** | **~1,555** | **Medium** |

**Much simpler than old userbuffers!** (~5,000+ lines with MPI/IPC)

---

## What We're Extracting

### Core Components (MUST Extract)

1. **SymmAllocator** (`symm_allocator.py`)
   - Memory pool management
   - Free list algorithm
   - Graph/non-graph pool split
   - Reference counting

2. **SymmTensor** (`symm_allocator.py`)
   - Custom torch.Tensor subclass
   - View operations
   - Automatic deallocation

3. **CUDA Kernels** (`ubnext.cu`)
   - AllReduce variants (MC, UC, Lamport)
   - AllGather multicast
   - AllToAll unicast
   - Fused LayerNorm
   - Residual connection fusion

4. **C API** (`ubnext.h`)
   - Extern C function declarations
   - Simple parameter passing

5. **PyBind11 Bindings** (`pybind_helper.h` subset)
   - Python-callable wrappers
   - PyCapsule handling
   - Stream management

### Dependencies

**Required:**
- ✅ PyTorch (≥2.0) with `torch.distributed._symmetric_memory`
- ✅ CUDA Toolkit (≥12.0 for Hopper multicast)
- ✅ PyBind11 (for Python bindings)
- ✅ Python (≥3.8)

**NOT Required:**
- ❌ MPI (PyTorch handles distribution)
- ❌ Custom IPC sockets
- ❌ Complex bootstrapping logic

**Clean dependency graph!**

---

## Proposed Library Structure

```
ublib/                                # Repository root
├── pyproject.toml                    # Python packaging (PEP 517)
├── setup.py                          # Build configuration
├── CMakeLists.txt                    # CUDA compilation
├── README.md
├── LICENSE
│
├── ublib/                            # Python package
│   ├── __init__.py                   # Package entry point
│   ├── allocator.py                  # SymmAllocator (from symm_allocator.py)
│   ├── tensor.py                     # SymmTensor (from symm_allocator.py)
│   ├── ops.py                        # Communication ops (allreduce, etc.)
│   └── version.py                    # Version info
│
├── csrc/                             # C++/CUDA source
│   ├── include/
│   │   └── ublib/
│   │       ├── ubnext.h              # C API (from ubnext.h)
│   │       └── common.h              # Common definitions
│   ├── ubnext.cu                     # CUDA kernels (from ubnext.cu)
│   ├── bindings.cpp                  # PyBind11 bindings (from pybind_helper.h)
│   └── CMakeLists.txt
│
├── tests/
│   ├── test_allocator.py             # SymmAllocator tests
│   ├── test_tensor.py                # SymmTensor tests
│   ├── test_allreduce.py             # AllReduce tests
│   ├── test_allgather.py             # AllGather tests
│   └── test_alltoall.py              # AllToAll tests
│
├── examples/
│   ├── simple_allreduce.py           # Basic AllReduce example
│   ├── fused_layernorm.py            # AllReduce + LayerNorm fusion
│   └── sequence_parallel.py          # AllToAll for SP
│
└── docs/
    ├── architecture/                 # Mermaid diagrams
    ├── api_reference.md              # API documentation
    └── migration_guide.md            # TE → ublib migration
```

### Build System

**Python Package:**
```python
# setup.py
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name='ublib',
    version='0.1.0',
    packages=['ublib'],
    ext_modules=[
        CUDAExtension(
            name='ublib._C',
            sources=[
                'csrc/ubnext.cu',
                'csrc/bindings.cpp',
            ],
            include_dirs=['csrc/include'],
        )
    ],
    cmdclass={'build_ext': BuildExtension},
    install_requires=['torch>=2.0.0'],
    python_requires='>=3.8',
)
```

**CMake (for C++ users - optional):**
```cmake
# CMakeLists.txt
cmake_minimum_required(VERSION 3.18)
project(ublib CUDA CXX)

find_package(Torch REQUIRED)
find_package(CUDAToolkit REQUIRED)

add_library(ubnext SHARED csrc/ubnext.cu)
target_include_directories(ubnext PUBLIC csrc/include)
target_link_libraries(ubnext CUDA::cudart)

install(TARGETS ubnext DESTINATION lib)
install(DIRECTORY csrc/include/ublib DESTINATION include)
```

---

## API Design

### Python API

**Core Classes:**

```python
from ublib import SymmAllocator, SymmTensor, allreduce, allgather, alltoall

# Step 1: Request allocator for a process group
import torch.distributed as dist
pg = dist.new_group()  # Create process group

ublib.request_allocator(pg, shape=(1024, 2048), dtype=torch.bfloat16)

# Step 2: Get symmetric tensor
tensor = ublib.get_sym_tensor(shape=(1024, 2048), dtype=torch.bfloat16, group=pg)
# Returns: SymmTensor backed by symmetric memory

# Step 3: Perform communication
output = ublib.allreduce(
    tensor,
    gamma=layernorm_gamma,  # Optional: fuse LayerNorm
    eps=1e-5,                # Optional: LayerNorm epsilon
    smlimit=64,              # Optional: SM count limit
    cgasize=4,               # Optional: CGA cluster size
)

# Other operations
gathered = ublib.allgather(tensor)         # Returns: world_size × input
exchanged = ublib.alltoall(tensor)         # Returns: same size, redistributed
```

**Class: SymmAllocator**

```python
class SymmAllocator:
    """Manages symmetric memory pool for GPU communication."""

    def __init__(
        self,
        size_bytes: int,
        device: torch.device,
        dist_group: torch.distributed.ProcessGroup,
    ):
        """
        Initialize allocator with symmetric memory pool.

        Args:
            size_bytes: Total pool size in bytes
            device: CUDA device
            dist_group: Process group for distributed communication
        """

    def create_tensor(
        self,
        shape: torch.Size,
        dtype: torch.dtype = torch.bfloat16,
    ) -> SymmTensor:
        """
        Allocate tensor from symmetric memory pool.

        Args:
            shape: Tensor shape
            dtype: Data type (default: bfloat16)

        Returns:
            SymmTensor backed by pool memory
        """

    def allreduce(
        self,
        tensor_in: SymmTensor,
        *,
        gamma: Optional[torch.Tensor] = None,
        eps: Optional[float] = None,
        smlimit: int = 0,
        cgasize: int = 0,
    ) -> SymmTensor:
        """
        AllReduce with optional fused LayerNorm.

        Args:
            tensor_in: Input tensor
            gamma: LayerNorm weights (enables fusion)
            eps: LayerNorm epsilon
            smlimit: Maximum SM count
            cgasize: CGA cluster size

        Returns:
            Reduced tensor (may be different object with Lamport)
        """

    def allgather(
        self,
        tensor_in: torch.Tensor,
        *,
        smlimit: int = 0,
    ) -> SymmTensor:
        """Gather tensor from all ranks."""

    def alltoall(
        self,
        tensor_in: torch.Tensor,
        *,
        smlimit: int = 0,
    ) -> SymmTensor:
        """All-to-all exchange."""

    # Properties
    @property
    def pool_size(self) -> int:
        """Total pool size in bytes."""

    @property
    def graph_pool_size(self) -> int:
        """Graph mode pool size in bytes."""

    @property
    def allocated_bytes(self) -> Dict[bool, int]:
        """Allocated bytes per mode {True: graph, False: non-graph}."""

    @property
    def free_bytes(self) -> Dict[bool, int]:
        """Free bytes per mode."""
```

**Class: SymmTensor**

```python
class SymmTensor(torch.Tensor):
    """Tensor subclass backed by symmetric memory."""

    # Inherits all torch.Tensor methods
    # Additional attributes:
    _allocator: SymmAllocator
    _ptr: int          # Data pointer
    _offset: int       # Offset in pool
    _size: int         # Size in bytes

    def view(self, *shape) -> SymmTensor:
        """
        Create view with different shape (same backing memory).

        Args:
            *shape: New shape (supports -1 inference)

        Returns:
            New SymmTensor with same backing memory
        """
```

**Module-Level Functions:**

```python
def request_allocator(
    group: torch.distributed.ProcessGroup,
    shape: Optional[torch.Size] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    """
    Request allocator for process group (accumulates max size).

    Call this during model initialization before any communication.
    The allocator will be created on first get_sym_tensor() call.
    """

def get_sym_tensor(
    shape: torch.Size,
    dtype: torch.dtype,
    group: torch.distributed.ProcessGroup,
) -> SymmTensor:
    """
    Get or create symmetric tensor.

    First call creates the allocator based on accumulated requests.
    """

def allreduce(
    tensor_in: SymmTensor,
    *,
    gamma: Optional[torch.Tensor] = None,
    eps: Optional[float] = None,
    smlimit: int = 0,
    cgasize: int = 0,
) -> SymmTensor:
    """AllReduce operation (delegates to tensor's allocator)."""

def allgather(
    tensor_in: torch.Tensor,
    *,
    smlimit: int = 0,
) -> SymmTensor:
    """AllGather operation."""

def alltoall(
    tensor_in: torch.Tensor,
    *,
    smlimit: int = 0,
) -> SymmTensor:
    """AllToAll operation."""

def mem_stats() -> Dict:
    """Get memory usage statistics for all allocators."""
```

### C API (for non-Python users)

```c
// ublib/csrc/include/ublib/ubnext.h

#ifdef __cplusplus
extern "C" {
#endif

void ubnext_allreduce_2shot_mc(
    int ranks, int myrank,
    void* uc0ptr, void* mc0ptr,
    void* mcptr_in, void* mcptr_out,
    size_t bytes,
    void* residual_in, void* residual_out,
    bool fuse_layernorm,
    void* gamma, float eps,
    const int hidden_size,
    int smlimit, int cgasize,
    int nchunk, bool multi_kernel,
    cudaStream_t stream
);

void ubnext_allreduce_2shot_uc(
    int ranks, int myrank,
    void* uc0ptr,
    void* ucptr_in, void* ucptr_out,
    size_t bytes,
    void* residual_in, void* residual_out,
    bool fuse_layernorm,
    void* gamma, float eps,
    const int hidden_size,
    int smlimit, int cgasize,
    int nchunk, bool multi_kernel,
    cudaStream_t stream
);

void ubnext_allreduce_2shot_mc_lamport(
    int ranks, int myrank,
    void* uc0ptr, void* mc0ptr,
    void* ucptr_out,
    void* mcptr_in, void* mcptr_out,
    void* clear_ptr,
    size_t bytes, bool poisoned,
    void* residual_in, void* residual_out,
    bool fuse_layernorm,
    void* gamma, float eps,
    const int hidden_size,
    int smlimit, int cgasize,
    int nchunk, bool multi_kernel,
    cudaStream_t stream
);

void ubnext_allgather_mc(
    int ranks, int myrank,
    void* uc0ptr, void* mc0ptr,
    void* ptr_in, void* mcptr_out,
    size_t bytes,
    int smlimit,
    cudaStream_t stream
);

void ubnext_alltoall(
    int ranks, int myrank,
    void* uc0ptr, void* mc0ptr,
    void* ptr_in, void* ucptr_out,
    size_t bytes,
    int smlimit,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif
```

---

## Integration with TransformerEngine

### How TE Will Use UBLib

**Before (current code):**
```python
# In transformer_engine/pytorch/cpp_extensions/symm_allocator.py
from transformer_engine_torch import ubnext_allreduce_2shot_mc

class SymmAllocator:
    def allreduce_simple(self, tensor_in, ...):
        ubnext_allreduce_2shot_mc(...)  # Built into TE
```

**After (with ublib):**
```python
# TransformerEngine installs ublib as dependency
# In transformer_engine/pytorch/cpp_extensions/symm_allocator.py
from ublib import allreduce, allgather, alltoall, get_sym_tensor

# Now TE's code is simpler - just delegates to ublib!
def te_allreduce(tensor, ...):
    return allreduce(tensor, ...)
```

### TE's Dependency Configuration

**`transformer_engine/pyproject.toml`:**
```toml
[project]
name = "transformer_engine"
dependencies = [
    "torch>=2.0.0",
    "ublib>=0.1.0",  # ← Add ublib dependency
]
```

**`transformer_engine/setup.py`:**
```python
setup(
    name='transformer_engine',
    install_requires=[
        'torch>=2.0.0',
        'ublib>=0.1.0',  # ← ublib installed automatically
    ],
    # TE no longer needs to compile ubnext.cu - ublib handles it!
)
```

### Migration Steps for TE

1. **Add ublib as dependency**
   - Update `pyproject.toml` / `setup.py`

2. **Remove vendored files**
   - Delete `pytorch/cpp_extensions/symm_allocator.py` (or keep as thin wrapper)
   - Remove `common/ubnext.cu`
   - Remove `common/include/transformer_engine/ubnext.h`
   - Remove PyBind11 bindings from `pybind_helper.h`

3. **Update imports**
   ```python
   # Old
   from .cpp_extensions.symm_allocator import ubsymm_allreduce

   # New
   from ublib import allreduce as ubsymm_allreduce
   ```

4. **Test compatibility**
   - All existing TE tests should pass without modification
   - Performance should be identical (same kernels)

---

## Distribution Strategy

### PyPI Distribution (Recommended)

**Package:**
- Name: `ublib`
- Wheels for: Linux x86_64 (CUDA 12.0+)
- Requires: `torch>=2.0.0`, Hopper GPU

**Installation:**
```bash
pip install ublib
```

**Challenges:**
- Need to build wheels for different CUDA versions (12.0, 12.1, 12.2, etc.)
- PyTorch version compatibility
- Wheel size (~50-100MB with CUDA kernels)

**Solution:**
- Build multiple wheels tagged by CUDA version
- Example: `ublib-0.1.0+cu120-cp310-linux_x86_64.whl`
- Let pip select based on user's CUDA version

### Source Distribution (Fallback)

For custom builds or unsupported configurations:

```bash
# Install from source
pip install ublib --no-binary ublib

# Or from git
pip install git+https://github.com/NVIDIA/ublib.git
```

Requires:
- CUDA Toolkit installed locally
- PyTorch installed
- C++ compiler

### Docker Images (Optional)

Pre-built development images:

```dockerfile
FROM nvidia/cuda:12.2.0-devel-ubuntu22.04
RUN pip install torch ublib
# Ready to use!
```

---

## Migration Path

### Phase 1: Create UBLib Repository (Week 1-2)

**Tasks:**
1. ✅ Create GitHub repository: `NVIDIA/ublib`
2. ✅ Set up project structure
3. ✅ Copy source files:
   - `symm_allocator.py` → `ublib/allocator.py` + `ublib/tensor.py` + `ublib/ops.py`
   - `ubnext.h` → `csrc/include/ublib/ubnext.h`
   - `ubnext.cu` → `csrc/ubnext.cu`
   - PyBind11 code → `csrc/bindings.cpp`
4. ✅ Create build system (`setup.py`, `CMakeLists.txt`)
5. ✅ Add tests
6. ✅ Set up CI/CD (GitHub Actions)

**Deliverables:**
- Working `pip install .` from source
- All tests passing
- Documentation

### Phase 2: Publish to PyPI (Week 3)

**Tasks:**
1. ✅ Build wheels for CUDA 12.x
2. ✅ Test wheel installation
3. ✅ Create PyPI project
4. ✅ Upload wheels
5. ✅ Test `pip install ublib`

**Deliverables:**
- `ublib` available on PyPI
- Installation guide

### Phase 3: Update TransformerEngine (Week 4)

**Tasks:**
1. ✅ Add ublib to TE dependencies
2. ✅ Update imports in TE code
3. ✅ Remove vendored files
4. ✅ Update TE tests
5. ✅ Update TE documentation

**Deliverables:**
- TE uses external ublib
- All TE tests pass
- Performance unchanged

### Phase 4: Cleanup and Docs (Week 5)

**Tasks:**
1. ✅ Remove old code from TE
2. ✅ Update TE installation guide
3. ✅ Publish migration guide
4. ✅ Create examples
5. ✅ Blog post / announcement

**Deliverables:**
- Clean codebase
- Complete documentation
- Public announcement

---

## Open Questions

### Technical Questions

1. **Version pinning:**
   - Should TE pin to exact ublib version? Or allow range?
   - **Recommendation**: Allow range (e.g., `ublib>=0.1.0,<0.2.0`)

2. **CUDA version compatibility:**
   - How to handle different CUDA versions?
   - **Recommendation**: Separate wheels per CUDA version (like PyTorch does)

3. **PyTorch version compatibility:**
   - Minimum PyTorch version?
   - **Recommendation**: PyTorch ≥2.0 (when symmetric_memory was added)

4. **API stability:**
   - Can we guarantee API won't break in 0.x releases?
   - **Recommendation**: Follow semantic versioning, allow breaking changes until 1.0

5. **Performance:**
   - Any overhead from extraction?
   - **Answer**: No - same kernels, same code, just different package

### Process Questions

1. **Repository:**
   - Where to host? `NVIDIA/ublib` or separate org?
   - **Recommendation**: `NVIDIA/ublib` (official NVIDIA project)

2. **Licensing:**
   - Same license as TE (Apache 2.0)?
   - **Recommendation**: Yes, Apache 2.0

3. **Maintenance:**
   - Who maintains ublib after extraction?
   - **Recommendation**: Joint ownership (TE team + others who use it)

4. **Testing:**
   - How to test without TE?
   - **Recommendation**: Standalone tests + integration tests in TE

5. **Release cadence:**
   - Independent releases or tied to TE?
   - **Recommendation**: Independent releases (that's the point!)

---

## Summary

### What Makes This Extraction Easy

1. **Clean separation**: UBNext is already well-isolated in TE
2. **Few dependencies**: Only PyTorch (no MPI, no IPC)
3. **Small codebase**: ~1,500 lines total
4. **Clear API**: SymmAllocator + SymmTensor + comm ops
5. **No breaking changes**: TE can use ublib as drop-in replacement

### Key Advantages Over Old Userbuffers

| Aspect | Old Userbuffers | UBNext/UBLib |
|--------|----------------|--------------|
| **Code Size** | ~5,000+ lines | ~1,500 lines |
| **Dependencies** | MPI, custom IPC | PyTorch only |
| **Hardware** | All GPUs | Hopper+ (multicast) |
| **Bootstrap** | Complex (sockets) | Simple (PyTorch) |
| **API** | C-style | Pythonic |
| **Distribution** | Part of TE | Standalone package |

### Timeline

- **Week 1-2**: Create ublib, port code, tests
- **Week 3**: Publish to PyPI
- **Week 4**: Update TE to use ublib
- **Week 5**: Cleanup and docs

**Total: 5 weeks** (conservative estimate)

### Success Criteria

- ✅ ublib installable via `pip install ublib`
- ✅ TE uses external ublib (no vendored code)
- ✅ All TE tests pass with ublib
- ✅ Performance identical to current implementation
- ✅ Other projects can use ublib independently

---

## Next Steps

1. **Review this design** with TE team and stakeholders
2. **Create prototype** ublib repository
3. **Build proof-of-concept** PyPI package
4. **Test integration** with TE
5. **Proceed with full extraction**

---

## References

- **Mermaid diagrams**: See `transformer_engine/docs/ubnext_diagrams/`
- **Current implementation**:
  - `transformer_engine/pytorch/cpp_extensions/symm_allocator.py`
  - `transformer_engine/common/ubnext.cu`
  - `transformer_engine/common/include/transformer_engine/ubnext.h`
- **PyTorch symmetric memory**: `torch.distributed._symmetric_memory`

---

**Document Version:** 2.0 (UBNext Edition)
**Last Updated:** 2026-02-17
**Authors:** Design based on UBNext analysis and TE team consultation
