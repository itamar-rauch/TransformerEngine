# UBNext Architecture Documentation

This directory contains comprehensive Mermaid diagrams explaining how UBNext (the modern userbuffers implementation) works in TransformerEngine.

## Overview

**UBNext** is a high-performance GPU communication library that enables:
- Zero-copy GPU-to-GPU communication using PyTorch symmetric memory
- Hardware-accelerated multicast operations on NVIDIA Hopper GPUs
- Lock-free synchronization using Lamport timestamps
- Fused operations (AllReduce + LayerNorm + Residual connections)

## Documentation Structure

### 1. [Architecture Overview](01_architecture_overview.md)
**Start here!** Provides a high-level view of UBNext's architecture.

**Topics covered:**
- Component stack (Python → C++ → CUDA → Hardware)
- Key components (SymmAllocator, SymmTensor, CUDA Kernels)
- Data flow from user code to GPU
- Memory pool layout
- Why symmetric memory is important

**Best for:** Understanding the big picture before diving into details.

---

### 2. [Memory Allocation](02_memory_allocation.md)
Deep dive into how `SymmAllocator` manages the symmetric memory pool.

**Topics covered:**
- Allocator initialization with PyTorch symmetric memory
- Memory pool structure (REG0, Graph pool, Non-graph pool)
- Allocation algorithm (first-fit with refcounting)
- Deallocation and free list management
- Fragmentation prevention via segment merging
- Graph vs Non-graph pool split

**Best for:** Understanding memory management and pool design.

---

### 3. [SymmTensor Lifecycle](03_symm_tensor.md)
Explains the custom `SymmTensor` class and how it works.

**Topics covered:**
- SymmTensor creation process
- Memory layout (view into pre-allocated pool)
- View operations (reshaping without copying)
- Reference counting for shared memory
- Lifecycle from creation to destruction
- Why SymmTensor enables fast communication

**Best for:** Understanding how tensors are backed by symmetric memory.

---

### 4. [AllReduce Operation](04_allreduce_flow.md)
Comprehensive guide to the AllReduce communication primitive.

**Topics covered:**
- AllReduce decision tree (size-based algorithm selection)
- 2-shot algorithm (Reduce-Scatter + AllGather)
- Multicast (MC) vs Unicast (UC) implementations
- Fused LayerNorm integration
- Kernel synchronization phases
- Token splitting for hidden dimension
- Residual connection modes
- Performance optimizations

**Best for:** Understanding the most complex and important operation.

---

### 5. [Lamport Synchronization](05_lamport_synchronization.md)
Explains the lock-free synchronization technique for small tensors.

**Topics covered:**
- Traditional barrier vs Lamport synchronization
- Poisoning strategy (0xFFFAFFFA marker)
- Speculative allocation for next iteration
- Memory layout and polling pattern
- Code walkthrough (Python and CUDA)
- Why Lamport is better for small tensors
- Tradeoffs and when to use

**Best for:** Understanding advanced synchronization techniques.

---

### 6. [Python to CUDA Call Stack](06_python_to_cuda_stack.md)
Complete call stack from user code to GPU execution.

**Topics covered:**
- Full stack visualization (7 layers)
- Detailed call sequence with numbering
- Data structure transformations (Tensor → PyCapsule → void*)
- Pointer calculations (UC vs MC addresses)
- CUDA kernel launch configuration
- Kernel execution model (grid, blocks, warps, threads)
- Memory access patterns
- Environment variable configuration

**Best for:** Understanding how everything connects end-to-end.

---

### 7. [Other Communication Operations](07_other_operations.md)
Covers AllGather and AllToAll operations.

**Topics covered:**
- AllGather: collecting data from all ranks
- AllToAll: personalized exchange between ranks
- Use cases (Tensor Parallelism, Sequence Parallelism)
- Implementation details and memory layouts
- Comparison with AllReduce
- Performance characteristics
- Python API examples
- Synchronization flag allocation

**Best for:** Understanding the full communication API beyond AllReduce.

---

## Quick Reference

### Key Files in Codebase

| File | Location | Description |
|------|----------|-------------|
| `symm_allocator.py` | `pytorch/cpp_extensions/` | Python API, SymmAllocator, SymmTensor |
| `ubnext.h` | `common/include/transformer_engine/` | C API declarations |
| `ubnext.cu` | `common/` | CUDA kernel implementations |
| `pybind_helper.h` | `common/util/` | PyBind11 bindings (lines 143-196) |

### Key Concepts

**Symmetric Memory**: GPU memory that is accessible by all GPUs in a group, enabling direct GPU-to-GPU reads/writes.

**Multicast (MC)**: Hardware-accelerated broadcast mechanism on Hopper GPUs that reduces memory traffic.

**Unicast (UC)**: Traditional peer-to-peer memory access without hardware acceleration.

**Lamport Synchronization**: Lock-free coordination using "poisoned" memory locations as markers.

**2-Shot Algorithm**: Two-phase communication: Reduce-Scatter followed by AllGather.

**REG0**: First 1KB of symmetric memory pool used for control flags and UC pointers.

**Graph Pool**: 90% of symmetric memory reserved for CUDA graph mode (fixed addresses).

**Non-Graph Pool**: 10% of symmetric memory for dynamic allocations during normal execution.

### Communication Operations

| Operation | Input → Output | Primary Use |
|-----------|----------------|-------------|
| **AllReduce** | N → N | Sum gradients across GPUs |
| **AllGather** | N → N×ranks | Collect sharded tensor |
| **AllToAll** | N → N | TP ↔ SP conversion |

### Environment Variables

```bash
# Total symmetric memory pool size (MB)
export NVTE_UB_SYMM_POOL_SIZE=10240

# Fraction for CUDA graph mode (0.0-1.0)
export NVTE_UBNEXT_GRAPH_POOL_SHARE=0.9

# Enable debug prints
export NVTE_UBNEXT_DEBUG=1

# Bypass UBNext (for debugging)
export NVTE_UBNEXT_DUMMY=1

# Use old UB backend instead
export NVTE_USE_UB_FOR_UBNEXT=1
```

## Reading Order

### For First-Time Readers:
1. **Architecture Overview** - Get the big picture
2. **Memory Allocation** - Understand the foundation
3. **SymmTensor Lifecycle** - Learn how tensors work
4. **AllReduce Flow** - See the main operation
5. **Python to CUDA Stack** - Understand the full flow

### For Performance Optimization:
1. **AllReduce Flow** - Understand operation costs
2. **Lamport Synchronization** - Learn about small tensor optimization
3. **Memory Allocation** - Tune pool sizes
4. **Other Operations** - Consider operation-specific optimizations

### For Library Extraction:
1. **Architecture Overview** - Identify components
2. **Python to CUDA Stack** - Understand dependencies
3. **Memory Allocation** - Core allocator logic
4. **All operation docs** - Complete API surface

## Code Navigation Tips

### Finding Definitions

**SymmAllocator class:**
```bash
# In transformer_engine/pytorch/cpp_extensions/symm_allocator.py
grep -n "class SymmAllocator" symm_allocator.py
```

**CUDA kernels:**
```bash
# In transformer_engine/common/ubnext.cu
grep -n "__global__" ubnext.cu
```

**PyBind11 bindings:**
```bash
# In transformer_engine/common/util/pybind_helper.h
grep -n "ubnext_allreduce" pybind_helper.h
```

### Tracing a Call

To trace `ubsymm_allreduce(tensor)`:

1. **Python entry**: `symm_allocator.py:ubsymm_allreduce()`
2. **Algorithm selection**: `allreduce_lamport()` or `allreduce_simple()`
3. **C++ binding**: `pybind_helper.h:ubnext_allreduce_2shot_mc_lamport`
4. **C implementation**: `ubnext.cu:ubnext_allreduce_2shot_mc_lamport()`
5. **Kernel launch**: `cudaLaunchKernelExC(...)`
6. **Kernel execution**: `userbuffers_fp16_sum_inplace_gpu_mc_lamport<<<...>>>()`

## Diagrams Format

All diagrams are written in **Mermaid**, which can be viewed:
- **GitHub**: Renders natively in markdown files
- **VSCode**: Use "Markdown Preview Mermaid Support" extension
- **Online**: Copy-paste to https://mermaid.live

## Contributing

To add new diagrams:
1. Create a new `.md` file with descriptive name
2. Follow the existing structure (sections with headers)
3. Use Mermaid for visualizations
4. Add entry to this README
5. Include code examples where relevant

## Questions?

These diagrams were created to aid in extracting UBNext into a standalone library (`ublib`).

For questions about:
- **Architecture**: See Architecture Overview
- **Implementation**: See Python to CUDA Stack
- **Performance**: See AllReduce Flow and Lamport Synchronization
- **API**: See Other Operations

## What's Next?

Now that you understand how UBNext works, the next step is designing the extraction into `ublib`. Key considerations:

1. **API Design**: Keep SymmAllocator + SymmTensor structure?
2. **Dependencies**: Only needs PyTorch (torch.distributed._symmetric_memory)
3. **Build System**: CMake for CUDA compilation, setuptools for Python
4. **Distribution**: PyPI package with pre-built wheels
5. **Testing**: Unit tests for each operation, integration tests

See `ublib_design.md` in the parent directory for the extraction plan!
