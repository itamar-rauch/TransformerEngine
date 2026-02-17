# Complete Call Stack: Python → CUDA

## Full Stack Visualization

```mermaid
graph TB
    subgraph "Layer 1: User Code"
        A[User calls<br/>ubsymm_allreduce tensor]
    end

    subgraph "Layer 2: Python API symm_allocator.py"
        B[ubsymm_allreduce]
        C[SymmAllocator.allreduce_lamport]
        D[to_capsule<br/>Convert pointers to PyCapsule]
    end

    subgraph "Layer 3: PyBind11 Bindings pybind_helper.h"
        E[Python callable:<br/>ubnext_allreduce_2shot_mc_lamport]
        F[Lambda wrapper:<br/>Extract arguments]
        G[Get current CUDA stream:<br/>at::cuda::getCurrentCUDAStream]
    end

    subgraph "Layer 4: C API ubnext.h"
        H[extern C function:<br/>ubnext_allreduce_2shot_mc_lamport]
    end

    subgraph "Layer 5: C++ Implementation ubnext.cu"
        I[split_tokens macro<br/>Calculate thread/block layout]
        J[SETUP_LAUNCH_CONFIG macro<br/>Configure kernel launch]
        K[cudaLaunchKernelExC<br/>Launch with attributes]
    end

    subgraph "Layer 6: CUDA Kernel ubnext.cu"
        L[__global__ void<br/>userbuffers_fp16_sum_inplace_gpu_mc_lamport]
        M[Grid synchronization]
        N[Multicast load: MULTIMEM_LD]
        O[Reduction computation]
        P[LayerNorm optional]
        Q[Multicast store: MULTIMEM_ST]
        R[Lamport polling]
    end

    subgraph "Layer 7: Hardware"
        S[Hopper GPU SMs]
        T[Multicast Hardware]
        U[Shared Memory]
        V[Atomic Units]
    end

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
    I --> J
    J --> K
    K --> L
    L --> M
    M --> N
    N --> O
    O --> P
    P --> Q
    Q --> R
    R --> S
    S --> T
    S --> U
    S --> V

    style A fill:#e1f5ff
    style B fill:#e1f5ff
    style E fill:#fff4e1
    style H fill:#ffe1e1
    style L fill:#ffe1e1
    style S fill:#e1ffe1
```

## Detailed Call Sequence

```mermaid
sequenceDiagram
    autonumber

    participant User as User Code
    participant PyAPI as ubsymm_allreduce<br/>(symm_allocator.py)
    participant Alloc as SymmAllocator<br/>(symm_allocator.py)
    participant Capsule as to_capsule<br/>(symm_allocator.py)
    participant PyBind as PyBind11 Lambda<br/>(pybind_helper.h)
    participant CFunc as C API<br/>(ubnext.cu)
    participant Kernel as CUDA Kernel<br/>(ubnext.cu)
    participant GPU as GPU Hardware

    User->>PyAPI: ubsymm_allreduce(tensor, gamma, eps)
    PyAPI->>PyAPI: Determine mode & select algorithm

    alt Large tensor or fallback
        PyAPI->>Alloc: allreduce_simple(tensor, ...)
    else Small tensor with multicast
        PyAPI->>Alloc: allreduce_lamport(tensor, ...)
    end

    Alloc->>Alloc: Allocate output tensor
    Alloc->>Alloc: Allocate next_poisoned tensor

    Alloc->>Alloc: Calculate offsets and pointers:<br/>- mc_ptr_in = mc0_ptr + offset_in<br/>- mc_ptr_out = mc0_ptr + offset_out

    Alloc->>Capsule: to_capsule(internal_pool.data_ptr())
    Alloc->>Capsule: to_capsule(mc0_ptr)
    Alloc->>Capsule: to_capsule(tensor_out.data_ptr())
    Alloc->>Capsule: to_capsule(mc_ptr_in)
    Alloc->>Capsule: to_capsule(mc_ptr_out)
    Alloc->>Capsule: to_capsule(nextpoisoned.data_ptr())

    Note over Alloc,Capsule: Convert raw pointers to PyCapsules<br/>for safe Python→C++ passing

    Alloc->>PyBind: ubnext_allreduce_2shot_mc_lamport(<br/>ranks, myrank, uc0ptr, mc0ptr,<br/>ucptr_out, mcptr_in, mcptr_out, clear_ptr,<br/>bytes, poisoned, residual_in, residual_out,<br/>fuse_layernorm, gamma, eps, hidden_size,<br/>smlimit, cgasize, nchunk, multi_kernel)

    PyBind->>PyBind: Extract C++ pointers from PyCapsules
    PyBind->>PyBind: Get current CUDA stream:<br/>at::cuda::getCurrentCUDAStream()

    PyBind->>CFunc: ubnext_allreduce_2shot_mc_lamport(<br/>...all args..., stream)

    CFunc->>CFunc: split_tokens(64):<br/>- Calculate elements per rank<br/>- Determine thread count<br/>- Determine SM count

    CFunc->>CFunc: SETUP_LAUNCH_CONFIG:<br/>- Configure grid/block dims<br/>- Set cluster dimensions (CGA)<br/>- Enable cooperative launch<br/>- Enable programmatic stream serialization

    CFunc->>CFunc: Prepare kernel arguments:<br/>- Calculate byte offsets<br/>- Package into void* array

    CFunc->>Kernel: cudaLaunchKernelExC(&cfg,<br/>userbuffers_fp16_sum_inplace_gpu_mc_lamport,<br/>kernelArgs)

    Note over Kernel,GPU: Kernel executes on GPU

    Kernel->>GPU: cudaGridDependencySynchronize()
    Kernel->>GPU: Increment RS barrier (ATOMIC_MCINC)
    Kernel->>GPU: Wait for all ranks at RS barrier

    Kernel->>GPU: Multicast load (MULTIMEM_LD)
    GPU-->>Kernel: Data from all ranks

    Kernel->>Kernel: Perform reduction (sum)
    Kernel->>Kernel: Add residual (if provided)

    alt fuse_layernorm
        Kernel->>Kernel: Calculate variance (block reduce)
        Kernel->>Kernel: Apply normalization
    end

    Kernel->>GPU: Multicast store (MULTIMEM_ST)

    Note over Kernel,GPU: Lamport synchronization phase

    Kernel->>GPU: Poll own output location
    loop While poisoned
        GPU-->>Kernel: Read last word
        Kernel->>Kernel: Check if != 0xFFFAFFFA
    end

    Kernel->>GPU: Poison next_poisoned tensor

    Kernel-->>CFunc: Kernel complete
    CFunc-->>PyBind: Return
    PyBind-->>Alloc: Return
    Alloc-->>PyAPI: Return output tensor
    PyAPI-->>User: Return SymmTensor
```

## Data Structure Transformations

```mermaid
graph LR
    subgraph "Python Layer"
        A[SymmTensor<br/>tensor.data_ptr = 0x7f8e12345000]
        B[int pointer value]
    end

    subgraph "PyCapsule Layer"
    C[PyCapsule<br/>Opaque Python object<br/>containing pointer]
    end

    subgraph "C++ Layer"
        D[void*<br/>0x7f8e12345000]
        E[uint4*<br/>Typed pointer]
    end

    subgraph "CUDA Kernel"
        F[uint4* in device memory]
        G[uint4 registers]
        H[xhalf* bfloat16]
    end

    A --> B
    B -->|to_capsule| C
    C -->|PyBind11 extract| D
    D -->|Cast| E
    E -->|Kernel param| F
    F -->|Load| G
    G -->|Reinterpret| H

    style C fill:#fff4e1
    style E fill:#ffe1e1
    style G fill:#e1ffe1
```

## Pointer Calculation Example

```mermaid
flowchart TD
    Start[SymmTensor created<br/>shape: 1024x2048, dtype: bf16]

    Start --> Alloc[Allocated at offset: 4096<br/>in symmetric pool]

    Alloc --> UCPtr[UC pointer uc_ptr:<br/>internal_pool.data_ptr = 0x700000000000]

    UCPtr --> MCPtr[MC pointer mc0_ptr:<br/>hdl0.multicast_ptr = 0x800000000000]

    MCPtr --> TensorUC[tensor.data_ptr = uc_ptr + offset<br/>= 0x700000000000 + 4096<br/>= 0x700000001000]

    TensorUC --> TensorMC[mc_ptr_in = mc0_ptr + offset<br/>= 0x800000000000 + 4096<br/>= 0x800000001000]

    TensorMC --> Kernel[Kernel receives:<br/>- uc0ptr: 0x700000000000<br/>- mc0ptr: 0x800000000000<br/>- mcptr_in: 0x800000001000<br/>- mcptr_out: 0x800000001000]

    style Start fill:#e1f5ff
    style TensorMC fill:#ffe1e1
    style Kernel fill:#e1ffe1
```

**Key insight**:
- **UC (unicast) pointer**: Regular GPU memory address
- **MC (multicast) pointer**: Hardware multicast address space
- Same physical memory, different addressing modes!

## CUDA Kernel Launch Configuration

```mermaid
graph TB
    subgraph "Launch Configuration cudaLaunchConfig_t"
        A[Grid Dimensions<br/>sms = 64 blocks]
        B[Block Dimensions<br/>threads = 1024]
        C[Shared Memory<br/>0 bytes]
        D[Stream<br/>Current CUDA stream]
    end

    subgraph "Launch Attributes"
        E[Cooperative Launch<br/>All blocks execute together]
        F[Cluster Dimensions<br/>CGA size for SM clustering]
        G[Programmatic Serialization<br/>Enable dependency tracking]
    end

    subgraph "Kernel Function"
        H[userbuffers_fp16_sum_inplace_gpu_mc_lamport<UNROLL>]
        I[Template parameter UNROLL:<br/>1, 2, 3, or 4 based on nlines]
    end

    A --> H
    B --> H
    C --> H
    D --> H
    E --> H
    F --> H
    G --> H
    H --> I

    style H fill:#ffe1e1
    style I fill:#ffe1e1
```

## Kernel Execution Model

```mermaid
graph TB
    subgraph "Grid: 64 Blocks"
        B0[Block 0<br/>1024 threads]
        B1[Block 1<br/>1024 threads]
        B2[Block 2<br/>1024 threads]
        Bn[Block 63<br/>1024 threads]
    end

    B0 --> W0[Warp 0<br/>32 threads]
    B0 --> W1[Warp 1<br/>32 threads]
    B0 --> W31[Warp 31<br/>32 threads]

    W0 --> T0[Thread 0]
    W0 --> T1[Thread 1]
    W0 --> T31[Thread 31]

    subgraph "Thread Work"
        T0 --> L0[Process elements:<br/>line = tid + bid*1024*UNROLL<br/>Stride: 64*1024*UNROLL]
        L0 --> Ld[MULTIMEM_LD from MC address]
        Ld --> Red[Reduction across warps]
        Red --> St[MULTIMEM_ST to MC address]
    end

    style B0 fill:#e1f5ff
    style W0 fill:#fff4e1
    style T0 fill:#ffe1e1
    style St fill:#e1ffe1
```

## Memory Access Pattern

```mermaid
graph LR
    subgraph "Rank 0 GPU"
        A0[Thread 0]
        A1[Thread 1]
        An[Thread n]
    end

    subgraph "Multicast Address Space"
        B[MC Base: 0x800000000000]
        C[Data from Rank 0]
        D[Data from Rank 1]
        E[Data from Rank N]
    end

    subgraph "Hardware Multicast Unit"
        F[Broadcast Read<br/>Returns sum of all ranks]
    end

    A0 -->|MULTIMEM_LD| F
    A1 -->|MULTIMEM_LD| F
    An -->|MULTIMEM_LD| F

    C --> F
    D --> F
    E --> F

    F -->|Aggregated Data| A0
    F -->|Aggregated Data| A1
    F -->|Aggregated Data| An

    style F fill:#e1ffe1
```

**Magic of multicast**: Single load instruction returns **sum across all ranks**!

## Environment Variables Impact

```mermaid
graph TB
    subgraph "Configuration via Environment"
        A[NVTE_UB_SYMM_POOL_SIZE<br/>Total symmetric memory pool MB]
        B[NVTE_UBNEXT_GRAPH_POOL_SHARE<br/>Fraction for CUDA graph mode]
        C[NVTE_UBNEXT_DUMMY<br/>Bypass UBNext, for debugging]
        D[NVTE_UBNEXT_DEBUG<br/>Enable debug prints]
        E[NVTE_USE_UB_FOR_UBNEXT<br/>Use old UB backend]
    end

    A --> F[SymmAllocator.__init__]
    B --> F
    C --> G[ubsymm_allreduce]
    D --> F
    E --> F

    F --> H[Pool Allocation]
    G --> I{Dummy?}

    I -->|Yes| J[Return input unchanged]
    I -->|No| K[Execute UBNext]

    style I fill:#fff4e1
    style J fill:#ffe1e1
    style K fill:#e1ffe1
```

## Summary of Layers

| Layer | File | Language | Purpose |
|-------|------|----------|---------|
| **User Code** | `model.py` | Python | Call communication ops |
| **Python API** | `symm_allocator.py` | Python | Allocator + high-level API |
| **PyBind11** | `pybind_helper.h` | C++ | Python↔C++ bridge |
| **C API** | `ubnext.h` | C | Extern C function declarations |
| **C++ Impl** | `ubnext.cu` | C++/CUDA | Launch configuration |
| **CUDA Kernel** | `ubnext.cu` | CUDA C++ | GPU computation |
| **Hardware** | - | - | Hopper multicast execution |

The stack is designed for:
- ✅ **Type safety**: PyCapsule for safe pointer passing
- ✅ **Performance**: Zero-copy, direct GPU memory access
- ✅ **Flexibility**: Template-based kernel selection
- ✅ **Portability**: C API allows other languages to integrate

This architecture makes it possible to extract UBNext as a standalone library!
