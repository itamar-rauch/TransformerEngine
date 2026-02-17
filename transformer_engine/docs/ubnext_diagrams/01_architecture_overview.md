# UBNext Architecture Overview

## High-Level Component Stack

```mermaid
graph TB
    subgraph "User Code"
        A[PyTorch Model<br/>Transformer Layers]
    end

    subgraph "Python API Layer"
        B[SymmAllocator]
        C[SymmTensor]
        D[Communication Functions<br/>allreduce/allgather/alltoall]
    end

    subgraph "Memory Management"
        E[PyTorch Symmetric Memory<br/>torch.distributed._symmetric_memory]
        F[Memory Pool<br/>Graph/Non-Graph Pools]
        G[Free List Management]
    end

    subgraph "C++/CUDA Interface"
        H[PyBind11 Bindings<br/>pybind_helper.h]
        I[C API Functions<br/>ubnext.h]
    end

    subgraph "CUDA Kernels"
        J[Multicast Kernels<br/>userbuffers_fp16_sum_inplace_gpu_mc]
        K[Unicast Kernels<br/>userbuffers_fp16_sum_inplace_gpu_uc]
        L[Lamport Kernels<br/>userbuffers_fp16_sum_inplace_gpu_mc_lamport]
    end

    subgraph "Hardware"
        M[Hopper GPU<br/>H100/H200]
        N[NVLink/NVSwitch]
        O[CUDA Multicast<br/>Hardware Support]
    end

    A --> B
    A --> C
    A --> D
    B --> C
    D --> B
    B --> E
    B --> F
    F --> G
    D --> H
    H --> I
    I --> J
    I --> K
    I --> L
    J --> M
    K --> M
    L --> M
    M --> N
    M --> O

    style A fill:#e1f5ff
    style B fill:#fff4e1
    style C fill:#fff4e1
    style D fill:#fff4e1
    style E fill:#f0f0f0
    style I fill:#ffe1e1
    style J fill:#ffe1e1
    style K fill:#ffe1e1
    style L fill:#ffe1e1
    style M fill:#e1ffe1
```

## Key Components

### 1. **SymmAllocator** (`symm_allocator.py`)
- Manages a pre-allocated symmetric memory pool
- Tracks allocated and free segments
- Separate pools for CUDA graph mode vs. non-graph mode
- Provides tensor allocation interface

### 2. **SymmTensor** (`symm_allocator.py`)
- Custom `torch.Tensor` subclass
- Backed by symmetric memory from the allocator
- Automatic memory recycling via `__del__`
- Reference counting for shared memory

### 3. **Communication Primitives**
- **AllReduce**: Sum reduction across all ranks
- **AllGather**: Gather data from all ranks
- **AllToAll**: Scatter-gather across ranks

### 4. **CUDA Kernels** (`ubnext.cu`)
- **Multicast (MC)**: Uses CUDA multicast for efficient multi-GPU communication
- **Unicast (UC)**: Fallback for when multicast isn't available
- **Lamport**: Lock-free synchronization using Lamport timestamps

### 5. **PyTorch Symmetric Memory**
- Provides distributed shared memory primitives
- Handles memory registration and pointer exchange
- Manages multicast pointers

## Data Flow

```mermaid
sequenceDiagram
    participant User as User Code
    participant Alloc as SymmAllocator
    participant Tensor as SymmTensor
    participant PyMem as PyTorch Symm Memory
    participant CUDA as CUDA Kernels
    participant GPU as GPU Hardware

    User->>Alloc: ubsymm_get_sym_tensor(shape, dtype)
    Alloc->>PyMem: symm_mem.empty() [first time only]
    PyMem->>GPU: Allocate symmetric memory
    PyMem-->>Alloc: Return memory pool

    Alloc->>Alloc: allocate(nbytes)
    Alloc->>Tensor: SymmTensor.__new__()
    Tensor-->>User: Return tensor

    User->>User: ubsymm_allreduce(tensor)
    User->>CUDA: ubnext_allreduce_2shot_mc(...)
    CUDA->>GPU: Launch kernel
    GPU->>GPU: Multicast read/write
    GPU->>GPU: Atomic synchronization
    GPU-->>CUDA: Complete
    CUDA-->>User: Return result

    User->>Tensor: del tensor
    Tensor->>Alloc: free(ptr)
    Alloc->>Alloc: Update free list
```

## Memory Pool Layout

```mermaid
graph LR
    subgraph "Symmetric Memory Pool"
        A[Reg0: Flags<br/>1024 bytes]
        B[Graph Pool<br/>90% of total<br/>CUDA Graph Mode]
        C[Non-Graph Pool<br/>10% of total<br/>Normal Execution]
    end

    subgraph "Reg0 Structure"
        D[UC Pointers<br/>ranks * 8 bytes]
        E[MC Pointer<br/>1 ptr]
        F[Flags<br/>~10 int32]
    end

    A --> D
    A --> E
    A --> F

    style A fill:#ffe1e1
    style B fill:#e1f5ff
    style C fill:#fff4e1
```

## Why Symmetric Memory?

Traditional GPU communication requires:
1. Copy data to host
2. Send via network/IPC
3. Copy from host to GPU

**Symmetric memory allows:**
- Direct GPU-to-GPU reads/writes
- Zero-copy communication
- Hardware acceleration via multicast
- Lock-free synchronization

This is what enables UBNext's performance on Hopper GPUs!
