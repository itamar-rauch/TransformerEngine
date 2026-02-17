# SymmTensor: Custom Tensor Subclass

## SymmTensor Creation

```mermaid
sequenceDiagram
    participant User as User Code
    participant Alloc as SymmAllocator
    participant Tensor as SymmTensor.__new__
    participant Pool as Memory Pool
    participant PyTorch as torch.Tensor

    User->>Alloc: create_tensor(shape=(1024, 512), dtype=bf16)
    Alloc->>Alloc: Calculate nbytes = 1024 * 512 * 2 = 1MB

    Alloc->>Alloc: allocate(nbytes=1MB)
    Note over Alloc: Returns (ptr, pool_tensor)

    Alloc->>Tensor: SymmTensor.__new__(pool, offset, shape, dtype, allocator)

    Tensor->>Pool: Slice pool[offset:offset+nbytes]
    Pool-->>Tensor: byte_slice (uint8 view)

    Tensor->>Tensor: byte_slice.view(dtype=bf16)
    Tensor->>Tensor: view(*shape) → reshape to (1024, 512)

    Tensor->>PyTorch: torch.Tensor._make_subclass(cls, tensor)
    PyTorch-->>Tensor: SymmTensor instance

    Tensor->>Tensor: Store metadata:<br/>_allocator, _ptr, _offset, _size

    Tensor->>Alloc: tensors.add(self)
    Tensor->>Alloc: allocated_change(ptr, +1) [increment refcount]

    Tensor-->>User: Return SymmTensor
```

## SymmTensor Memory Layout

```mermaid
graph TB
    subgraph "Memory Pool (uint8)"
        A[Offset 0]
        B[Offset 1000]
        C["Offset 2000<br/>(tensor start)"]
        D[Offset 3000]
        E["Offset 3048576<br/>(tensor end)"]
        F[Offset 4000000]
    end

    subgraph "SymmTensor View"
        G["Shape: (1024, 512)<br/>Dtype: bfloat16<br/>Bytes: 1,048,576"]
        H["Data ptr: pool_ptr + 2000<br/>Offset: 2000<br/>Size: 1,048,576 bytes"]
    end

    C --> G
    C --> H
    E -.-> G

    style C fill:#e1ffe1
    style E fill:#e1ffe1
    style G fill:#fff4e1
```

## SymmTensor Attributes

```mermaid
classDiagram
    class SymmTensor {
        +torch.Tensor data
        +SymmAllocator _allocator
        +int _ptr
        +int _offset
        +int _size
        +__new__() SymmTensor
        +__del__() void
        +view(*shape) SymmTensor
    }

    class TorchTensor {
        +shape
        +dtype
        +device
        +data_ptr()
        +numel()
        +element_size()
    }

    SymmTensor --|> TorchTensor : inherits
    SymmTensor --> SymmAllocator : references
```

## View Operation

```mermaid
flowchart TD
    Start([tensor.view -1, 2048])
    Start --> GetOriginal[Get original shape/numel]

    GetOriginal --> CheckInfer{Contains -1?}

    CheckInfer -->|No| ValidateSize[Validate numel matches]
    CheckInfer -->|Yes| FindInfer[Find -1 position]

    FindInfer --> CalcKnown[Calculate known_size<br/>from other dimensions]
    CalcKnown --> InferDim[inferred_dim = numel / known_size]
    InferDim --> ReplaceInfer[Replace -1 with inferred_dim]

    ReplaceInfer --> ValidateSize
    ValidateSize --> CheckValid{Valid?}

    CheckValid -->|No| Error([Raise RuntimeError])
    CheckValid -->|Yes| CreateNew[Create new SymmTensor]

    CreateNew --> SameBackingMemory[Same pool, same offset<br/>New shape]
    SameBackingMemory --> Return([Return new SymmTensor])

    style Start fill:#e1ffe1
    style Return fill:#e1ffe1
    style Error fill:#ffe1e1
    style CheckInfer fill:#fff4e1
    style CheckValid fill:#fff4e1
```

## Example: View Operation

```mermaid
graph LR
    subgraph "Original Tensor"
        A["Shape: 1024, 512<br/>Offset: 2000<br/>Size: 1,048,576 bytes"]
    end

    subgraph "After view -1, 2048"
        B["Shape: 256, 2048<br/>Offset: 2000 (same!)<br/>Size: 1,048,576 bytes (same!)"]
    end

    subgraph "Backing Memory"
        C[Pool memory at offset 2000<br/>Still the same bytes]
    end

    A --> B
    A -.-> C
    B -.-> C

    style A fill:#e1f5ff
    style B fill:#fff4e1
    style C fill:#ffe1e1
```

**Key insight**: `view()` creates a new `SymmTensor` with different shape but **same backing memory**!

## SymmTensor Lifecycle

```mermaid
stateDiagram-v2
    [*] --> Requested: User calls create_tensor()
    Requested --> Allocated: Allocator finds free segment
    Allocated --> Active: SymmTensor created, refcount=1

    Active --> Referenced: Another view created
    Referenced --> Active: View deleted, refcount--

    Active --> Freed: Last reference deleted (refcount=0)
    Freed --> [*]: Memory returned to freelist

    Active --> Active: Used in operations
    Referenced --> Referenced: Multiple views exist

    note right of Active
        Tensor is usable for:
        - Read/write operations
        - Communication (allreduce, etc.)
        - Creating views
    end note

    note right of Freed
        Memory segment:
        - Added to freelist
        - Merged with adjacent free segments
        - Available for new allocations
    end note
```

## Reference Counting

```mermaid
sequenceDiagram
    participant User
    participant Tensor1 as SymmTensor (original)
    participant Tensor2 as SymmTensor (view)
    participant Alloc as SymmAllocator

    User->>Alloc: create_tensor(shape)
    Alloc->>Tensor1: SymmTensor.__new__()
    Tensor1->>Alloc: allocated_change(ptr, +1)
    Note over Alloc: refcount = 1

    User->>Tensor1: view(new_shape)
    Tensor1->>Tensor2: SymmTensor.__new__()
    Tensor2->>Alloc: allocated_change(ptr, +1)
    Note over Alloc: refcount = 2

    User->>Tensor1: del tensor1
    Tensor1->>Alloc: free(ptr) → allocated_change(ptr, -1)
    Note over Alloc: refcount = 1<br/>Memory NOT freed

    User->>Tensor2: del tensor2
    Tensor2->>Alloc: free(ptr) → allocated_change(ptr, -1)
    Note over Alloc: refcount = 0<br/>Memory returned to freelist

    Alloc->>Alloc: Add to freelist<br/>Merge adjacent segments
```

## Why SymmTensor is Important

```mermaid
graph TB
    subgraph "Regular torch.Tensor"
        A[Regular Memory]
        B[Each GPU has<br/>separate copy]
        C[Requires explicit<br/>communication]
    end

    subgraph "SymmTensor"
        D[Symmetric Memory]
        E[All GPUs can<br/>access same memory]
        F[Direct GPU-to-GPU<br/>reads/writes]
    end

    subgraph "Benefits"
        G[Zero-copy communication]
        H[Hardware multicast support]
        I[Lock-free synchronization]
        J[Lower latency]
    end

    D --> E
    E --> F
    F --> G
    F --> H
    F --> I
    G --> J
    H --> J
    I --> J

    style D fill:#e1ffe1
    style F fill:#e1ffe1
    style J fill:#ffe1e1
```

## Key Takeaways

1. **SymmTensor is a view into a pre-allocated symmetric memory pool**
   - No actual allocation happens during tensor creation
   - Just carves out a slice of the pool

2. **Reference counting prevents premature deallocation**
   - Multiple views can exist of the same memory
   - Memory is only freed when refcount reaches 0

3. **View operations are cheap**
   - No memory copy
   - Just creates a new SymmTensor with different shape metadata

4. **Symmetric memory enables fast communication**
   - GPUs can directly read/write each other's memory
   - No CPU involvement needed
   - Hardware acceleration via multicast
