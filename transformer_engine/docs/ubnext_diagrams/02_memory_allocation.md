# Memory Allocation in SymmAllocator

## Allocator Initialization

```mermaid
sequenceDiagram
    participant User as User Code
    participant Helper as ubsymm_get_sym_tensor
    participant Alloc as SymmAllocator
    participant PyTorch as torch.distributed._symmetric_memory
    participant GPU as GPU Memory

    User->>Helper: Request tensor allocation
    Helper->>Helper: Check _allocator_map[dist_group]

    alt First allocation for this group
        Helper->>Alloc: SymmAllocator.__init__(size, device, group)
        Alloc->>PyTorch: symm_mem.empty(pool_size)
        PyTorch->>GPU: cudaMalloc + register with peers
        GPU-->>PyTorch: Memory allocated
        PyTorch->>PyTorch: symm_mem.rendezvous(tensor, group)
        PyTorch-->>Alloc: hdl0 (with buffer_ptrs, multicast_ptr)

        Alloc->>Alloc: Store UC pointers at pool[0:world_size*8]
        Alloc->>Alloc: Initialize free lists
        Note over Alloc: Graph pool: [reg0_size, graph_pool_size]<br/>Non-graph pool: [graph_pool_size, pool_size]

        Alloc->>PyTorch: barrier(group)
        Helper->>Helper: Store allocator in _allocator_map
    end

    Helper->>Alloc: create_tensor(shape, dtype)
    Alloc-->>Helper: SymmTensor
    Helper-->>User: Return tensor
```

## Memory Pool Structure

```mermaid
graph TB
    subgraph "Symmetric Memory Pool Layout"
        A["Offset 0<br/>REG0 (1024 bytes)"]
        B["Offset 1024<br/>Graph Pool Start"]
        C["...<br/>Graph Pool<br/>~90% of total"]
        D["Graph Pool End<br/>Non-Graph Pool Start"]
        E["...<br/>Non-Graph Pool<br/>~10% of total"]
        F["Pool End"]
    end

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F

    subgraph "REG0 Contents (per rank)"
        G["UC Pointer 0"]
        H["UC Pointer 1"]
        I["..."]
        J["UC Pointer N-1"]
        K["Flags Array"]
    end

    A -.-> G
    G --> H
    H --> I
    I --> J
    J --> K

    style A fill:#ffe1e1
    style B fill:#e1f5ff
    style C fill:#e1f5ff
    style D fill:#fff4e1
    style E fill:#fff4e1
    style K fill:#ffe1e1
```

## Allocation Algorithm

```mermaid
flowchart TD
    Start([create_tensor called])
    Start --> CalcBytes[Calculate nbytes<br/>= shape.numel * dtype.element_size]
    CalcBytes --> CheckMode{CUDA Graph<br/>Capturing?}

    CheckMode -->|Yes| GraphMode[graph_mode = True]
    CheckMode -->|No| NormalMode[graph_mode = False]

    GraphMode --> SearchGraph[Search freelist<br/>graph_mode = True]
    NormalMode --> SearchNormal[Search freelist<br/>graph_mode = False]

    SearchGraph --> IterateFree[Iterate free segments]
    SearchNormal --> IterateFree

    IterateFree --> CheckSize{segment.size<br/>>= nbytes?}

    CheckSize -->|No| NextSeg[Try next segment]
    NextSeg --> IterateFree

    CheckSize -->|Yes| AllocSeg[Allocate from segment]
    AllocSeg --> RemoveFree[Remove from freelist]
    RemoveFree --> AddAlloc[Add to allocated list<br/>offset, size, refcount=0]

    AddAlloc --> CheckRemainder{Remaining<br/>space?}
    CheckRemainder -->|Yes| AddRemainder[Add remainder<br/>to freelist]
    CheckRemainder -->|No| CreateTensor
    AddRemainder --> CreateTensor

    CreateTensor[Create SymmTensor]
    CreateTensor --> IncRef[Increment refcount]
    IncRef --> Return([Return SymmTensor])

    CheckSize -->|No more segments| Error[Return None or<br/>raise MemoryError]

    style Start fill:#e1ffe1
    style Return fill:#e1ffe1
    style Error fill:#ffe1e1
    style CheckMode fill:#fff4e1
    style CheckSize fill:#fff4e1
```

## Deallocation (Free) Algorithm

```mermaid
flowchart TD
    Start([SymmTensor.__del__<br/>called])
    Start --> GetPtr[Get tensor.data_ptr]
    GetPtr --> CalcOffset[offset = ptr - pool_ptr]
    CalcOffset --> DetermineMode{offset <<br/>graph_pool_size?}

    DetermineMode -->|Yes| GraphMode[graph_mode = True]
    DetermineMode -->|No| NormalMode[graph_mode = False]

    GraphMode --> FindAlloc[Find in allocated list<br/>graph_mode = True]
    NormalMode --> FindAlloc2[Find in allocated list<br/>graph_mode = False]

    FindAlloc --> DecRef[Decrement refcount]
    FindAlloc2 --> DecRef

    DecRef --> CheckRef{refcount<br/>== 0?}

    CheckRef -->|No| UpdateAlloc[Update allocated list<br/>with new refcount]
    CheckRef -->|Yes| AddFree[Add to freelist<br/>offset, size]

    UpdateAlloc --> Done([Done])
    AddFree --> SortFree[Sort freelist by offset]
    SortFree --> Merge[Merge adjacent segments]
    Merge --> Done

    style Start fill:#e1ffe1
    style Done fill:#e1ffe1
    style CheckRef fill:#fff4e1
```

## Memory Fragmentation Prevention

```mermaid
graph LR
    subgraph "Before Merge"
        A1[Free: 0-100]
        A2[Allocated: 100-200]
        A3[Free: 200-300]
        A4[Free: 300-400]
        A5[Allocated: 400-500]
    end

    subgraph "After Free at 100-200"
        B1[Free: 0-100]
        B2[Free: 100-200]
        B3[Free: 200-300]
        B4[Free: 300-400]
        B5[Allocated: 400-500]
    end

    subgraph "After Merge"
        C1[Free: 0-400]
        C2[Allocated: 400-500]
    end

    A1 --> B1
    A2 --> B2
    A3 --> B3
    A4 --> B4
    A5 --> B5

    B1 --> C1
    B2 --> C1
    B3 --> C1
    B4 --> C1
    B5 --> C2

    style B2 fill:#ffe1e1
    style C1 fill:#e1ffe1
```

The `_merge_free_segments` function combines adjacent free segments to reduce fragmentation!

## Graph vs Non-Graph Pools

```mermaid
graph TB
    subgraph "Why Two Pools?"
        A[CUDA Graph Mode]
        B[Normal Execution]

        A -->|Fixed Memory Layout| C[Graph Pool<br/>90% of space]
        B -->|Dynamic Allocation| D[Non-Graph Pool<br/>10% of space]
    end

    subgraph "CUDA Graph Requirements"
        E[Memory addresses must be<br/>constant across replays]
        F[Cannot allocate during<br/>graph execution]
        G[Must preallocate before<br/>graph capture]
    end

    A --> E
    A --> F
    A --> G

    subgraph "Normal Execution"
        H[Can allocate/free<br/>dynamically]
        I[More flexible]
        J[Smaller pool OK]
    end

    B --> H
    B --> I
    B --> J

    style C fill:#e1f5ff
    style D fill:#fff4e1
```

## Configuration

Pool size is controlled by environment variables:
- `NVTE_UB_SYMM_POOL_SIZE`: Total pool size in MB (default: 6x max tensor size)
- `NVTE_UBNEXT_GRAPH_POOL_SHARE`: Fraction for graph pool (default: 0.9 = 90%)

Example:
```python
# 10GB total pool, 9GB for graph mode, 1GB for normal mode
os.environ['NVTE_UB_SYMM_POOL_SIZE'] = '10240'  # MB
os.environ['NVTE_UBNEXT_GRAPH_POOL_SHARE'] = '0.9'
```
