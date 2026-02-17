# Other Communication Operations

## AllGather Operation

AllGather collects data from all ranks and distributes the complete dataset to everyone.

```mermaid
graph TB
    subgraph "Before AllGather"
        A["Rank 0: [A0]<br/>Size: N"]
        B["Rank 1: [B0]<br/>Size: N"]
        C["Rank 2: [C0]<br/>Size: N"]
        D["Rank 3: [D0]<br/>Size: N"]
    end

    subgraph "After AllGather"
        E["Rank 0: [A0, B0, C0, D0]<br/>Size: 4*N"]
        F["Rank 1: [A0, B0, C0, D0]<br/>Size: 4*N"]
        G["Rank 2: [A0, B0, C0, D0]<br/>Size: 4*N"]
        H["Rank 3: [A0, B0, C0, D0]<br/>Size: 4*N"]
    end

    A --> E
    B --> F
    C --> G
    D --> H

    style E fill:#e1ffe1
    style F fill:#e1ffe1
    style G fill:#e1ffe1
    style H fill:#e1ffe1
```

### AllGather Use Case

**Tensor Parallelism**: After computing sharded results, gather to get full tensor.

```mermaid
sequenceDiagram
    participant Model as Model Layer
    participant R0 as Rank 0
    participant R1 as Rank 1
    participant R2 as Rank 2
    participant R3 as Rank 3

    Note over Model: Each rank processes subset of tokens

    Model->>R0: Process tokens 0-255
    Model->>R1: Process tokens 256-511
    Model->>R2: Process tokens 512-767
    Model->>R3: Process tokens 768-1023

    Note over R0,R3: AllGather to get full result

    R0->>R0: Write A0 to multicast memory
    R1->>R1: Write B0 to multicast memory
    R2->>R2: Write C0 to multicast memory
    R3->>R3: Write D0 to multicast memory

    Note over R0,R3: Each rank reads all data

    R0->>R0: Output: [A0, B0, C0, D0]
    R1->>R1: Output: [A0, B0, C0, D0]
    R2->>R2: Output: [A0, B0, C0, D0]
    R3->>R3: Output: [A0, B0, C0, D0]
```

### AllGather Implementation

```mermaid
flowchart TD
    Start([allgather_mc called])
    Start --> Alloc[Allocate output tensor<br/>Size: world_size * input.size]

    Alloc --> CalcPtr[Calculate multicast pointers:<br/>mcptr_out = mc0_ptr + offset_out]

    CalcPtr --> Launch[Launch kernel:<br/>ubnext_allgather_mc]

    Launch --> GridSync[cudaGridDependencySynchronize]

    GridSync --> Write[Each rank writes its chunk<br/>to multicast memory<br/>at offset = myrank * chunk_size]

    Write --> Fence[__threadfence]

    Fence --> SMSync[Increment SM sync counter]

    SMSync --> CheckLast{Last SM?}

    CheckLast -->|No| Done
    CheckLast -->|Yes| SystemFence[__threadfence_system]

    SystemFence --> Barrier[Increment AG barrier<br/>ATOMIC_MCINC]

    Barrier --> WaitAll[Wait for all ranks<br/>at barrier]

    WaitAll --> Done([Return output tensor])

    style Start fill:#e1ffe1
    style Done fill:#e1ffe1
```

### AllGather Memory Layout

```mermaid
graph LR
    subgraph "Input per rank"
        A[Rank 0: 256 tokens]
        B[Rank 1: 256 tokens]
        C[Rank 2: 256 tokens]
        D[Rank 3: 256 tokens]
    end

    subgraph "Output Multicast Memory"
        E["Offset 0-255:<br/>Rank 0's data"]
        F["Offset 256-511:<br/>Rank 1's data"]
        G["Offset 512-767:<br/>Rank 2's data"]
        H["Offset 768-1023:<br/>Rank 3's data"]
    end

    A -->|MULTIMEM_ST| E
    B -->|MULTIMEM_ST| F
    C -->|MULTIMEM_ST| G
    D -->|MULTIMEM_ST| H

    subgraph "Each rank reads full output"
        I[Complete tensor<br/>1024 tokens]
    end

    E --> I
    F --> I
    G --> I
    H --> I

    style I fill:#e1ffe1
```

## AllToAll Operation

AllToAll performs a scatter-gather where each rank sends different data to each other rank.

```mermaid
graph TB
    subgraph "Before AllToAll"
        A["Rank 0:<br/>[A0→R0, A1→R1, A2→R2, A3→R3]"]
        B["Rank 1:<br/>[B0→R0, B1→R1, B2→R2, B3→R3]"]
        C["Rank 2:<br/>[C0→R0, C1→R1, C2→R2, C3→R3]"]
        D["Rank 3:<br/>[D0→R0, D1→R1, D2→R2, D3→R3]"]
    end

    subgraph "After AllToAll"
        E["Rank 0:<br/>[A0, B0, C0, D0]"]
        F["Rank 1:<br/>[A1, B1, C1, D1]"]
        G["Rank 2:<br/>[A2, B2, C2, D2]"]
        H["Rank 3:<br/>[A3, B3, C3, D3]"]
    end

    A -->|A0| E
    B -->|B0| E
    C -->|C0| E
    D -->|D0| E

    A -->|A1| F
    B -->|B1| F
    C -->|C1| F
    D -->|D1| F

    A -->|A2| G
    B -->|B2| G
    C -->|C2| G
    D -->|D2| G

    A -->|A3| H
    B -->|B3| H
    C -->|C3| H
    D -->|D3| H

    style E fill:#e1ffe1
    style F fill:#e1ffe1
    style G fill:#e1ffe1
    style H fill:#e1ffe1
```

### AllToAll Use Case

**Sequence Parallelism ↔ Tensor Parallelism**: Converting between parallelization strategies.

```mermaid
graph LR
    subgraph "Tensor Parallel (TP)"
        A[Each GPU has<br/>all tokens,<br/>partial features]
    end

    subgraph "AllToAll"
        B[Transpose:<br/>Features ↔ Tokens]
    end

    subgraph "Sequence Parallel (SP)"
        C[Each GPU has<br/>all features,<br/>partial tokens]
    end

    A -->|TP→SP| B
    B --> C
    C -->|SP→TP| B
    B --> A

    style B fill:#fff4e1
```

### AllToAll Implementation

```mermaid
flowchart TD
    Start([alltoall called])
    Start --> Alloc[Allocate output tensor<br/>Same size as input]

    Alloc --> Launch[Launch kernel:<br/>ubnext_alltoall]

    Launch --> GridSync[cudaGridDependencySynchronize]

    GridSync --> PartitionWarps[Partition warps:<br/>Each warp group → specific dest rank]

    PartitionWarps --> Compute[Each warp computes:<br/>mydest = globalwarp % RANKS]

    Compute --> CalcPtr[Calculate destination UC pointer:<br/>uc_dst_ptr = commbuff mydest]

    CalcPtr --> Write[Write my chunk for mydest<br/>to uc_dst_ptr+myrank*chunk_size]

    Write --> Fence[__threadfence]

    Fence --> SMSync[Increment SM sync counter]

    SMSync --> CheckLast{Last SM?}

    CheckLast -->|No| Done
    CheckLast -->|Yes| SystemFence[__threadfence_system]

    SystemFence --> Barrier[Increment A2A barrier<br/>ATOMIC_MCINC]

    Barrier --> WaitAll[Wait for all ranks<br/>at barrier]

    WaitAll --> Done([Return output tensor])

    style Start fill:#e1ffe1
    style Done fill:#e1ffe1
```

### AllToAll Data Movement

```mermaid
graph TB
    subgraph "Rank 0's Input"
        A0["Chunk 0<br/>for Rank 0"]
        A1["Chunk 1<br/>for Rank 1"]
        A2["Chunk 2<br/>for Rank 2"]
        A3["Chunk 3<br/>for Rank 3"]
    end

    subgraph "Rank 1's Input"
        B0["Chunk 0<br/>for Rank 0"]
        B1["Chunk 1<br/>for Rank 1"]
        B2["Chunk 2<br/>for Rank 2"]
        B3["Chunk 3<br/>for Rank 3"]
    end

    subgraph "Rank 0's Output Memory"
        O0[A0]
        O1[B0]
        O2[C0]
        O3[D0]
    end

    subgraph "Rank 1's Output Memory"
        P0[A1]
        P1[B1]
        P2[C1]
        P3[D1]
    end

    A0 -->|Local copy| O0
    B0 -->|Remote write| O1
    A1 -->|Remote write| P0
    B1 -->|Local copy| P1

    style O0 fill:#e1f5ff
    style O1 fill:#ffe1e1
    style P0 fill:#ffe1e1
    style P1 fill:#e1f5ff
```

**Key insight**: AllToAll uses **unicast (UC)** writes, not multicast, because each rank writes to different destinations!

## Comparison of Operations

```mermaid
graph TB
    subgraph "Communication Patterns"
        A[AllReduce<br/>Sum + Broadcast]
        B[AllGather<br/>Gather + Broadcast]
        C[AllToAll<br/>Personalized Exchange]
    end

    subgraph "Data Size Changes"
        D[AllReduce:<br/>Input size = Output size]
        E[AllGather:<br/>Output = N * Input]
        F[AllToAll:<br/>Input size = Output size]
    end

    subgraph "Memory Access"
        G[AllReduce:<br/>Read all, Write same]
        H[AllGather:<br/>Write own, Read all]
        I[AllToAll:<br/>Read own chunks,<br/>Write to peers]
    end

    A --> D
    A --> G

    B --> E
    B --> H

    C --> F
    C --> I

    style A fill:#e1f5ff
    style B fill:#fff4e1
    style C fill:#ffe1e1
```

## Python API Comparison

### AllReduce
```python
# In-place reduction
tensor_out = ubsymm_allreduce(
    tensor_in,          # Input tensor
    gamma=None,         # Optional: LayerNorm gamma
    eps=None,           # Optional: LayerNorm epsilon
    smlimit=0,          # SM count limit
    cgasize=0,          # Cluster size
)
# Output: Same shape as input, contains sum across all ranks
```

### AllGather
```python
# Gather from all ranks
tensor_out = allocator.allgather_mc(
    tensor_in,          # Input: per-rank data
    smlimit=0,          # SM count limit
)
# Output: world_size * input.shape[0], concatenated data
```

### AllToAll
```python
# Personalized exchange
tensor_out = allocator.alltoall(
    tensor_in,          # Input: chunks for each rank
    smlimit=0,          # SM count limit
)
# Output: Same shape, different data distribution
```

## Performance Characteristics

| Operation | Multicast | Complexity | Use Case |
|-----------|-----------|------------|----------|
| **AllReduce** | ✅ Yes | O(N) | Gradient accumulation |
| **AllGather** | ✅ Yes | O(N) | Gather sharded results |
| **AllToAll** | ❌ No (uses UC) | O(N²) → O(N) | TP ↔ SP conversion |

## Kernel Launch Comparison

```mermaid
graph TB
    subgraph "AllReduce MC Lamport"
        A1[Grid: 64 SMs<br/>Block: 1024 threads]
        A2[Multicast read/write]
        A3[Lamport polling]
        A4[Fused LayerNorm]
    end

    subgraph "AllGather MC"
        B1[Grid: 32 SMs<br/>Block: 1024 threads]
        B2[Multicast write only]
        B3[Barrier synchronization]
        B4[No computation]
    end

    subgraph "AllToAll"
        C1[Grid: 32 SMs<br/>Block: 1024 threads]
        C2[Unicast writes]
        C3[Warp partitioning]
        C4[Per-dest addressing]
    end

    style A1 fill:#e1f5ff
    style B1 fill:#fff4e1
    style C1 fill:#ffe1e1
```

## Synchronization Flags

Different operations use different flag slots in REG0:

```mermaid
graph TB
    subgraph "REG0 Flag Layout"
        F0["Flag 0: Lamport reduce_id"]
        F1["Flag 1: Lamport SM sync"]
        F2["Flag 2: Lamport RS barrier"]
        F3["Flag 3: NVLS2 reduce_id"]
        F4["Flag 4: NVLS2 SM sync"]
        F5["Flag 5: NVLS2 RS barrier"]
        F6["Flag 6: NVLS2 AG barrier"]
        F7["Flag 7: NVLS1 reduce_id"]
        F8["Flag 8: NVLS1 SM sync"]
        F9["Flag 9: NVLS1 barrier"]
    end

    subgraph "Used By"
        O1[AllReduce Lamport:<br/>Flags 0-2]
        O2[AllReduce Simple:<br/>Flags 3-6]
        O3[AllGather + AllToAll:<br/>Flags 7-9]
    end

    F0 --> O1
    F1 --> O1
    F2 --> O1

    F3 --> O2
    F4 --> O2
    F5 --> O2
    F6 --> O2

    F7 --> O3
    F8 --> O3
    F9 --> O3

    style O1 fill:#e1f5ff
    style O2 fill:#fff4e1
    style O3 fill:#ffe1e1
```

This careful flag allocation prevents conflicts when multiple operations run concurrently!

## Summary

| Aspect | AllReduce | AllGather | AllToAll |
|--------|-----------|-----------|----------|
| **Output Size** | Same as input | N × input | Same as input |
| **Computation** | Sum reduction | None | None |
| **Multicast** | Yes (read+write) | Yes (write only) | No (unicast only) |
| **Synchronization** | 2-phase (RS+AG) | 1-phase | 1-phase |
| **Fusions** | LayerNorm, Residual | None | None |
| **Complexity** | O(N) | O(N) | O(N) w/ UC |
| **Primary Use** | Gradients | Gather shards | TP↔SP |
