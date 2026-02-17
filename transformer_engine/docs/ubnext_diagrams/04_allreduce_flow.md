# AllReduce Operation Flow

## High-Level AllReduce Flow

```mermaid
sequenceDiagram
    participant User as User Code
    participant PyAPI as ubsymm_allreduce()
    participant Alloc as SymmAllocator
    participant MC as Multicast Kernel
    participant GPU as GPU Hardware

    User->>PyAPI: allreduce(tensor_in, gamma, eps)
    PyAPI->>PyAPI: Determine operation mode:<br/>- Fuse layernorm?<br/>- Residual connections?<br/>- Size-based algo selection

    alt Small tensor (< 1M elements)
        PyAPI->>Alloc: allreduce_lamport()
    else Large tensor (>= 1M elements)
        PyAPI->>Alloc: allreduce_simple()
    end

    alt Multicast available
        Alloc->>MC: ubnext_allreduce_2shot_mc()
        MC->>GPU: Launch kernel
        GPU->>GPU: Phase 1: Reduce-Scatter<br/>(each rank gets partial sum)
        GPU->>GPU: Phase 2: AllGather<br/>(broadcast partial sums)
    else Multicast not available
        Alloc->>MC: ubnext_allreduce_2shot_uc()
        Note over MC,GPU: Uses peer memory access<br/>instead of multicast
    end

    GPU-->>Alloc: Complete
    Alloc-->>User: Return result tensor
```

## AllReduce Decision Tree

```mermaid
flowchart TD
    Start([ubsymm_allreduce called])
    Start --> CheckDummy{DUMMY<br/>mode?}

    CheckDummy -->|Yes| ReturnImmediate([Return input unchanged])
    CheckDummy -->|No| CheckFusion{fuse_layernorm?}

    CheckFusion --> CalcHidden[Calculate hidden_size]
    CalcHidden --> CheckSize{tensor.numel()<br/>> 1M elements?}

    CheckSize -->|Yes, Large| SimplePath[allreduce_simple]
    CheckSize -->|No, Small| LamportPath[allreduce_lamport]

    SimplePath --> CheckMC1{Multicast<br/>available?}
    LamportPath --> CheckMC2{Multicast<br/>available?}

    CheckMC1 -->|Yes| UseMC1[ubnext_allreduce_2shot_mc]
    CheckMC1 -->|No| UseUC1[ubnext_allreduce_2shot_uc]

    CheckMC2 -->|Yes| AllocOut[Allocate output tensor]
    CheckMC2 -->|No| UseUC2[ubnext_allreduce_2shot_uc]

    AllocOut --> CheckAlloc{Allocation<br/>successful?}
    CheckAlloc -->|No| FallbackSimple[Fallback to allreduce_simple]
    CheckAlloc -->|Yes| UseLamport[ubnext_allreduce_2shot_mc_lamport]

    FallbackSimple --> UseMC1
    UseUC2 --> Return
    UseMC1 --> Return([Return result])
    UseUC1 --> Return
    UseLamport --> Return

    style Start fill:#e1ffe1
    style Return fill:#e1ffe1
    style ReturnImmediate fill:#ffe1e1
```

## 2-Shot AllReduce Algorithm

The "2-shot" refers to a two-phase communication pattern:

```mermaid
graph TB
    subgraph "Phase 1: Reduce-Scatter"
        A["Rank 0<br/>[A0, B0, C0, D0]"]
        B["Rank 1<br/>[A1, B1, C1, D1]"]
        C["Rank 2<br/>[A2, B2, C2, D2]"]
        D["Rank 3<br/>[A3, B3, C3, D3]"]

        E["Rank 0 gets:<br/>sum(A0+A1+A2+A3)"]
        F["Rank 1 gets:<br/>sum(B0+B1+B2+B3)"]
        G["Rank 2 gets:<br/>sum(C0+C1+C2+C3)"]
        H["Rank 3 gets:<br/>sum(D0+D1+D2+D3)"]
    end

    A --> E
    B --> F
    C --> G
    D --> H

    subgraph "Phase 2: AllGather"
        E --> I["Rank 0<br/>[sumA, sumB, sumC, sumD]"]
        F --> J["Rank 1<br/>[sumA, sumB, sumC, sumD]"]
        G --> K["Rank 2<br/>[sumA, sumB, sumC, sumD]"]
        H --> L["Rank 3<br/>[sumA, sumB, sumC, sumD]"]
    end

    style E fill:#e1f5ff
    style F fill:#e1f5ff
    style G fill:#e1f5ff
    style H fill:#e1f5ff
    style I fill:#e1ffe1
    style J fill:#e1ffe1
    style K fill:#e1ffe1
    style L fill:#e1ffe1
```

## Multicast (MC) vs Unicast (UC)

```mermaid
graph TB
    subgraph "Unicast (UC) - Traditional"
        A1[GPU 0]
        A2[GPU 1]
        A3[GPU 2]
        A4[GPU 3]

        A1 -->|Read| A2
        A1 -->|Read| A3
        A1 -->|Read| A4

        A2 -->|Read| A1
        A2 -->|Read| A3
        A2 -->|Read| A4

        Note1[Each GPU reads<br/>from all others<br/>N*(N-1) reads]
    end

    subgraph "Multicast (MC) - Hardware Accelerated"
        B1[GPU 0]
        B2[GPU 1]
        B3[GPU 2]
        B4[GPU 3]
        MC[Multicast<br/>Hardware]

        B1 -.-> MC
        B2 -.-> MC
        B3 -.-> MC
        B4 -.-> MC

        MC -->|Broadcast| B1
        MC -->|Broadcast| B2
        MC -->|Broadcast| B3
        MC -->|Broadcast| B4

        Note2[Hardware broadcasts<br/>to all GPUs<br/>N writes only!]
    end

    style MC fill:#ffe1e1
    style Note2 fill:#e1ffe1
```

**Multicast is much faster** because:
- Hardware-accelerated broadcast
- Reduces memory traffic
- Lower latency

## Fused LayerNorm Integration

```mermaid
sequenceDiagram
    participant Kernel as AllReduce Kernel
    participant Mem as Symmetric Memory
    participant Reduce as Reduction Logic
    participant LN as LayerNorm Logic

    Kernel->>Mem: Read all ranks' data via multicast
    Mem-->>Kernel: Data from all ranks

    Kernel->>Reduce: Sum across ranks
    Reduce-->>Kernel: Reduced result

    alt With Residual
        Kernel->>Kernel: Add residual_in
    end

    alt Fuse LayerNorm (gamma != None)
        Kernel->>LN: Calculate variance
        LN->>LN: Block reduce to get variance
        LN->>LN: rsqrtf(variance + eps)
        LN->>Kernel: Normalization factor

        Kernel->>Kernel: Apply normalization:<br/>x = x * factor * gamma
    end

    alt With Residual Output
        Kernel->>Mem: Store to residual_out<br/>(before layernorm)
    end

    Kernel->>Mem: Write final result via multicast
```

## Kernel Synchronization Phases

```mermaid
stateDiagram-v2
    [*] --> GridSync: cudaGridDependencySynchronize()

    GridSync --> RSBarrier: Increment RS barrier flag
    RSBarrier --> WaitRS: Wait for all ranks' RS barrier
    WaitRS --> Compute: All ranks ready

    Compute --> Reduction: Multicast read + sum
    Reduction --> LayerNorm: Optional: fused layernorm
    LayerNorm --> Write: Write result

    Write --> ThreadFence: __threadfence()
    ThreadFence --> SMSync: Increment SM sync counter

    SMSync --> CheckLast{Last SM?}
    CheckLast -->|No| [*]
    CheckLast -->|Yes| SystemFence: __threadfence_system()

    SystemFence --> AGBarrier: Increment AG barrier flag
    AGBarrier --> WaitAG: Wait for all ranks' AG barrier
    WaitAG --> [*]: Complete

    note right of WaitRS
        Ensures all ranks are ready
        before starting reduction
    end note

    note right of WaitAG
        Ensures all ranks have
        written results before
        kernel completes
    end note
```

## Token Splitting for Hidden Dimension

When `hidden_size` is specified, tokens are split across ranks:

```mermaid
graph TB
    subgraph "Input: 1024 tokens, hidden_size=2048, 4 ranks"
        A["Full tensor: 1024 x 2048"]
    end

    subgraph "Split by tokens (not hidden dim)"
        B["Rank 0: tokens 0-255<br/>256 x 2048"]
        C["Rank 1: tokens 256-511<br/>256 x 2048"]
        D["Rank 2: tokens 512-767<br/>256 x 2048"]
        E["Rank 3: tokens 768-1023<br/>256 x 2048"]
    end

    subgraph "After AllReduce"
        F["All ranks: 1024 x 2048<br/>(full tensor)"]
    end

    A --> B
    A --> C
    A --> D
    A --> E

    B --> F
    C --> F
    D --> F
    E --> F

    style A fill:#e1f5ff
    style F fill:#e1ffe1
```

**Key insight**: When `hidden_size` is set, each rank processes a subset of tokens, and AllReduce sums them to reconstruct the full tensor.

## Residual Connection Modes

```mermaid
graph TB
    subgraph "Mode 1: Standalone AllReduce"
        A1[Input: tensor_in]
        A2[Output: sum across ranks]
        A1 --> A2
    end

    subgraph "Mode 2: First Layer (Proj)"
        B1[Input: tensor_in]
        B2[Residual: residual_global]
        B3[AllReduce + Add residual]
        B4[Apply LayerNorm]
        B5[Output: normalized]
        B6[Store: internal residual]

        B1 --> B3
        B2 --> B3
        B3 --> B4
        B4 --> B5
        B3 --> B6
    end

    subgraph "Mode 3: Middle Layers"
        C1[Input: tensor_in]
        C2[Residual: internal residual]
        C3[AllReduce + Add residual]
        C4[Apply LayerNorm]
        C5[Output: normalized]
        C6[Update: internal residual]

        C1 --> C3
        C2 --> C3
        C3 --> C4
        C4 --> C5
        C3 --> C6
    end

    subgraph "Mode 4: Last Layer (FC2)"
        D1[Input: tensor_in]
        D2[Residual: internal residual]
        D3[AllReduce + Add residual]
        D4[Output: final result<br/>no layernorm]

        D1 --> D3
        D2 --> D3
        D3 --> D4
    end

    style A2 fill:#e1f5ff
    style B5 fill:#e1f5ff
    style C5 fill:#e1f5ff
    style D4 fill:#e1f5ff
```

This flexible design allows AllReduce to be used at different points in a transformer layer with different fusion patterns!

## Performance Optimization

**Why 2-shot is efficient:**
1. **Reduce-Scatter**: Each rank only needs to compute its portion
2. **AllGather**: Simple broadcast, no computation

**Why multicast is critical:**
- Without multicast: O(N²) memory transactions
- With multicast: O(N) memory transactions
- On 8 GPUs: 8x fewer transactions!

**Why Lamport for small tensors:**
- Lock-free synchronization avoids barrier overhead
- Better for latency-sensitive small reductions
