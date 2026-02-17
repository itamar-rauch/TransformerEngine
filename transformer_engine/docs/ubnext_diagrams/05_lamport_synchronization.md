# Lamport Synchronization in UBNext

## What is Lamport Synchronization?

Lamport synchronization is a **lock-free** technique for coordinating between processes without explicit barriers. Named after Leslie Lamport, it uses logical timestamps to ensure ordering.

## Traditional Barrier vs Lamport

```mermaid
graph TB
    subgraph "Traditional Barrier Synchronization"
        A1[GPU 0: Write data]
        A2[GPU 1: Write data]
        A3[GPU 2: Write data]

        A1 --> B1[Increment barrier counter]
        A2 --> B2[Increment barrier counter]
        A3 --> B3[Increment barrier counter]

        B1 --> C[Wait: Poll barrier<br/>until count == N]
        B2 --> C
        B3 --> C

        C --> D1[GPU 0: Read data]
        C --> D2[GPU 1: Read data]
        C --> D3[GPU 2: Read data]
    end

    subgraph "Lamport Synchronization"
        E1[GPU 0: Poison output<br/>marker = 0xFFFAFFFA]
        E2[GPU 1: Poison output<br/>marker = 0xFFFAFFFA]
        E3[GPU 2: Poison output<br/>marker = 0xFFFAFFFA]

        E1 --> F1[GPU 0: Write data]
        E2 --> F2[GPU 1: Write data]
        E3 --> F3[GPU 2: Write data]

        F1 --> G1[GPU 0: Poll own output<br/>wait for marker != poison]
        F2 --> G2[GPU 1: Poll own output<br/>wait for marker != poison]
        F3 --> G3[GPU 2: Poll own output<br/>wait for marker != poison]

        Note1[No global barrier!<br/>Each GPU polls its own output]
    end

    style C fill:#ffe1e1
    style Note1 fill:#e1ffe1
```

## UBNext Lamport Implementation

```mermaid
sequenceDiagram
    participant CPU as CPU/Python
    participant GPU0 as GPU 0
    participant GPU1 as GPU 1
    participant Mem as Shared Memory

    Note over CPU,Mem: Preparation Phase

    CPU->>Mem: Allocate output tensor (out)
    CPU->>Mem: Allocate next_poisoned tensor
    CPU->>Mem: Poison next_poisoned with 0xFFFAFFFA

    Note over CPU,Mem: Computation Phase

    CPU->>GPU0: Launch kernel
    CPU->>GPU1: Launch kernel

    par GPU 0 Execution
        GPU0->>Mem: Read input via multicast
        GPU0->>GPU0: Reduce-Scatter computation
        GPU0->>Mem: Write to output[myrank]

        Note over GPU0: Now poll own output location<br/>written by other ranks

        loop Wait for data
            GPU0->>Mem: Read output[myrank].last_word
            alt Last word == 0xFFFAFFFA (poison)
                GPU0->>GPU0: Spin (data not ready)
            else Last word != poison
                GPU0->>GPU0: Data ready, continue
            end
        end

        GPU0->>Mem: Poison next_poisoned for next iteration
    and GPU 1 Execution
        GPU1->>Mem: Read input via multicast
        GPU1->>GPU1: Reduce-Scatter computation
        GPU1->>Mem: Write to output[myrank]

        loop Wait for data
            GPU1->>Mem: Read output[myrank].last_word
            alt Last word == poison
                GPU1->>GPU1: Spin
            else
                GPU1->>GPU1: Ready
            end
        end

        GPU1->>Mem: Poison next_poisoned
    end
```

## Lamport Memory Layout

```mermaid
graph TB
    subgraph "Iteration N: Output Tensor"
        A["Chunk 0<br/>Written by Rank 0"]
        B["Chunk 1<br/>Written by Rank 1"]
        C["..."]
        D["Chunk N-1<br/>Written by Rank N-1"]
        E["Last word: Marker<br/>Initially: 0xFFFAFFFA"]
    end

    subgraph "Reading Pattern"
        F["Rank 0 reads Chunk 0<br/>Polls last word"]
        G["Rank 1 reads Chunk 1<br/>Polls last word"]
        H["Rank N-1 reads Chunk N-1<br/>Polls last word"]
    end

    A --> F
    B --> G
    D --> H

    E -.-> F
    E -.-> G
    E -.-> H

    subgraph "Iteration N+1: Next Poisoned Tensor"
        I["Pre-poisoned with 0xFFFAFFFA<br/>Ready for next iteration"]
    end

    style E fill:#ffe1e1
    style I fill:#ffe1e1
```

## Lamport Kernel Flow

```mermaid
flowchart TD
    Start([Kernel Launch])
    Start --> GridSync[cudaGridDependencySynchronize]

    GridSync --> IncrementRS[Increment RS barrier atomically]
    IncrementRS --> IncrementSM[Increment SM sync counter]

    IncrementSM --> UpdateID{Last SM?}
    UpdateID -->|Yes| UpdateReduceID[Update reduce_id++]
    UpdateID -->|No| WaitRS

    UpdateReduceID --> WaitRS[Wait for RS barrier<br/>from all ranks]

    WaitRS --> Compute[Perform reduction<br/>+ optional layernorm]

    Compute --> WriteResult[Write result to<br/>multicast output]

    WriteResult --> Poll[Poll own output location]

    Poll --> CheckPoison{Last word<br/>== 0xFFFAFFFA?}

    CheckPoison -->|Yes, Poisoned| Spin[Spin wait]
    Spin --> Poll

    CheckPoison -->|No, Real Data| PoisonNext[Poison next_poisoned<br/>for next iteration]

    PoisonNext --> Complete([Kernel Complete])

    style Start fill:#e1ffe1
    style Complete fill:#e1ffe1
    style CheckPoison fill:#fff4e1
```

## Why Lamport is Better for Small Tensors

```mermaid
graph TB
    subgraph "Traditional Barrier - High Overhead"
        A1[Write result]
        A2[Atomic increment]
        A3[Global memory fence]
        A4[Poll barrier counter]
        A5[Atomic increment AG barrier]
        A6[Global memory fence]
        A7[Poll AG barrier]
        A8[Done]

        A1 --> A2 --> A3 --> A4 --> A5 --> A6 --> A7 --> A8
    end

    subgraph "Lamport - Lower Overhead"
        B1[Write result]
        B2[Poll own output]
        B3[Poison next output]
        B4[Done]

        B1 --> B2 --> B3 --> B4
    end

    subgraph "Overhead Comparison"
        C1["Traditional:<br/>- 2 atomic increments<br/>- 2 global fences<br/>- 2 barrier polls"]
        C2["Lamport:<br/>- 0 atomics<br/>- 0 fences<br/>- 1 local poll"]
    end

    style B4 fill:#e1ffe1
    style C2 fill:#e1ffe1
```

**For small tensors (<1MB):**
- Barrier overhead dominates
- Lamport's lock-free approach wins

**For large tensors (>1MB):**
- Computation dominates
- Barrier overhead is negligible
- Simple barrier approach is sufficient

## Poisoning Strategy

```mermaid
sequenceDiagram
    participant Iter0 as Iteration 0
    participant Out0 as Output 0
    participant Poison1 as Poisoned 1
    participant Iter1 as Iteration 1
    participant Out1 as Output 1
    participant Poison2 as Poisoned 2

    Note over Iter0: Before kernel launch
    Iter0->>Out0: Allocate output tensor
    Iter0->>Poison1: Allocate & poison with 0xFFFAFFFA

    Note over Iter0: During computation
    Iter0->>Out0: Write result (overwrites poison)
    Iter0->>Out0: Poll: wait for real data
    Iter0->>Poison1: Poison for next iteration

    Note over Iter1: Next kernel launch
    Iter1->>Out1: Allocate output tensor
    Out1->>Poison1: Reuse previously poisoned as output
    Iter1->>Poison2: Allocate & poison new next_poisoned

    Note over Iter1: During computation
    Iter1->>Out1: Write result (overwrites poison)
    Iter1->>Out1: Poll: wait for real data
    Iter1->>Poison2: Poison for next iteration

    Note over Iter0,Poison2: Tensors are recycled and re-poisoned
```

## Speculative Allocation Optimization

The `nextpoisoned` tensor is **speculatively allocated** during iteration N for use in iteration N+1:

```python
# In allreduce_lamport()
if tensor_in._allocator.current_chunk == 0:
    # Allocate output for current iteration
    tensor_out = self.create_tensor(tensor_in.shape, tensor_in.dtype)

    # Speculatively allocate & poison for NEXT iteration
    self.nextpoisoned[graph_mode] = self.create_tensor(tensor_in.shape, tensor_in.dtype)
    # Kernel will poison this during current iteration
```

This overlaps allocation with computation!

## Code Deep Dive

### Python Side (symm_allocator.py)

```python
def allreduce_lamport(self, tensor_in, ...):
    # Allocate output tensor for current iteration
    tensor_out = self.create_tensor(tensor_in.shape, tensor_in.dtype)

    # Allocate speculative tensor for next iteration
    self.nextpoisoned[graph_mode] = self.create_tensor(tensor_in.shape, tensor_in.dtype)

    # Call CUDA kernel
    ubnext_allreduce_2shot_mc_lamport(
        ...,
        to_capsule(tensor_out.data_ptr()),  # Output
        to_capsule(mcptr_in),                # Input (multicast)
        to_capsule(mcptr_out),               # Output (multicast)
        to_capsule(self.nextpoisoned[graph_mode].data_ptr()),  # Pre-poison this
        ...,
        poisoned=False,  # Current output not poisoned yet
        ...
    )
```

### CUDA Side (ubnext.cu)

```cpp
__global__ void userbuffers_fp16_sum_inplace_gpu_mc_lamport(
    ..., uint4 *uc_ptr_out, uint4 *clear_ptr, ...) {

    // Phase 1: Reduce-Scatter with synchronization
    // ... (reduction computation)

    // Phase 2: Lamport synchronization
    for (int line = threadIdx.x + blockDim.x * blockIdx.x; line < numlines; ...) {
        while (true) {
            uint4 result;
            // Volatile read of own output location
            asm volatile("ld.volatile.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(result.x), "=r"(result.y), "=r"(result.z), "=r"(result.w)
                         : "l"(&uc_ptr_out[line]));

            // Check last word
            if (result.w != NVTE_UB_LAMPORT_INT) {
                // Real data arrived! Poison next iteration's output
                if (clear_ptr) clear_ptr[line].w = NVTE_UB_LAMPORT_INT;
                break;
            }
            // Still poisoned, keep spinning
        }
    }
}
```

## Magic Number: 0xFFFAFFFA

Why this specific value?

```
0xFFFAFFFA in hex = 4294705914 in decimal
```

- **Unlikely to occur naturally** in computation results
- **Easy to check** with a single comparison
- **Bit pattern**: `1111 1111 1111 1010 1111 1111 1111 1010`
  - Mostly 1s with some 0s - easy to spot in debug

## Summary

**Lamport Benefits:**
- ✅ Lock-free (no atomic operations)
- ✅ No global barriers
- ✅ Each GPU polls its own output (cache-friendly)
- ✅ Lower latency for small tensors

**Lamport Tradeoffs:**
- ⚠️ Requires memory poisoning overhead
- ⚠️ Requires double-buffering (output + next_poisoned)
- ⚠️ Only beneficial for small tensors

**When to use:**
- Small tensors (< 1MB) where barrier overhead matters
- Latency-sensitive operations
- When multicast is available (Hopper GPUs)
