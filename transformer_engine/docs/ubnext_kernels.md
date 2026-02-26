# UBNext CUDA Kernels — Technical Reference

**Source file:** `transformer_engine/common/ubnext.cu` (767 lines)
**Header:** `transformer_engine/common/include/transformer_engine/ubnext.h`

---

## Overview

UBNext contains 5 CUDA kernels (+ 5 C launcher functions) that implement GPU-to-GPU
communication primitives for Hopper GPUs. The kernels exploit NVLink multicast hardware
(`MULTIMEM_LD/ST`) and Programmatic Dependent Launch (PDL) to perform communication
entirely from GPU code with no CPU involvement after launch.

All kernels operate on **symmetric memory** — memory allocated via PyTorch's
`torch.distributed._symmetric_memory`, where every GPU in the group has a pool of
memory that every other GPU can access directly.

### Pointer Conventions

Every kernel receives two base pointers from the symmetric memory pool:

- **`uc0ptr`** (unicast base): This rank's local view of the pool. The first
  `ranks × 8` bytes of the pool (REG0) store the UC base pointer for every rank.
  After that come 10 `int32` synchronization flags.
- **`mc0ptr`** (multicast base): The NVLink SHARP multicast address for the pool.
  A store to `mc0ptr + offset` is simultaneously visible on all ranks. A load from
  `mc0ptr + offset` returns the hardware-reduced sum of all ranks' data at that offset.

Derived pointers passed to kernels:

| Pointer | Meaning |
|---------|---------|
| `uc_flagptr` | `uc0ptr + ranks*8` — points to sync flags in REG0 |
| `mc_flagptr` | `mc0ptr + ranks*8` — multicast view of sync flags |
| `mcptr_in` | `mc0ptr + tensor_offset` — multicast address of input data |
| `mcptr_out` | `mc0ptr + tensor_offset` — multicast address of output data |
| `commbuff` | `(void**)uc0ptr` — the UC pointer array (REG0), indexed by rank |

### Synchronization Flags (REG0)

Ten `int32` flags live at `uc0ptr + ranks*8`. Different kernels use different subsets
to avoid conflicts:

| Index | Name | Used By |
|-------|------|---------|
| 0 | `NVLS2_LAMPORT_ID` | Lamport allreduce iteration counter |
| 1 | `NVLS2_LAMPORT_SM_SYNC` | Lamport intra-GPU SM sync |
| 2 | `NVLS2_LAMPORT_RS_BAR` | Lamport reduce-scatter barrier |
| 3 | `NVLS2_ID` | Standard allreduce iteration counter |
| 4 | `NVLS2_SM_SYNC` | Standard allreduce intra-GPU SM sync |
| 5 | `NVLS2_RS_BAR` | Standard allreduce reduce-scatter barrier |
| 6 | `NVLS2_AG_BAR` | Standard allreduce allgather barrier |
| 7 | `NVLS1_ID` | AllGather/AllToAll iteration counter |
| 8 | `NVLS1_SM_SYNC` | AllGather/AllToAll intra-GPU SM sync |
| 9 | `NVLS1_BAR` | AllGather/AllToAll barrier |

The allreduce kernels use NVLS2_* flags. AllGather and AllToAll use NVLS1_* flags.
Lamport allreduce uses its own dedicated NVLS2_LAMPORT_* flags. This separation allows
independent operation without flag conflicts.

### Hardware PTX Instructions

| Macro | PTX | Effect |
|-------|-----|--------|
| `MULTIMEM_LD(val, ptr)` | `multimem.ld_reduce.global.add.v4.bf16x2.acc::f32` | Load 16B from multicast addr; NVLink hardware sums all ranks' values and returns the result |
| `MULTIMEM_ST(val, ptr)` | `multimem.st.global.v4.f32` | Store 16B to multicast addr; write is visible on all ranks simultaneously |
| `ATOMIC_MCINC(ptr)` | `multimem.red.add.u32` | Multicast atomic increment (+1 visible on all ranks) |
| `ATOMIC_UCINC(ptr)` | `red.global.add.u32` | Regular global atomic increment on one rank's memory |

### Common Synchronization Pattern

All kernels follow the same structure:

1. **PDL entry:** `cudaGridDependencySynchronize()` — wait for previous kernel in chain
2. **Inter-rank barrier:** `ATOMIC_MCINC` (or `ATOMIC_UCINC` for UC) + spin-poll on flag
3. **Compute phase:** The actual data movement / reduction
4. **Intra-GPU SM sync:** `atomicAdd(SM_SYNC, ...)` to count completed SMs; the last SM
   proceeds to the inter-rank completion barrier
5. **Completion barrier:** `ATOMIC_MCINC` + poll, then update iteration counter
6. **PDL exit:** `cudaTriggerProgrammaticLaunchCompletion()` — release next kernel

The "last SM" detection uses a counter trick: block 0 adds `MAX_SMS - gridDim.x + 1`,
all other blocks add 1. When the counter reaches `reduce_id * MAX_SMS`, all blocks
have finished.

### Launch Configuration

All kernels are launched via `cudaLaunchKernelExC` with:
- **CGA clusters** (`cudaLaunchAttributeClusterDimension`): groups of SMs for Hopper
- **PDL** (`cudaLaunchAttributeProgrammaticStreamSerialization`): chains kernels
  without CPU round-trips
- **Cooperative launch** (`cudaLaunchAttributeCooperative`)

The `split_tokens` macro (line 595) computes per-kernel launch parameters when
`hidden_size > 0` (the fused-layernorm path): it maps one thread-block to one token's
hidden dimension, so each block processes exactly one row of the token matrix.

---

## Kernel 1: AllReduce — Multicast (`userbuffers_fp16_sum_inplace_gpu_mc`)

**C launcher:** `ubnext_allreduce_2shot_mc` (line 627)
**Template parameter:** `UNROLL` (1–4) — uint4 elements processed per thread per loop iteration
**When used:** Large tensors (>1M elements), multicast available

### Algorithm: 2-Shot AllReduce

**Phase 1 — Reduce-Scatter:**

Each rank is responsible for reducing a 1/N slice of the tensor (N = number of ranks).

```
Thread 0 of block 0:
  ATOMIC_MCINC(RS_BAR)                    // all ranks: "I'm ready for reduce-scatter"
  reduce_id = ID + 1
  poll RS_BAR until == reduce_id * RANKS  // wait for all ranks

All threads:
  for each line in my_slice:
    MULTIMEM_LD(val, mc_ptr_in + line)    // ** hardware-reduced load **
      → NVLink reads all ranks' data at this address and returns the SUM
      → one instruction replaces N reads + software addition

    if residual_in:
      val += residual_in[line]            // fuse residual connection
      if residual_out:
        residual_out[line] = val          // save updated residual

    if fuse_layernorm:
      variance = blockReduceSum(val²)     // E[x²] across hidden dim
      s_variance = rsqrt(variance/hidden_size + eps)
      val = val * s_variance * gamma[j]   // RMSNorm (not full LayerNorm — no mean subtraction)

    MULTIMEM_ST(val, mc_ptr_out + line)   // ** multicast store **
      → result is simultaneously visible on all ranks
```

**Phase 2 — AllGather Barrier:**

The multicast store in Phase 1 already made results visible on all ranks. Phase 2
just ensures all SMs across all ranks have finished writing before any rank proceeds
to consume the output.

```
  __threadfence()
  SM-sync: atomicAdd(SM_SYNC, ...), detect last SM
  Last SM only:
    __threadfence_system()               // ensure stores visible to other GPUs
    ATOMIC_MCINC(AG_BAR)                // "I'm done writing"
    ID = reduce_id                       // advance iteration counter
    cudaTriggerProgrammaticLaunchCompletion()
    poll AG_BAR until == reduce_id * RANKS
```

### Key Insight

`MULTIMEM_LD` does the actual reduction. A single load instruction reads 16 bytes
(8 × bf16 values) from the multicast address, and NVLink hardware adds the values
from all GPUs before delivering the result. This replaces what would normally be
N separate reads + a software reduction loop. For 8 GPUs, this is ~8× less memory
traffic.

---

## Kernel 2: AllReduce — Unicast (`userbuffers_fp16_sum_inplace_gpu_uc`)

**C launcher:** `ubnext_allreduce_2shot_uc` (line 659)
**Template parameter:** `RANKS` (2, 4, or 8) — compile-time rank count
**When used:** Fallback when multicast hardware is unavailable

### Algorithm: 2-Shot AllReduce (Software Reduction)

**Phase 1 — Barrier + Load Peer Pointers:**

```
First RANKS threads:
  userptr[threadIdx.x] = commbuff[threadIdx.x]  // load each rank's UC base pointer
  ATOMIC_UCINC on each rank's RS_BAR            // UC: increment each rank individually

Thread 0:
  poll local RS_BAR until all ranks arrived
```

**Phase 2 — Reduce-Scatter (software):**

```
  // Load-balance across ranks using warp-based rotation
  dest[i] = (i + myrank + warp) % RANKS

  for each line in my_partition:
    for i in 0..RANKS-1:
      val[i] = userptr[dest[i]][lineoffset_in + line]  // read from peer's memory
    sum = val[0] + val[1] + ... + val[RANKS-1]          // software reduction

    if residual_in:
      sum += residual_in[line]

    // Write result back to ALL ranks
    for i in 0..RANKS-1:
      userptr[dest[i]][lineoffset_out + line] = sum     // write to each peer
```

**Phase 3 — AllGather Barrier:**

Same SM-sync + AG_BAR pattern, but using `ATOMIC_UCINC` per rank instead of
`ATOMIC_MCINC`.

### Key Difference from MC

No hardware reduction — each GPU explicitly loads from every peer and sums in
registers. O(N) reads per element vs O(1) for multicast. The warp rotation
(`dest[i] = (i + myrank + warp) % RANKS`) spreads memory traffic across NVLink
links to avoid hotspots.

Note: this kernel does not support fused LayerNorm (the parameters exist but the
fuse path is not implemented in the kernel body).

---

## Kernel 3: AllReduce — Multicast + Lamport (`userbuffers_fp16_sum_inplace_gpu_mc_lamport`)

**C launcher:** `ubnext_allreduce_2shot_mc_lamport` (line 688)
**Template parameter:** `UNROLL` (1–4)
**When used:** Small tensors (≤1M elements) where barrier latency would dominate

### Algorithm: 2-Shot + Lamport Polling

**Phase 1 — Reduce-Scatter (same as MC kernel):**

```
  ATOMIC_MCINC(LAMPORT_RS_BAR) + poll
  MULTIMEM_LD → fuse residual → fuse RMSNorm → MULTIMEM_ST
```

This phase is identical to the standard MC kernel. The difference is in Phase 2.

**Phase 2 — Lamport Polling (replaces AllGather barrier):**

Before this kernel launches, the output buffer `uc_ptr_out` is filled with a poison
sentinel (`0xFFFAFFFA`). If the caller indicates `poisoned == false`, the launcher
first runs a `memset_int` kernel to fill the output.

Instead of a global barrier, each thread polls its own output location:

```
  for each line in full_tensor (not just my slice):
    loop:
      result = volatile_load(uc_ptr_out[line])
      if result.w != 0xFFFAFFFA:
        // The multicast store from Phase 1 has propagated here.
        // Data is ready — no barrier needed.
        if clear_ptr:
          clear_ptr[line].w = 0xFFFAFFFA   // re-poison for next iteration
        break
      // spin until data arrives...
```

### How Lamport Sync Works

1. The caller pre-fills `uc_ptr_out` with `0xFFFAFFFA` (the poison value)
2. Phase 1's `MULTIMEM_ST` writes the reduced result to `mc_ptr_out` (multicast address)
3. That multicast write becomes visible at `uc_ptr_out` (the unicast view of the same
   physical memory on this rank)
4. When a thread reads `uc_ptr_out[line]` and sees the last word is no longer
   `0xFFFAFFFA`, the data has arrived

### Why It's Faster for Small Tensors

Global barriers (`ATOMIC_MCINC` + spin-poll) have a fixed latency (~microseconds)
regardless of data size. For a small tensor, this barrier time dominates the total
operation time. Lamport polling detects data arrival per-element, so there's no
fixed barrier overhead — as soon as the multicast store propagates (which happens
in parallel with the stores themselves), the thread can proceed.

The `clear_ptr` re-poisons a *different* buffer for the next iteration, enabling
ping-pong: the Python layer alternates between two output buffers so that poisoning
overlaps with computation.

### Key Difference from Standard MC

- Uses NVLS2_LAMPORT_* flags (separate from NVLS2_*) so standard and Lamport
  allreduces don't conflict
- SM-sync + iteration counter update happens during Phase 1 (before the Lamport poll),
  not after — this is safe because the Lamport poll is per-element, not per-SM
- No AG_BAR barrier at all — the Lamport poll is the synchronization

---

## Kernel 4: AllGather — Multicast (`userbuffers_ag_mc`)

**C launcher:** `ubnext_allgather_mc` (line 732)
**No template parameters** (not templated)
**When used:** Gathering partitioned data (e.g., after ReduceScatter, or for tensor parallelism)

### Algorithm

```
  cudaGridDependencySynchronize()
  reduce_id = NVLS1_ID + 1

  // Each rank writes its local chunk to the multicast output at its own slot
  // The launcher computes: mcptr_out = mc0ptr + myrank * bytes
  for each line in my_chunk:
    MULTIMEM_ST(uc_ptr_in[line], mc_ptr_out + line)
      → multicast store: all ranks see this write immediately

  // Barrier: wait for all ranks to finish writing
  SM-sync → last SM: ATOMIC_MCINC(NVLS1_BAR) → poll until all ranks done
```

**Result:** After the barrier, every rank's view of the output buffer contains the
concatenation `[rank0_data | rank1_data | ... | rankN_data]`.

### Notes

- Uses NVLS1_* flags (shared with AllToAll, but only one of AllGather/AllToAll is
  active at a time in practice)
- Default launch: 32 SMs, 1024 threads, no CGA clustering
- No fused operations (no residual, no layernorm)

---

## Kernel 5: AllToAll — Unicast (`userbuffers_a2a`)

**C launcher:** `ubnext_alltoall` (line 749)
**No template parameters**
**When used:** Sequence parallelism (each rank sends a different slice to each peer)

### Algorithm

```
  cudaGridDependencySynchronize()
  reduce_id = NVLS1_ID + 1

  // Partition warps across destination ranks
  mydest = globalwarp % RANKS           // which peer this warp writes to
  mywarp = globalwarp / RANKS           // this warp's index among those targeting mydest

  // Compute destination pointer: write into mydest's buffer at myrank's slot
  uc_dst_ptr = commbuff[mydest]         // peer's UC base pointer (from REG0)
  uc_dst_ptr += lineoffset_out + myrank * nlines   // my slot in peer's output

  // Source pointer: the slice of input destined for mydest
  ptr_in_rank = ptr_in + mydest * nlines

  // Copy data directly into peer's memory
  for each line in my_partition:
    uc_dst_ptr[line] = ptr_in_rank[line]   // direct unicast write to peer GPU

  // Barrier: same as AllGather (NVLS1_* flags)
  SM-sync → last SM: ATOMIC_MCINC(NVLS1_BAR) → poll
```

### Why Unicast, Not Multicast?

AllToAll sends **different data to each peer** — rank 0 sends slice A to rank 1 and
slice B to rank 2. Multicast writes the same value to all ranks, so it cannot express
this pattern. The kernel uses direct UC pointer writes (`commbuff[dest]`) instead.

The warp partitioning (`mydest = globalwarp % RANKS`) distributes NVLink traffic
evenly: if there are 32 warps and 8 ranks, each rank gets 4 warps writing to it.

---

## Launcher Functions

Each kernel has a corresponding `extern "C"` launcher that:

1. Computes launch parameters (SM count, thread count, UNROLL factor)
2. Adjusts pointers (adds offsets for flags, per-rank slices, chunking)
3. Sets up `cudaLaunchConfig_t` with CGA/PDL attributes
4. Calls `cudaLaunchKernelExC`

### `split_tokens` Macro (line 595)

Used by the three allreduce launchers. When `hidden_size > 0` (fused-layernorm mode):
- Maps one thread-block to one token's hidden dimension
- `nthreads = hidden_size / 8` (8 = sizeof(uint4) / sizeof(bf16))
- If `nthreads > 1024`, increases `nlines` (UNROLL) and divides threads
- Adjusts per-rank token partitioning for uneven division

When `hidden_size == 0`: uses default 128 threads, treats data as flat byte array.

### Template Dispatch

The MC allreduce launchers select the template parameter at runtime:

```c
// MC kernel: select UNROLL based on nlines computed by split_tokens
call_mc_kernel(1, false);  // if nlines == 1
call_mc_kernel(2, false);  // if nlines == 2
call_mc_kernel(3, false);  // if nlines == 3
call_mc_kernel(4, true);   // fallback (nlines >= 4)

// UC kernel: select RANKS at runtime
call_uc_kernel(2);   // 2 GPUs
call_uc_kernel(4);   // 4 GPUs
call_uc_kernel(8);   // 8 GPUs
```

---

## Summary Table

| # | Kernel | Operation | Transport | Sync Method | Fused Ops | Typical Use |
|---|--------|-----------|-----------|-------------|-----------|-------------|
| 1 | `_mc` | AllReduce | Multicast | Global barrier (RS + AG) | Residual + RMSNorm | Large tensors, >1M elements |
| 2 | `_uc` | AllReduce | Unicast | Global barrier (RS + AG) | Residual only | No multicast HW available |
| 3 | `_mc_lamport` | AllReduce | Multicast | RS barrier + Lamport poll | Residual + RMSNorm | Small tensors, ≤1M elements |
| 4 | `_ag_mc` | AllGather | Multicast | Global barrier | None | Tensor parallelism gather |
| 5 | `_a2a` | AllToAll | Unicast | Global barrier | None | Sequence parallelism |

### TE Dependencies

The only TE-specific code in `ubnext.cu` is:
- `#include <transformer_engine/transformer_engine.h>` (line 3) — unused in practice
- `#include "./common.h"` (line 5) — provides `CUDACHECK` macro, which is also
  redefined locally (line 47)

Both includes can be trivially replaced when extracting to ublib.
