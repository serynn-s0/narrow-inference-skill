# Weight Container & Kernel Engineering Reference

Use this reference during **Stage 4 (Weight Layout & Converter)** and **Stage 5 (Kernel & Runtime Build)**.

---

## 1. Hardware- & Precision-Adaptive Weight Layout

Never force a narrow engine into a generic file format that causes lossy re-quantization, load-time repacking copies, or misaligned vector/DMA loads—and conversely, never invent a redundant custom container if direct zero-copy `safetensors` mmap already hits roofline.

### Layout Selection Matrix

| Target Hardware & Precision | Recommended On-Disk Layout | Why |
| :--- | :--- | :--- |
| **Unified / Heterogeneous GPU + Accelerator (quantized)** | Versioned binary with **Structure-of-Arrays (SoA)** (`weight_packed`, `weight_scale`, `weight_offset` as separate 4096 B page-aligned arrays) | Enables wide coalesced GPU loads and burst accelerator DMA from one shared zero-copy mapping |
| **Discrete Single GPU (quantized)** | Versioned binary with SoA or hardware-tile-swizzled packed buffers aligned to vector/cache-line boundaries | Eliminates load-time repacking and aligns directly to tensor/matrix register loads |
| **Multi-GPU (TP / EP / PP)** | **Rank-sharded** weight files (or indexed per-rank byte ranges) matching exact tensor/expert splits | Streams directly into each GPU's local VRAM without monolithic host RAM spikes |
| **CPU-Only (quantized or full precision)** | **`Mr × Nr × Kr` tile-transposed** packed blocks matching the SIMD/matrix micro-kernel, with adjacent/co-located scales for L1 locality | Guarantees pure contiguous vector loads and zero gather/repack overhead in inner loops |
| **Full-Precision (`FP16`/`BF16`/`FP8`) with standard shapes** | Direct zero-copy `safetensors` mmap (or minimal pre-stacked binary if fusing `Q/K/V` and `gate/up` yields measurable launch/BW wins) | Avoids unnecessary conversion time and duplicate disk usage |

### Universal Container & Converter Rules
1. **Header & integrity:** Versioned magic, architecture/quant metadata, tensor descriptors (shape, dtype, quant mode, group size, row stride padding, per-tensor norm shift/eps flags, byte offset/size), and payload checksum (CRC32/SHA).
2. **Pre-baked anti-aliasing stride padding:** Power-of-2 row byte strides (e.g., `2048 B`, `4096 B`) frequently trigger DRAM channel or cache-bank aliasing during GEMV/skinny-GEMM reads, collapsing bandwidth by 2–3×. Measure per-shape bandwidth; pad aliased rows by one cache line (e.g., `+64 B` or `+128 B`) on disk and pass `packed_row_stride_bytes` to kernels.
3. **Pre-stacked projections:** Concatenate projections sharing an input (`Q/K/V`, `Q/K/V/gate`, `gate/up`) offline to cut launch overhead without load-time concatenation RAM spikes.
4. **Streaming conversion AND row-chunked streaming verification:** Stream both conversion and bit-exact verification layer-by-layer / row-chunked (safely resolving tensors whose sub-components span multiple source shards). Never materialize full `embed_tokens` or `lm_head` matrices in FP32 during verification—row-chunked verification prevents host OOMs while still proving **0 bit mismatches**.

---

## 2. Quantization & Hardware-Native Math Regimes

Choose the math regime that matches the checkpoint and native silicon instructions:

### Regime A: Native Full / Low-Bit Floating Point (`FP16` / `BF16` / `FP8` / `FP4`)
- Dispatch directly to native tensor/matrix/SIMD instructions. Call vendor BLAS/FlashAttention for compute-bound prefill whenever Stage 3 proves it already reaches ≥90–95% of roofline; write narrow custom kernels for bandwidth-bound decode, fused epilogues, or non-standard ops.

### Regime B: Weight-Only Quantized (`W4A16` / `W8A16` / `W4A32`)
- Unpack and dequantize weights in registers directly into native `FP16`/`BF16`/`FP32` MACs without touching shared memory or DRAM.
- Essential when activations have wide dynamic range or unnormalized multi-scale taps (e.g., concatenated multi-layer hidden states in speculative drafters, where naive single-`amax` INT8 activation quantization can silently collapse acceptance rates), or when hardware lacks native integer matrix units.

### Regime C: Activation-Quantized (`W4A8` / `W8A8`) With Hoisted Zero-Points
For affine quantized weights $w_k = (q_k + \text{offset}_g) \cdot \text{scale}_g$ and dynamic symmetric quantized activations $x_k \approx s_x \cdot x_{q,k}$ over group $g$:

$$\sum_{k \in g} w_k x_k = \text{scale}_g \cdot s_x \cdot \left( \sum_{k \in g} q_k x_{q,k} + \text{offset}_g \cdot \sum_{k \in g} x_{q,k} \right)$$

- Precompute $\sum_{k \in g} x_{q,k}$ **once per activation group** inside the preceding fused norm/activation kernel so the inner MAC loop runs pure native integer dot products with zero per-element zero-point subtraction and just one scalar FMA per group.
- For symmetric weights ($\text{offset}_g = 0$), omit the offset array and activation-sum term completely.

### Exact Numerics & Quantization Physics Gate
- **Exact norm/activation fidelity:** Match reference precision casting (`bf16(w + 1)` vs. `fp32(w + 1)`), distinct pre-/post-norm `eps`, unshifted final/auxiliary norms, rounding modes (round-to-nearest-even), scale floors, and logit softcapping/multipliers.
- **Quantization physics gate (before attempting custom requantization):**
  - If an official QAT checkpoint already sits near the native bit-width floor (e.g., ~4.1–4.5 bpw), same-bitwidth PTQ (such as dropping zero-points) buys at most a tiny bandwidth gain while risking outlier weight-scale blowup (especially with unclamped smoothing factors) and **drafter–target probability mismatch** if paired with a speculative drafter.
  - Keeping sensitive tensors (`embed_tokens`, `lm_head`, `K/V`, routers, boundary layers) at higher precision is a **quality** lever, not a decode speed lever.
  - Gate every custom quant on KLD, perplexity, speculative acceptance rate (if applicable), **and** measured end-to-end throughput; revert any quant that does not win cleanly.

---

## 3. Core Kernel, Architecture & Serving Patterns

### Decode (`M = 1` or Small `M` — Bandwidth-Bound)
- **Objective:** Reach ≥90–95% of Stage 3 measured cold-cache sustained memory bandwidth.
- **Coalescing & load width:** Use widest aligned memory loads; unpack quantized weights in registers with shifts/masks and `0` spills.
- **Wave/thread balance:** Use Split-K (with fast reduction epilogue) when output dimension `N` is small and `K` is large (`down_proj`, `o_proj`, `lm_head`) to eliminate tail-wave underutilization.
- **Kernel fusion:** Fuse `RMSNorm + quant/sum`, `SwiGLU/GeGLU + quant/sum`, `residual add + norm`, and `Q/K/V RoPE + KV write` to avoid extra DRAM round-trips.

### Prefill & Batched Compute (`M >> 1` — Compute-Bound)
- Tile across shared memory/L1 and registers; apply XOR or padded shared-memory swizzling against bank conflicts; double-buffer loads against MAC pipelines; enforce `0` unintended spills and zero hot-loop transcendentals (precompute frequency/trig tables).

### Attention & KV Cache
- **Multi-token Q-tiling:** For speculative verification (`M = K`) and prefill (`M >> 1`), tile multiple query tokens against each loaded KV block so KV is never re-streamed or re-dequantized per query token.
- **Long-context parallelism:** Use Split-KV across sequence length when `M` and head count cannot saturate all compute units.
- **Sliding-window safety:** Size sliding-window ring buffers past `window_size + max_block_size` (e.g., next power of 2 ≥ `window + 2 * block`) so speculative verification and rollback never overwrite live window entries.
- **Conditional KV quantization:** Keep KV in `FP16`/`BF16` when it fits the memory and bandwidth budget. Only quantize KV when context length or memory envelope requires it; on hybrid models, keep tiny fixed-size window/recurrent states in high precision and quantize only context-scaling global layers (dropping `V` precision before `K` if asymmetric).

### Mixture-of-Experts (MoE) Kernels
- **Routing & permutation:** Fuse router top-k softmax/normalization with token-to-expert index bucketing/permutation (and unpermutation + weighted combine) to avoid host syncs.
- **Regime split:** Use compact active-expert GEMVs at `M = 1` (reading only active expert weights, matching the active-bytes roofline) and grouped GEMMs at large `M`/batched serving; overlap shared-expert execution with routed experts (and with all-to-all comms on multi-GPU EP).
- **Packing:** Store routed experts contiguously as `[E, N, K]` aligned per expert so dynamic pointer indexing stays coalesced.

### SSM / Recurrent / Linear-Attention Blocks
- **Regime split:** Implement chunked-scan / parallel-chunk prefill (`M >> 1`) alongside single-step fused state-update decode (`M = 1`), keeping recurrent and short-conv states in FP32/high precision.
- **Speculative rollback:** If paired with speculative decoding, support lightweight state snapshot/checkpointing or multi-step tree/block state updates so rejected draft tokens roll back state cleanly without recomputing from prompt start.

### Batched / Multi-User Serving (When Selected in Stage 1)
- **Paged / block-table KV cache:** Allocate KV memory in fixed-size token blocks indexed by per-request block tables to eliminate fragmentation and enable high concurrency.
- **Continuous iteration-level batching & chunked prefill:** Mix prefill chunks and decode steps in the same scheduler tick so long prompts do not stall active decode users (`ITL` spikes).
- **Ragged / variable-length batched kernels:** Support packed `[total_tokens, hidden]` activations with cumulative sequence-length offsets (`cu_seqlens`) across RoPE, attention, and KV append; add prefix/radix KV block sharing when system prompts repeat across requests.
- **Bucketed execution graphs (GPU/accelerator):** Capture decode graphs for discrete batch buckets (e.g., `B ∈ {1, 2, 4, 8, 16, 32}`) with masked padding slots so batched serving runs without host launch overhead.

### Runtime Execution, Sampling & Heterogeneous Teardown
- **GPU/accelerator launch & sampling:** Capture steady-state decode/verify/draft loops in execution graphs/command buffers (updating positions/lengths via tiny async device writes); run two-stage parallel top-K + softcap on-device (guarding partial-wave/warp uniformity at non-power-of-2 vocab tails) so only `top_k` pairs cross the bus.
- **CPU execution:** Run a persistent spin/barrier thread pool pinned to the winning physical-core/NUMA set with pre-allocated per-thread scratch arenas.
- **Heterogeneous / multi-device hygiene:** Keep accelerator context / program-image reloads at `0` across steady-state layers, separate cacheable read-only weights from coherent cross-device scratch, and drain all async queues before LIFO unmap/teardown.
