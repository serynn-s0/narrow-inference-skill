# Weight Container & Kernel Engineering Reference

Use this reference during **Stage 4 (Weight Layout & Converter)** and **Stage 5 (Kernel & Runtime Build)**.

---

## 1. Hardware- & Precision-Adaptive Weight Layout

Never force a narrow engine into a generic file format that causes lossy re-quantization, load-time repacking copies, or misaligned vector/DMA loads—and conversely, never invent a redundant custom container when direct zero-copy mapping of the source checkpoint already hits roofline.

### Layout Selection Matrix

| Target Hardware & Precision | Recommended On-Disk Layout | Why |
| :--- | :--- | :--- |
| **Unified / Heterogeneous GPU + Accelerator (quantized)** | Versioned binary with **Structure-of-Arrays (SoA)**: quantized weights and metadata/scales (plus optional zero-points/codebooks) as separate **OS-page-aligned** arrays (`4 KiB` / `16 KiB` / `64 KiB` per runtime page size or hardware DMA alignment) | Enables wide coalesced GPU loads, zero-copy `NoCopy`/mmap bindings on every OS/API, and burst accelerator DMA from one shared mapping |
| **Discrete Single GPU (quantized)** | Versioned binary with SoA or hardware-tile-swizzled packed buffers aligned to vector/cache-line boundaries | Eliminates load-time repacking and aligns directly to tensor/matrix register loads |
| **Offloaded GPU + Host (model > VRAM)** | GPU-packed resident/streamed layer segments + pinned host or CPU-tile-packed segments for host-executed layers | Matches each layer's layout to the exact device that executes it |
| **Multi-GPU (TP / EP / PP)** | **Rank-sharded** weight files (or indexed per-rank byte ranges) matching exact tensor/expert/stage splits | Streams directly into each GPU's local VRAM without monolithic host RAM spikes |
| **CPU-Only (quantized or full precision)** | **`Mr × Nr × Kr` tile-transposed** packed blocks matching the SIMD/matrix micro-kernel, with adjacent/co-located scales for L1 locality | Guarantees pure contiguous vector loads and zero gather/repack overhead in inner loops |
| **GPU / Accelerator Full Precision (`FP16`/`BF16`/`FP8`) with standard shapes** | Direct zero-copy mapping of the source checkpoint (e.g., `safetensors`, `GGUF`, or raw binary) when native layout matches vendor BLAS/tensor loads—or a minimal pre-stacked binary if fusing parallel projections gives a measured win | Avoids unnecessary conversion time and duplicate disk usage |

### Universal Container & Converter Rules
1. **Header & integrity:** Versioned magic, architecture/quant metadata, tensor descriptors (shape, dtype, quant mode, group/block size, row stride padding, per-tensor norm/scaling flags, reuse-tier hints when weight reuse is skewed, byte offset/size), lazy-mappable multimodal encoder/projector segment offsets (when enabled), and payload checksum (CRC32/SHA).
2. **Pre-baked anti-aliasing stride padding:** Power-of-2 row byte strides frequently trigger DRAM channel or cache-bank aliasing during GEMV/skinny-GEMM reads, collapsing bandwidth by 2–3×. Measure per-shape bandwidth; pad aliased rows by one cache line (e.g., `+64 B` or `+128 B`) on disk and pass `packed_row_stride_bytes` to kernels.
3. **Pre-stacked projections:** Where architectures apply multiple linear layers to an identical input (e.g., parallel attention or gated-FFN input projections), concatenate them offline to cut launch overhead without load-time RAM spikes.
4. **Streaming conversion AND row-chunked streaming verification:** Stream both conversion and bit-exact verification layer-by-layer / row-chunked (safely resolving tensors whose sub-components span multiple source shards). Never materialize full embedding or vocabulary-output tables in FP32 during verification—row-chunked verification prevents host OOMs while proving **0 bit mismatches**.

---

## 2. Quantization & Hardware-Native Math Regimes

Choose the math regime that matches the checkpoint and native silicon instructions:

### Regime A: Unscaled Floating Point (`FP32` / `FP16` / `BF16`)
- Dispatch directly to native tensor/matrix/SIMD instructions (falling back cleanly to FP32 accumulation/compute on CPUs without native BF16/FP16 vector MACs). Call vendor BLAS/FlashAttention for compute-bound prefill whenever Stage 3 proves it already hits ≥90–95% of roofline; write narrow custom kernels for bandwidth-bound decode, fused epilogues, or non-standard ops.

### Regime B: Block-Scaled / Microscaled Floating Point (`block-FP8`, `MXFP8`, `MXFP4`, `NVFP4`)
- Preserve exact block-scale / shared-exponent geometry (e.g., 1D micro-blocks or 2D weight blocks) and fuse online activation block-quantization with preceding norms/activations so scales propagate directly into native scaled-FP matrix units (or register dequant when hardware lacks native microscaled instructions).

### Regime C: Weight-Only Quantized (`W4A16` / `W8A16` / `W4A32`)
- Unpack and dequantize weights in registers directly into native floating-point MACs without touching shared memory or DRAM.
- Essential when activations have heterogeneous scales or heavy outliers (e.g., concatenated multi-layer features where single-scale activation quantization degrades accuracy), or when hardware lacks native integer matrix units.

### Regime D: Activation-Quantized (`W4A8` / `W8A8`) With Hoisted Zero-Points
For affine quantized weights $w_k = (q_k + \text{offset}_g) \cdot \text{scale}_g$ and dynamic symmetric quantized activations $x_k \approx s_x \cdot x_{q,k}$ over group $g$:

$$\sum_{k \in g} w_k x_k = \text{scale}_g \cdot s_x \cdot \left( \sum_{k \in g} q_k x_{q,k} + \text{offset}_g \cdot \sum_{k \in g} x_{q,k} \right)$$

- Precompute $\sum_{k \in g} x_{q,k}$ **once per activation group** inside the preceding fused norm/activation kernel so the inner MAC loop runs pure native integer dot products with zero per-element zero-point subtraction and one scalar FMA per group. Omit offsets and activation sums for symmetric weights.

### Regime E: Super-Block / LUT / Sub-4-Bit / Ternary & Permuted Quants
- Handle non-uniform lookup-table codes (e.g., IQ/k-means LUTs in register/SIMD shuffles), hierarchical super-block scales (K-quants), 1.58-bit/ternary add-subtract kernels, and permuted group indices (GPTQ `g_idx`—reordering activations or offline-unpermuting weights where mathematically exact) directly without lossy conversion.

### Exact Numerics & Quantization Physics Gate
- **Dialect-neutral numerics fidelity:** Match the checkpoint's exact norm type, bias, weight shift, epsilon, and casting precision; exact activation function; exact positional encoding math; exact attention scaling and output/logit transforms; and exact quantization rounding and scale floors.
- **Quantization physics gate:** Avoid lossy same-bitwidth re-quantization of already-quantized checkpoints unless a faster native hardware instruction delivers a verified net quality + speed win (watching for outlier weight-scale blowup and speculative drafter–target mismatch). Higher precision on sensitive tensors (embedding/output tables, routers, KV projections, boundary layers) is a **quality** lever, not a decode speed lever. Gate every custom quant on quality metrics **and** end-to-end throughput; revert if it does not win cleanly.

---

## 3. Core Kernel, Architecture, Modality & Serving Patterns

### Decode (`M = 1` or Small `M` — Bandwidth-Bound)
- **Objective:** Reach ≥90–95% of the applicable Stage 3 memory bandwidth roofline (cold-cache DRAM for streamed weights, or warm L2/L3/SRAM working-set bandwidth for cache-resident looped cores).
- **Coalescing & load width:** Use widest aligned memory loads; unpack quantized weights in registers with `0` unintended spills.
- **Wave/thread balance:** Use Split-K (with fast reduction epilogue) when output dimension `N` is small relative to `K` (e.g., attention-output or MLP-down projections) or total output tiles cannot saturate all compute units.
- **Kernel fusion:** Fuse adjacent memory-bound chains (`norm + quant/sum`, `gated-activation + quant/sum`, `residual add + norm`, `Q/K/V positional encoding + KV write`) to avoid extra DRAM round-trips.

### Prefill & Batched Compute (`M >> 1` — Compute-Bound)
- Tile across shared memory/L1 and registers; apply XOR or padded shared-memory swizzling against bank conflicts; double-buffer loads against MAC pipelines; eliminate redundant hot-loop transcendentals (precompute frequency/trig tables).

### Attention, MLA & KV Cache
- **Multi-token Q-tiling:** For speculative verification (`M = K`) and prefill (`M >> 1`), tile multiple query tokens against each loaded KV block so KV is never re-streamed or re-dequantized per query token.
- **MLA / compressed KV:** Store compressed latent vectors in the KV cache; use absorbed weight projections at small-batch decode (avoiding full K/V materialization) and materialized projections at compute-bound prefill.
- **Long-context parallelism:** Use Split-KV across sequence length when `M` and head count cannot saturate all compute units.
- **Sliding-window safety:** Size sliding-window ring buffers past `window_size + max_block_size` (e.g., next power of 2 ≥ `window + 2 * block`) so speculative verification and rollback never overwrite live window entries.
- **Conditional KV quantization:** Keep KV in full precision when it fits the memory and bandwidth budget. Only quantize KV when context length or memory envelope requires it; on hybrid models, keep tiny fixed-size window/recurrent states in high precision and quantize only context-scaling global layers (dropping `V` precision before `K` if asymmetric).

### Mixture-of-Experts (MoE) Kernels
- Fuse router top-k softmax/normalization with token-to-expert bucketing/permutation (and unpermutation + weighted combine) to avoid host syncs.
- Use compact active-expert GEMVs at `M = 1` (matching active-bytes roofline) and grouped GEMMs at large `M`/batched serving; overlap shared experts with routed experts (and with all-to-all comms on multi-GPU EP). Pack routed experts contiguously as `[E, N, K]` aligned per expert.

### SSM / Recurrent / Linear-Attention Blocks
- Implement parallel chunked-scan prefill (`M >> 1`) alongside single-step fused state-update decode (`M = 1`), keeping recurrent and short-conv states in high precision.
- If paired with speculative decoding, support lightweight state snapshot/checkpointing or multi-step tree/block updates so rejected tokens roll back cleanly without recomputing from prompt start.

### Looped, Dynamic-Depth & Iterative / Diffusion Execution
- **Weight-reused / looped blocks:** Pin or group looped core weights contiguously to maximize L2/L3/SRAM residency across iterations (using hardware L2 persistence hints where exposed), and implement exact per-step `(layer, loop_step)` vs. shared/overwritten KV and residual-injection semantics verified from the Stage 0 live trace.
- **Dynamic control flow (adaptive early exit / mixture-of-depths):** Capture GPU/accelerator execution graphs **per loop step or block** with a lightweight halt/routing check between captures rather than forcing one monolithic full-pass graph. In batched serving, compact active tokens as requests/tokens halt mid-loop and match the reference model's exact attention semantics for early-exited positions (e.g., carrying forward final state/KV or masking).
- **Non-autoregressive / iterative refinement (e.g., block-diffusion LLMs):** Treat multi-token masked/denoising block steps as compute-bound tiled GEMM + bidirectional block attention over $T$ refinement steps, caching finalized prefix blocks incrementally when supported by the architecture.

### Multimodal Pipelines (When Selected in Stage 1)
- Implement exact media preprocessing (image resize/tile/patchify/normalize, audio resampling/mel-spectrograms) matched to the reference processor.
- Lazy-map encoder/projector weights on demand, run compute-bound encoder passes on the fastest compute engine (or auxiliary accelerator), splice projected embeddings with exact positional IDs (e.g., 2D/3D mRoPE) or cross-attention KV, and wire any native multimodal decoder heads.

### Batched / Multi-User Serving (When Selected in Stage 1)
- **Paged KV & state pools:** Allocate KV memory in fixed-size paged token blocks indexed by per-request block tables (plus slot-indexed recurrent/conv state pools for SSM/hybrid models) to eliminate fragmentation.
- **Continuous iteration-level batching & chunked prefill:** Mix prefill chunks and decode steps in the same scheduler tick so long prompts do not stall active decode users (`ITL` spikes).
- **Ragged batched kernels:** Support packed `[total_tokens, hidden]` activations with cumulative sequence-length offsets (`cu_seqlens`) across positional encoding, attention, and cache updates; add prefix/radix block sharing when prefixes repeat.
- **Bucketed execution graphs (GPU/accelerator):** Capture decode graphs for discrete batch buckets (e.g., `B ∈ {1, 2, 4, 8, 16, 32}`) with masked padding slots.

### Runtime Execution, Sampling & Heterogeneous Teardown
- **GPU/accelerator launch & sampling:** Capture steady-state decode/verify/draft loops in execution graphs/command buffers (or per-step/segmented graphs around dynamic control flow or host-offloaded layers), updating positions/lengths via tiny async device writes; apply any model-specific logit transforms and top-K/argmax on-device (guarding partial-wave/warp uniformity at non-power-of-2 vocab tails, and combining per-rank top-K across ranks when output projections are vocab-sharded).
- **CPU execution:** Run a persistent hybrid spin-then-park thread pool pinned to the winning physical-core/NUMA set with pre-allocated per-thread scratch arenas.
- **Heterogeneous / multi-device hygiene:** Keep accelerator context / program-image reloads at `0` across steady-state layers, separate cached read-only weights from coherent cross-device scratch where non-coherent, and drain all async queues before LIFO unmap/teardown.
