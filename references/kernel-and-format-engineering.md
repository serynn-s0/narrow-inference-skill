# Weight Layout, Quantization Math & Kernel Traps

Use this reference during **Stages 4 and 5**.

---

## 1. Hardware- & Precision-Adaptive Weight Layout

| Target Hardware & Precision | Recommended On-Disk Layout | Why |
| :--- | :--- | :--- |
| **Unified / Heterogeneous GPU + Accelerator (quantized)** | Versioned binary with **SoA** (weights, scales, optional zero-points/codebooks as separate **OS-page-aligned** `4/16/64 KiB` arrays) | Wide coalesced GPU loads, zero-copy `NoCopy`/mmap across OSes, and burst accelerator DMA from one mapping |
| **Discrete Single GPU (quantized)** | Versioned binary with SoA or hardware-tile-swizzled buffers aligned to vector/cache lines | Eliminates load-time repacking; aligns directly to tensor/matrix register loads |
| **Offloaded GPU + Host (model > VRAM)** | GPU-packed resident/streamed segments + pinned host or CPU-tile-packed host-executed segments | Matches each layer's layout to the device executing it |
| **Multi-GPU (TP / EP / PP)** | **Rank-sharded** weight files (or indexed per-rank byte ranges) | Streams straight into each GPU's VRAM without monolithic host RAM spikes |
| **CPU-Only (quantized or full precision)** | **`Mr × Nr × Kr` tile-transposed** blocks matching the register micro-kernel, with adjacent scales | Pure contiguous vector loads and zero gather/repack overhead in inner loops |
| **GPU / Accelerator Full Precision (`FP16`/`BF16`/`FP8`)** | Direct zero-copy source mapping (`safetensors`/`GGUF`/raw) when layout matches native/BLAS loads—or minimal pre-stacked binary if projection fusion wins measurably | Avoids redundant conversion time and duplicate disk usage |

### High-Leverage Container Rules
- **Anti-aliasing stride padding:** Power-of-2 row byte strides frequently cause DRAM-channel/cache-bank aliasing during GEMV/skinny-GEMM, collapsing bandwidth 2–3×. Measure per-shape bandwidth; pad aliased rows by one cache line (`+64 B`/`+128 B`) on disk and pass `packed_row_stride_bytes` to kernels.
- **Pre-stacked projections & metadata:** Concatenate parallel input projections offline to save launches without load-time RAM spikes; store reuse-tier hints (for skewed looped cores), lazy-mappable multimodal offsets, per-tensor norm/quant flags, and payload checksums in the header.
- **Stream BOTH conversion AND verification:** Row-chunk/layer-stream conversion and bit-exact verification (resolving cross-shard tensor splits safely). Never materialize full embedding/vocab tables in FP32 during verification—row-chunked verification prevents host OOMs while proving **0 bit mismatches** on pack/unpack against the target quantized/FP tensors.

---

## 2. Quantization Math & Physics Gate

- **Unscaled FP (`FP32`/`FP16`/`BF16`):** Prefer vendor BLAS/FlashAttention on compute-bound prefill whenever Stage 2 hits ≥90–95% of roofline; fall back cleanly to FP32 on CPUs lacking native BF16/FP16 vector MACs.
- **Block-/Microscaled FP (`block-FP8`, `MXFP8`, `MXFP4`, `NVFP4`):** Preserve exact 1D/2D block-scale geometry and fuse online activation block-quantization with preceding norms/activations.
- **Weight-only (`W4A16`/`W8A16`/`W4A32`):** Unpack/dequantize in registers directly into FP MACs; essential for outlier-heavy or heterogeneous-scale activations (e.g., concatenated multi-layer features) where single-scale activation quant collapses accuracy.
- **Activation-quantized (`W4A8`/`W8A8`) — hoist zero-points out of the inner loop:** For $w_k = (q_k + \text{offset}_g)\cdot\text{scale}_g$ and $x_k \approx s_x \cdot x_{q,k}$,
  $$\sum_{k \in g} w_k x_k = \text{scale}_g \cdot s_x \cdot \left(\sum_{k \in g} q_k x_{q,k} + \text{offset}_g \cdot \sum_{k \in g} x_{q,k}\right)$$
  Precompute $\sum_{k \in g} x_{q,k}$ once per group inside the preceding fused norm/activation kernel so the inner loop executes pure integer MACs plus one scalar FMA per group (omit offset/sum for symmetric weights).
- **Super-block / LUT / Sub-4-bit / Ternary / Permuted:** Unpack K-/IQ-LUTs via register/SIMD shuffles, use add-sub kernels for 1.58-bit/ternary, and handle permuted group indices (GPTQ `g_idx`) by reordering activations or offline-unpermuting weights where exact.
- **Quantization physics gate:** Avoid lossy same-bitwidth re-quantization of already-quantized/QAT checkpoints unless a faster native instruction yields a verified net quality + speed win (watch for outlier weight-scale blowup and drafter–target probability mismatch). Higher precision on sensitive tensors (embeddings, output heads, routers, KV projections, boundary layers) is a **quality** lever, not a decode speed lever (watch output-head byte share on large-vocab or sparse-active models).

---

## 3. Non-Obvious Kernel, Control-Flow & Runtime Traps

- **Decode bandwidth & deterministic Split-K:** Target ≥90–95% of the applicable Stage 2 bandwidth roofline (cold-DRAM for streamed weights; warm L2/L3/SRAM for cache-resident looped cores). Use Split-K when output dimension `N` is small relative to `K` (e.g., attention-output or MLP-down projections) or output tiles under-saturate compute units—always using a **deterministic workspace + reduction epilogue (never non-deterministic `atomicAdd`)** to preserve bit-exact repeatability. Fuse adjacent memory-bound chains (`norm + quant/sum`, `gated-act + quant/sum`, `residual + norm`, `positional + KV write`).
- **Prefill & attention traps:** Chunk long prefills (even single-stream) to bound activation workspace memory. Eliminate bank conflicts via XOR/padded shared-memory swizzling and precompute trig/frequency tables (no redundant hot-loop transcendentals). Tile multiple query tokens against each KV block during speculative verify (`M=K`) and prefill so KV is never re-streamed per Q token; use Split-KV for long contexts. Size sliding-window ring buffers `≥ window + 2 * block` so speculative rollback never overwrites live window tokens. Keep KV unquantized when it fits; when quantizing, keep fixed-size window/recurrent states high-precision and drop `V` precision before `K` if asymmetric.
- **Architecture-specific traps:**
  - **MoE:** Pack routed experts contiguously `[E, N, K]` and keep router top-k + token permutation on-device to avoid host syncs.
  - **SSM / Recurrent:** Keep recurrent/conv states high-precision and support lightweight state checkpointing/rollback when paired with speculative decoding.
  - **Looped / Adaptive-Depth / Diffusion:** Pin reused core weights for L2/SRAM residency, match Stage 0 traced `(layer, loop_step)` vs. shared KV semantics, capture execution graphs **per step/block** around dynamic early-exit/routing branches, compact active tokens in batched adaptive-depth serving, and treat block-diffusion denoising steps as compute-bound tiled GEMM + bidirectional block attention.
  - **Batched serving (layer in only after core is green):** Paged block-table KV (plus slot-indexed SSM/conv state pools), continuous iteration-level batching with chunked prefill and `cu_seqlens` ragged attention, and bucketed decode graphs (`B ∈ {1, 2, 4, 8, ...}`).
- **Launch, sampling & teardown:** Capture steady-state GPU/accelerator loops in execution graphs/command buffers (segmented around dynamic/offloaded boundaries); run model-specific logit transforms and top-K/argmax on-device (guarding partial-warp uniformity on non-power-of-2 vocab tails, and combining per-rank top-K when vocab-sharded). Keep accelerator context/program-image reloads at `0` in steady state, and drain all async queues before LIFO unmap/teardown.
