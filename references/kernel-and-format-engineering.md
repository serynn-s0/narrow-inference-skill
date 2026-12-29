# Weight Container & Kernel Engineering Reference

Use this reference during **Stage 4 (Packed Weight Format)** and **Stage 5 (Kernel & Runtime Build)**.

---

## 1. Designing a Hardware-Tailored Weight Container

Avoid forcing a narrow engine to parse general-purpose container formats at runtime if doing so causes lossy re-quantization, load-time repacking copies, or misaligned DMA/vector loads.

### Core Container Properties
1. **Versioned Header + Tensor Table:** Fixed magic, version, architecture/quant metadata, tensor descriptors (name/ID, shape, dtype, quant mode, group size, stride padding, per-tensor norm shift/eps flags, byte offset, byte size), and a full payload checksum (CRC32/SHA).
2. **Structure-of-Arrays (SoA) Separation:** Store `weight_packed`, `weight_scale`, and `weight_offset` (if affine) as separate contiguous arrays rather than interleaved per-block structs. Separate arrays allow wide coalesced vector loads on GPUs/CPUs and burst DMA transfers on accelerators.
3. **Page & Vector Alignment:** Align every tensor array to the largest required boundary (typically 4096 B page boundary for mmap/DMA, plus cache-line/vector alignment).
4. **Pre-Baked Stride Padding (Anti-Aliasing):**
   - Power-of-2 row byte strides (e.g., `2048 B`, `4096 B`) frequently trigger DRAM channel or cache-bank aliasing during skinny-GEMM and GEMV reads, collapsing bandwidth by 2–3×.
   - Measure per-shape bandwidth during Stage 3/5; when a projection exhibits power-of-2 stride aliasing, pad its row stride by one cache line (e.g., `+64 B` or `+128 B`) directly in the on-disk container and pass `packed_row_stride_bytes` to the kernel.
5. **Pre-Stacked Projections:** Concatenate matrices that share an identical input activation (`Q/K/V`, `Q/K/V/gate`, `gate/up`) offline during conversion to reduce kernel launch count and avoid temporary RAM copies at load time.
6. **Streaming, Memory-Bounded Conversion & Bit-Exact Verification:**
   - Stream source shards row-by-row or layer-by-layer so conversion never spikes host RAM beyond a small working buffer.
   - Handle tensors whose sub-components (e.g., packed weights vs. scales/offsets) are split across different source shard files.
   - Verify **0 bit mismatches** (or exact tolerance for intentional quantization) against the source checkpoint's reference dequantization, and test loading directly into the target runtime's memory pool.

---

## 2. Quantization & Hardware-Native Algebraic Tricks

### Hoisting Affine Zero-Points Out of the Inner Loop
For affine quantized weights $w_k = (q_k + \text{offset}_g) \cdot \text{scale}_g$ and dynamic symmetric quantized activations $x_k \approx s_x \cdot x_{q,k}$ over group $g$:

$$\sum_{k \in g} w_k x_k = \text{scale}_g \cdot s_x \cdot \left( \sum_{k \in g} q_k x_{q,k} + \text{offset}_g \cdot \sum_{k \in g} x_{q,k} \right)$$

- Precompute $\sum_{k \in g} x_{q,k}$ **once per activation group** inside the preceding fused norm/activation kernel.
- The inner MAC loop executes pure native integer/matrix dot products on $q_k x_{q,k}$ with zero per-element zero-point subtraction, adding just one scalar FMA per group.
- For symmetric weights ($\text{offset}_g = 0$), drop the offset array and activation-sum term completely.

### Exact Norm & Activation Numerics
- Audit the reference implementation for exact precision casting: e.g., whether shifted RMSNorm computes `bf16(w + 1)` vs. `fp32(w + 1)`, whether pre-norm and post-norm use different `eps`, and whether the final norm or auxiliary modules omit the `+1` shift.
- Preserve exact quantization rounding (round-to-nearest-even, clamp ranges, minimum scale floor) and exact logit scaling / softcapping.

### Custom Quantization Discipline (When Needed)
- Only quantize from full precision if the checkpoint is not already in a hardware-aligned low-precision format (or if the user explicitly asks for a smaller/faster trade-off).
- Protect outlier-sensitive pathways (e.g., smoothing/rotation transforms like SmoothQuant/Hadamard folded cleanly into preceding norms, keeping embeddings/final head/tiny KV projections/router weights in higher precision when they are a tiny fraction of total bytes).
- **Mandatory gate:** Compare any custom quant against both full precision and any official quantized checkpoint on KLD, perplexity, downstream sanity checks, speculative acceptance rate (if applicable), and end-to-end speed. Revert if it does not win cleanly.

---

## 3. Core Kernel Engineering Patterns

### Decode (`M = 1` or Small `M` — Bandwidth-Bound)
- **Objective:** Reach ≥90–95% of Stage 3 measured cold-cache sustained memory bandwidth.
- **Coalescing & load width:** Use the widest aligned memory transactions supported by the hardware; unpack quantized nibbles/bytes in registers with bit shifts/masks and zero shared-memory spills.
- **Occupancy & wave-tail balance:** Avoid small grid counts that leave compute units idle on the last wave. Use Split-K (with a fast reduction epilogue) for shapes with small output dimension `N` and large `K` (e.g., `down_proj`, `o_proj`, `lm_head`).
- **Kernel fusion:** Fuse `RMSNorm + dynamic quant + group sum`, `SwiGLU/GeGLU + dynamic quant + group sum`, `residual add + norm`, and `Q/K/V RoPE + KV write` so intermediate activations stay in registers/cache instead of round-tripping to DRAM.

### Prefill & Batched Serving (`M >> 1` — Compute-Bound)
- **Objective:** Maximize native matrix/tensor/SIMD utilization and cache reuse.
- **Blocking & swizzling:** Tile across L1/shared memory and registers; apply XOR or padded shared-memory swizzling to eliminate bank conflicts; double-buffer loads against MAC pipelines.
- **Zero register spills:** Inspect compiler assembly/metadata (`0` scratch/stack spills on hot GPU/accelerator kernels). Register spilling silently destroys both bandwidth and compute utilization.

### Attention & KV Cache
- **Avoid redundant KV reloads:** For multi-token verification (`M = K`) or prefill (`M >> 1`), tile multiple query tokens together against each loaded KV block rather than re-streaming and re-dequantizing KV per query token.
- **Long-context parallelism:** Use Split-KV (FlashDecoding style) across sequence length when `M` and head count are too small to saturate all compute units.
- **Sliding-window safety:** Size sliding-window ring buffers with headroom beyond `window_size + max_block_size` (e.g., next power of 2 ≥ `window + 2 * block`) so speculative verification and rollback never overwrite active window tokens.
- **Mixed KV precision:** Keep fixed-window KV layers in high precision (FP16/BF16); quantize global full-context KV layers (with runtime option between higher-accuracy 8-bit and higher-capacity 4-bit, dropping V precision before K if asymmetric).

### Execution Graphs, On-Device Sampling & Teardown
- **Execution graphs / command buffers:** Capture steady-state decode, verify, and draft loops into device execution graphs (using device-side position/length metadata updated via tiny async writes) to eliminate per-kernel host launch overhead.
- **On-device top-K / argmax:** Reduce `[M, vocab_size]` logits on-device (e.g., two-stage parallel top-K + softcap) and transfer only `top_k` pairs to the host instead of megabytes of raw logits every step.
- **Warp/vector uniformity:** Guard tail iterations carefully so partial waves/warps never deadlock or mis-reduce at non-power-of-2 dimensions (like vocabulary sizes).
- **Heterogeneous / multi-device discipline:**
  - Keep program/context/firmware switches at **0** across steady-state layers (pre-warm and group compatible dispatches).
  - Synchronize async queues explicitly before releasing or unmapping shared memory (strict LIFO teardown).
  - Verify warm-cache coherency across producer/consumer engines explicitly (do not rely on cold-boot coincidence).
