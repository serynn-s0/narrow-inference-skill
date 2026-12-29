# Hardware Taxonomy & Placement Playbook

Use this reference during **Stage 0 (Hardware Recon)**, **Stage 2 (Placement Plan)**, and **Stage 3 (Roofline Probes)** to adapt the workflow cleanly to any machine.

---

## 1. Universal Hardware Recon Checklist

Gather real measurements and capabilities from the live system before designing kernels, weight layouts, or downloads:

| Dimension | What to Discover | Why It Shapes the Engine |
| :--- | :--- | :--- |
| **Compute Engines** | All GPUs (discrete + integrated), accelerators/NPUs, CPU sockets/cores/core-types (P-core vs. E-core, SMT) | Determines primary engine, heterogeneous options, and thread/NUMA pinning |
| **Native Precisions** | Hardware-accelerated matrix/tensor/dot/SIMD instructions (`FP32`/`FP16`/`BF16`/`FP8`/`FP4`/`MXFP`/block-scaled FP/`INT8`/`INT4`) and accumulator types | Picks the fastest native weight × activation math path; avoids software dequant bottlenecks |
| **Memory Topology** | Unified vs. discrete VRAM, bus width, theoretical bandwidth, NUMA nodes, device/host interconnect bandwidth | Determines whether weight copies are needed and whether devices contend on one bus |
| **Cache Hierarchy** | L1/shared-SRAM per core/CU/SM, L2 size, L3/LLC/SLC size | Sets GEMM tile sizes, bank-conflict stride padding, and cold-cache flush sizes (>4–8× LLC) |
| **Memory Limits & Pools** | Total RAM/VRAM, runtime OS page size (`4 KiB`/`16 KiB`/`64 KiB`), addressable pool caps, platform memory pools (private/local, shared/coherent, pinned host, hugepages) | Sets safe model + KV budget, zero-copy alignment, and prevents cache-bypass penalties |
| **Storage & Mounts** | Free disk space and I/O speed across volumes/mount points | Prevents filling a small system partition when downloading/converting multi-GB checkpoints |
| **Power & Thermals** | Sustained power/thermal (TDP) envelope, boost vs. sustained clocks, AC vs. battery state | Prevents misleading benchmarks and catches shared-power-rail throttling |
| **Toolchains & Baselines** | Native compiler/SDK versions, low-level runtime APIs, vendor BLAS/FlashAttention, installed reference engines or frameworks | Guides custom-vs-vendor kernel choices and apples-to-apples baseline comparisons |

---

## 2. Placement & Strategy by Hardware Class

### A. Discrete Single GPU
- **Regimes:** Bandwidth-bound steps (e.g., `M=1` autoregressive decode) are VRAM-bandwidth-bound; compute-bound steps (e.g., prefill, high-batch serving, or multi-token iterative block generation) are Tensor/Matrix-Core compute-bound.
- **Weight residency:** Keep all hot weights and KV/state caches in device VRAM. If the checkpoint exceeds VRAM, offer/evaluate fitting the model via hardware-native quantization before falling back to host offloading.
- **Offloading (when model exceeds VRAM):**
  - **Dense / hybrid / SSM models:** Pin hot layers and states in VRAM and split remaining layers onto host memory—either streaming pinned weights over the host interconnect overlapped with compute, or executing cold layers on CPU when interconnect bandwidth is slower than CPU DRAM bandwidth. Capture segmented GPU graphs around host-executed boundaries.
  - **MoE models:** Keep shared layers, routers, and hot experts resident in VRAM while streaming cold experts asynchronously or executing cold experts on CPU.
- **Host/launch efficiency:** Capture decode/verify steps (and bucketed batch sizes for serving) in device execution graphs; run logit transforms and top-K/argmax on-device to avoid host-bus logit copies.

### B. Unified-Memory APU / SoC (Shared CPU + GPU [+ Optional NPU/Accelerator])
- **Shared memory bus rule:** Every compute engine shares the same physical DRAM bus.
  - **Bandwidth-bound steps (e.g., `M=1` autoregressive decode):** Run exclusively on the highest-bandwidth compute engine (typically the GPU). Do **not** stream weights concurrently on a second engine during bandwidth-bound decode—shared bus contention typically costs more than it gains.
  - **Compute-bound steps (e.g., prefill, high-batch serving, or multi-token block generation):** When chunks/blocks are large enough that each engine uses a small fraction of DRAM bandwidth, splitting compute across GPU + auxiliary accelerator (or GPU + CPU matrix engine) over **one shared zero-copy weight copy** can beat single-device execution.
- **Dual power-regime check (critical on shared-TDP SoCs/laptops):** Always benchmark heterogeneous vs. single-device prefill in **both boost/peak power and sustained/TDP-capped power regimes**. Two engines sharing one power rail can beat single-device under sustained TDP limits while losing to single-device boost (or vice versa); choose the default based on the user's actual sustained regime.
- **Platform memory pools & coherency:** Probe whichever pools the platform exposes (e.g., private/device-local vs. shared/hardware-coherent on Metal, or cacheable non-coherent vs. coherent shared pools on discrete/HSA unified runtimes). Place read-only weights in the highest-caching zero-copy pool so GPU L2/LLC works at full speed; place cross-device activations/scratch in coherent buffers (or insert explicit cache flush/invalidate barriers when non-coherent).
- **Zero load-time duplication:** On memory-constrained unified systems, never duplicate weights in RAM to repack or concatenate projections at startup—bake the exact layout on disk aligned to the OS page size (`4 KiB`/`16 KiB`/`64 KiB`) and map once.
- **Addressable limits:** Verify OS/driver GPU-addressable memory ceilings early so the planned model + KV footprint fits alongside the OS without swapping.

### C. Multi-GPU Node
- **Parallelism selection:**
  - **Data Parallelism (DP) / DP + TP:** Often highest throughput for batched multi-user serving whenever a model fits on fewer GPUs than the node provides (replicate across DP groups rather than over-sharding TP).
  - **Tensor Parallelism (TP):** Best for low-latency single-stream decode and prefill when GPUs have fast peer-to-peer interconnects; fuse all-reduce with residual/norm where possible and minimize synchronization points per layer.
  - **Pipeline Parallelism (PP):** Lower communication volume over narrower interconnects, better for high-concurrency throughput than single-stream latency.
  - **Expert Parallelism (EP):** Natural fit for MoE models when combined with all-to-all dispatch overlap.
- **Collective roofline:** Measure actual peer-to-peer / collective latency and bandwidth on exact activation message sizes (`[M, hidden_size]`) during Stage 3 so communication overhead is budgeted honestly.
- **Sharded loading:** Store or stream rank-sharded weight slices directly into each GPU's local VRAM rather than loading a monolithic host copy.

### D. CPU-Only (Desktop, Laptop, or Multi-Socket Server)
- **Compute path:** Target the widest native SIMD/matrix instructions (wide x86 vector/VNNI/BF16/matrix extensions or ARM dotprod/i8mm/scalable matrix extensions, with clean FP32 compute fallback on CPUs lacking native BF16/FP16 vector MACs). Block micro-kernels tightly to per-core L1/L2 cache.
- **Thread, core-type & NUMA scaling:** Single-stream decode is DRAM-bandwidth-bound across memory channels—saturation often occurs below total logical threads, and SMT/hyperthreads or mixed efficiency cores frequently regress decode latency. Run a Stage 3 sweep across thread counts, physical vs. SMT cores, P-cores vs. E-cores, and NUMA-local vs. remote allocations; bind threads to the winning physical-core set with NUMA-local or NUMA-sharded weights.
- **Memory & packing:** Pre-pack weights in tile-transposed layout matching the exact register micro-kernel (`Mr × Nr × Kr`, with co-located scales/metadata for L1 locality) so inner loops execute contiguous vector loads with zero runtime repacking or gather overhead.
- **Overhead control:** Use a persistent hybrid spin-then-park thread pool (spin during active forward passes, park when idle so servers do not burn 100% CPU or throttle between requests) with pre-allocated scratch arenas per thread/NUMA node.

---

## 3. Architecture-Specific Placement Considerations

- **Dense Transformers:** Uniform per-layer footprint; straightforward decode roofline (`active_bytes / sustained_BW` for `M=1`).
- **Multi-Head Latent Attention (MLA) / Compressed-KV Models:** Store only compressed latent KV vectors in cache to shrink long-context memory and decode KV bandwidth dramatically; absorb up-projection matrices into `Q`/`O` during bandwidth-bound decode while using materialized projections during compute-bound prefill.
- **Mixture-of-Experts (MoE):** Decode reads only active experts per token (higher `tok/s` ceiling than total parameters imply), while prefill and batched serving activate many experts and need grouped GEMMs. Account for router imbalance and active-vs-total memory budgets separately.
- **Hybrid Attention / Sliding-Window / Recurrent / SSM Models:**
  - Keep fixed-size states (sliding-window KV caches, recurrent/SSM states, conv states) in high precision—their memory footprint is tiny and constant regardless of context length.
  - Quantize KV caches only on global/full-attention layers and only when context length or memory pressure warrants it.
- **Looped / Recurrent-Depth, Dynamic-Depth & Iterative / Diffusion Models:**
  - **Cache-resident weight reuse:** When a small core block iterates $R\times$ per token, unique core weights may fit inside L2/L3/SLC or on-chip SRAM—pin high-reuse core weights in the fastest memory tier (VRAM, L2 persistence window, SRAM, or local NUMA node) while once-per-step embeddings/prelude/coda live in slower tiers if memory is tight, and benchmark against warm-cache ceilings rather than cold-DRAM bandwidth alone.
  - **State-bandwidth flip:** If each loop iteration maintains its own KV cache, total KV traffic scales with $R \times \text{seq\_len}$ and decode becomes KV-bandwidth-bound much earlier than in a standard transformer.
  - **Compute-bound generation:** Iterative block-diffusion or multi-token refinement models run bidirectional block passes over $T$ denoising steps—treat generation as tiled compute-bound GEMM/attention rather than `M = 1` memory-bound decode.
- **Multimodal Models (Vision / Audio / Omni):** Keep auxiliary encoders/decoders lazy-mapped and resident only when multimodal inputs are present; offload compute-bound encoder passes to an auxiliary accelerator when available.
- **Speculative Decoding / Multi-Token Prediction (MTP):**
  - Turns bandwidth-bound `M=1` decode into `M=K` skinny-GEMM verification, amortizing weight reads across `K` tokens.
  - Align draft block size `K` to the hardware's native matrix/tile M-dimension (zero padding waste).
  - Keep any separate drafter or MTP head on the same device as the target when it consumes target hidden states or shares output weights, avoiding cross-device barriers inside the decode loop.
