# Hardware Taxonomy & Placement Playbook

Use this reference during **Stage 0 (Hardware Recon)**, **Stage 2 (Placement Plan)**, and **Stage 3 (Roofline Probes)** to adapt the workflow cleanly to any machine.

---

## 1. Universal Hardware Recon Checklist

Gather real measurements and capabilities from the live system before designing kernels, weight layouts, or downloads:

| Dimension | What to Discover | Why It Shapes the Engine |
| :--- | :--- | :--- |
| **Compute Engines** | All GPUs (discrete + integrated), accelerators/NPUs, CPU sockets/cores/core-types (P-core vs. E-core, SMT) | Determines primary engine, heterogeneous options, and thread/NUMA pinning |
| **Native Precisions** | Hardware-accelerated matrix/tensor/dot/SIMD instructions (e.g., FP4/INT4/INT8/FP8/BF16/FP16/BFP16) and accumulator types | Picks the fastest native weight × activation math path; avoids software dequant bottlenecks |
| **Memory Topology** | Unified vs. discrete VRAM, bus width, theoretical bandwidth, NUMA nodes, interconnect bandwidth | Determines whether weight copies are needed and whether devices contend on one bus |
| **Cache Hierarchy** | L1/shared-SRAM per core/CU/SM, L2 size, L3/LLC/SLC size | Sets GEMM tile sizes, bank-conflict stride padding, and cold-cache flush sizes (>4–8× LLC) |
| **Memory Limits & Pools** | Total RAM/VRAM, OS/driver addressable pool caps, coherent vs. non-coherent pools, hugepage/mmap support | Sets safe model + KV budget and prevents silent L2-bypass penalties on shared pools |
| **Storage & Mounts** | Free disk space and I/O speed across mount points | Prevents filling a small root partition when downloading/converting multi-GB checkpoints |
| **Power & Thermals** | Sustained TDP/PPT envelope, boost vs. sustained clocks, AC vs. battery state | Prevents misleading benchmarks and catches shared-power-rail throttling |
| **Toolchains & Baselines** | Native compiler/SDK versions, low-level runtime APIs, vendor BLAS/FlashAttention, installed reference inference engines | Guides custom-vs-vendor kernel choices and apples-to-apples baseline comparisons |

---

## 2. Placement & Strategy by Hardware Class

### A. Discrete Single GPU
- **Regimes:** Single-stream decode is VRAM-bandwidth-bound; prefill and high-batch serving are Tensor/Matrix-Core compute-bound.
- **Weight residency:** Keep all hot weights and KV cache in device VRAM. If the checkpoint exceeds VRAM, prioritize fitting the model via hardware-native quantization before falling back to host offloading.
- **Offloading (only if model exceeds VRAM):** Overlap host-to-device transfers with compute on separate streams; for MoE models, keep shared layers + router + hot experts resident in VRAM and stream cold experts asynchronously.
- **Host/launch efficiency:** Capture decode/verify steps (and bucketed batch sizes for serving) in device execution graphs; keep sampling/top-K on GPU to avoid host-bus logit copies.

### B. Unified-Memory APU / SoC (Shared CPU + GPU [+ Optional NPU/Accelerator])
- **Shared memory bus rule:** Every compute engine shares the same physical DRAM bus.
  - **Decode (bandwidth-bound):** Run exclusively on the highest-bandwidth compute engine (typically the GPU). Do **not** stream weights concurrently on a second engine during decode—shared bus contention typically costs more than it gains.
  - **Prefill (compute-bound):** When prompt chunks are large enough that each engine uses a small fraction of DRAM bandwidth, splitting compute across GPU + auxiliary accelerator (or GPU + CPU matrix engine) over **one shared zero-copy weight copy** can beat single-device prefill.
- **Dual power-regime check (critical on shared-TDP SoCs/laptops):** Always benchmark heterogeneous vs. single-device prefill in **both boost/peak power and sustained/TDP-capped power regimes**. Two engines sharing one power rail can beat single-device under sustained TDP limits while losing to single-device boost (or vice versa); choose the default based on the user's actual sustained regime.
- **Memory pools & cache coherency:** Probe cacheable/non-coherent vs. coherent/fine-grained shared pools on Day 1. Place read-only weights in a cacheable zero-copy pool so GPU L2/LLC caching works at full speed; place cross-device activations/scratch in coherent buffers (or insert explicit cache flush/invalidate barriers).
- **Zero load-time duplication:** On memory-constrained unified systems, never duplicate weights in RAM to repack or concatenate projections at startup—bake the exact layout on disk and map once.
- **Addressable limits:** Verify OS/driver GPU-addressable memory ceilings early so the planned model + KV footprint fits alongside the OS without swapping.

### C. Multi-GPU Node
- **Parallelism selection:**
  - **Tensor Parallelism (TP):** Best for low-latency single-stream decode and prefill when GPUs have fast peer-to-peer interconnects; fuse all-reduce with residual/norm where possible and minimize synchronization points per layer.
  - **Pipeline Parallelism (PP):** Lower communication volume over narrower interconnects, better for high-concurrency throughput than single-stream latency.
  - **Expert Parallelism (EP):** Natural fit for MoE models when combined with all-to-all dispatch overlap.
- **Collective roofline:** Measure actual peer-to-peer / collective latency and bandwidth on exact activation message sizes (`[M, hidden_size]`) during Stage 3 so communication overhead is budgeted honestly.
- **Sharded loading:** Store or stream rank-sharded weight slices directly into each GPU's local VRAM rather than loading a monolithic host copy.

### D. CPU-Only (Desktop, Laptop, or Multi-Socket Server)
- **Compute path:** Target the widest native SIMD/matrix instructions (e.g., wide x86 vector/VNNI/BF16/matrix extensions or ARM dotprod/i8mm/scalable matrix extensions). Block micro-kernels tightly to per-core L1/L2 cache.
- **Thread, core-type & NUMA scaling:** Single-stream decode is DRAM-bandwidth-bound across memory channels—saturation often occurs below total logical threads, and SMT/hyperthreads or mixed efficiency cores frequently regress decode latency. Run a Stage 3 sweep across thread counts, physical vs. SMT cores, P-cores vs. E-cores, and NUMA-local vs. remote allocations; bind threads to the winning physical-core set with NUMA-local or NUMA-sharded weights.
- **Memory & packing:** Pre-pack weights in tile-transposed layout matching the exact register micro-kernel (`Mr × Nr × Kr`, with co-located scales/metadata for L1 locality) so the inner loop executes contiguous vector loads with zero runtime repacking or gather overhead.
- **Overhead control:** Use a persistent spin/barrier thread pool (no per-op thread spawn) and pre-allocated scratch arenas per thread/NUMA node.

---

## 3. Architecture-Specific Placement Considerations

- **Dense Transformers:** Uniform per-layer footprint; straightforward decode roofline (`active_bytes / sustained_BW` for `M=1`).
- **Mixture-of-Experts (MoE):** Decode reads only active experts per token (much higher `tok/s` ceiling than total parameters imply), while prefill and batched serving activate many experts and need grouped GEMMs. Account for router imbalance and active-vs-total memory budgets separately.
- **Hybrid Attention / Sliding-Window / Recurrent / SSM Models:**
  - Keep fixed-size states (sliding-window KV caches, recurrent/SSM states, conv states) in high precision—their memory footprint is tiny and constant regardless of context length.
  - Quantize KV caches only on global/full-attention layers and only when context length or memory pressure warrants it.
- **Multimodal Models:** Keep auxiliary encoders (vision/audio) lazy-mapped and resident only when multimodal inputs are present; offload compute-bound encoder passes to an auxiliary accelerator when available.
- **Speculative Decoding / Multi-Token Prediction (MTP):**
  - Turns bandwidth-bound `M=1` decode into `M=K` skinny-GEMM verification, amortizing weight reads across `K` tokens.
  - Align draft block size `K` to the hardware's native matrix/tile M-dimension (zero padding waste).
  - Keep the drafter on the same device as the target when it consumes target hidden states or shares `lm_head`, avoiding cross-device barriers inside the decode loop.
