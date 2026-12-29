# Hardware Taxonomy & Placement Playbook

Use this reference during **Stage 0 (Hardware Recon)**, **Stage 2 (Placement Plan)**, and **Stage 3 (Roofline Probes)** to adapt the workflow cleanly to any machine.

---

## 1. Universal Hardware Recon Checklist

Gather real measurements and capabilities from the live system before designing kernels or weight layouts:

| Dimension | What to Discover | Why It Shapes the Engine |
| :--- | :--- | :--- |
| **Compute Engines** | All GPUs (discrete + integrated), accelerators/NPUs, CPU sockets/cores, thread topology | Determines primary engine, heterogeneous options, and thread/NUMA pinning |
| **Native Precisions** | Hardware-accelerated matrix/tensor/dot/SIMD instructions (e.g., FP4/INT4/INT8/FP8/BF16/FP16/BFP16) and accumulator types | Picks the fastest native weight × activation math path; avoids software dequant bottlenecks |
| **Memory Topology** | Unified vs. discrete VRAM, bus width, theoretical bandwidth, NUMA nodes, interconnect bandwidth | Determines whether weight copies are needed and whether devices contend on one bus |
| **Cache Hierarchy** | L1/shared-SRAM per core/CU/SM, L2 size, L3/LLC/SLC size | Sets GEMM tile sizes, bank-conflict stride padding, and cold-cache flush sizes (>2–4× LLC) |
| **Memory Limits & Pools** | Total RAM/VRAM, OS/driver addressable pool caps, coherent vs. non-coherent pools, hugepage/mmap support | Sets safe model + KV budget and prevents silent L2-bypass penalties on shared pools |
| **Power & Thermals** | Sustained TDP/PPT envelope, boost vs. sustained clocks, AC vs. battery state | Prevents misleading benchmarks caused by thermal or power throttling |
| **Toolchains & Baselines** | Native compiler/SDK versions, low-level runtime APIs, vendor BLAS, installed reference inference engines | Enables zero-bloat builds and apples-to-apples baseline comparisons |

---

## 2. Placement & Strategy by Hardware Class

### A. Discrete Single GPU
- **Regimes:** Single-stream decode is VRAM-bandwidth-bound; prefill and high-batch serving are Tensor/Matrix-Core compute-bound.
- **Weight residency:** Keep all hot weights and KV cache in device VRAM. If the checkpoint exceeds VRAM, prioritize fitting the model via hardware-native quantization before falling back to host offloading.
- **Offloading (only if model exceeds VRAM):** Overlap PCIe transfers with compute on separate streams; for MoE models, keep shared layers + router + hot experts resident in VRAM and stream cold experts asynchronously.
- **Host/launch efficiency:** Capture decode/verify steps in device execution graphs; keep sampling/top-K on GPU to avoid PCIe logit copies.

### B. Unified-Memory APU / SoC (Shared CPU + GPU [+ Optional NPU/Accelerator])
- **Golden rule:** Every compute engine shares the same physical DRAM bus.
  - **Decode (bandwidth-bound):** Run exclusively on the highest-bandwidth compute engine (typically the GPU). Do **not** stream weights concurrently on a second engine during decode—shared bus contention typically costs more than it gains.
  - **Prefill (compute-bound):** When prompt chunks are large enough that each engine uses a small fraction of DRAM bandwidth, splitting compute across GPU + auxiliary accelerator (or GPU + CPU matrix engine) over **one shared zero-copy weight copy** can beat single-device prefill—verify on silicon under matched power!
- **Memory pools & cache coherency:** Probe cached/non-coherent vs. coherent/fine-grained shared pools on Day 1. Place read-only weights in a cacheable zero-copy pool so GPU L2/LLC caching works at full speed; place cross-device activations/scratch in coherent buffers (or insert explicit cache flush/invalidate barriers).
- **Zero load-time duplication:** On memory-constrained unified systems, never duplicate weights in RAM to repack or concatenate projections at startup—bake the exact layout on disk and map once.
- **Addressable limits:** Verify OS/driver GPU-addressable memory ceilings early so the planned model + KV footprint fits alongside the OS without swapping.

### C. Multi-GPU Node
- **Parallelism selection:**
  - **Tensor Parallelism (TP):** Best for low-latency single-stream decode and prefill when GPUs have fast peer-to-peer interconnects; fuse all-reduce with residual/norm where possible and minimize synchronization points per layer.
  - **Pipeline Parallelism (PP):** Lower communication volume over narrower interconnects (e.g., standard PCIe), better for throughput/batched serving than single-stream latency.
  - **Expert Parallelism (EP):** Natural fit for MoE models when combined with all-to-all dispatch overlap.
- **Collective roofline:** Measure actual peer-to-peer / collective latency and bandwidth on exact message sizes (`[M, hidden_size]`) during Stage 3 so communication overhead is budgeted honestly.

### D. CPU-Only (Desktop, Laptop, or Multi-Socket Server)
- **Compute path:** Target the widest native SIMD/matrix instructions (e.g., AVX-512 VNNI/BF16, AMX, AVX2, ARM NEON dotprod/i8mm, SME/SVE). Use micro-kernels blocked specifically to L1/L2 cache per core.
- **Decode vs. prefill:** Single-stream decode is DRAM-bandwidth-bound across memory channels—scale threads to saturate channels (physical cores, not hyperthreads) and bind each thread to its local NUMA node with NUMA-interleaved or NUMA-sharded weights. Prefill is compute-bound—tile aggressively for L1/L2 reuse and matrix/VNNI pipelines.
- **Memory & packing:** Pre-pack weights in tile-transposed layout matching the exact register micro-kernel (`Mr × Nr × Kr`) so the inner loop executes pure contiguous vector loads with zero runtime repacking or gather overhead.
- **Overhead control:** Use a persistent spin/barrier thread pool (no per-op thread spawn) and pre-allocated scratch buffers per NUMA node.

---

## 3. Architecture-Specific Placement Considerations

- **Dense Transformers:** Uniform per-layer footprint; straightforward roofline calculation (`active_bytes / sustained_BW` for `M=1` decode).
- **Mixture-of-Experts (MoE):** Decode reads only active experts per token (much higher tokens/s ceiling than total parameter count suggests), while prefill/batched serving activates many experts and needs grouped/fused GEMMs. Watch router load imbalance and expert packing granularity.
- **Hybrid Attention / Sliding-Window / Recurrent / SSM Models:**
  - Keep fixed-size states (sliding-window KV caches, recurrent/SSM states, conv states) in high precision—their memory footprint is tiny and constant regardless of context length.
  - Apply KV quantization selectively to global/full-attention layers whose memory grows linearly with context.
- **Multimodal Models:** Keep auxiliary encoders (vision/audio) lazy-mapped and resident only when multimodal inputs are present; offload compute-bound encoder passes to an auxiliary accelerator when available.
- **Speculative Decoding / Multi-Token Prediction (MTP):**
  - Turns memory-bandwidth-bound `M=1` decode into `M=K` skinny-GEMM verification, amortizing weight reads across `K` tokens.
  - Align the draft block size `K` to the hardware's native matrix/tile M-dimension (zero padding waste).
  - Keep the drafter on the same device as the target model when it consumes target hidden states or shares `lm_head`, avoiding cross-device barriers inside the tight decode loop.
