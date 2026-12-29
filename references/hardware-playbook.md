# Hardware Probes & Placement Playbook

Use this reference during **Stages 0, 2, and 3**.

---

## 1. Non-Obvious Hardware Probes (Do Not Skip)

Beyond basic device/ISA enumeration and compiler/BLAS discovery, explicitly measure five facts agents routinely forget:
- **Largest on-chip cache (`L3`/`LLC`/`SLC`) size:** Required to flush cold-cache memory bandwidth tests properly (`>4–8× LLC`) and check whether a small reused core fits on-chip.
- **Runtime OS page size (`4 KiB` / `16 KiB` / `64 KiB`):** Required for zero-copy `mmap`/DMA/`NoCopy` buffer alignment across Linux, macOS/Apple Silicon, and ARM64 servers.
- **Platform memory pools & addressable limits:** Check GPU/accelerator addressable memory ceilings and probe every exposed pool (private/device-local, cacheable vs. coherent shared, pinned host, NUMA-local) to catch silent cache-bypass penalties on Day 1.
- **Power & thermal envelope:** Identify sustained TDP vs. short-term boost clocks and AC vs. battery state before trusting any benchmark.
- **Free volume space:** Check free space across volumes/mount points before downloading or converting multi-GB checkpoints.

---

## 2. Placement Gotchas by Hardware Class

### A. Discrete Single GPU
- **Regimes:** Bandwidth-bound steps (`M=1` autoregressive decode) are VRAM-bandwidth-bound; compute-bound steps (prefill, high-batch serving, multi-token iterative block generation) are matrix-core compute-bound.
- **Model > VRAM offloading:** Prefer hardware-native quantization first. If offloading is needed: for dense/hybrid/SSM models, pin hot layers in VRAM and split remaining layers to pinned host memory (streaming overlapped over PCIe, or CPU-executed if host DRAM outruns PCIe) with segmented GPU graphs around host boundaries; for MoE models, keep shared layers, routers, and hot experts resident while streaming/offloading cold experts.

### B. Unified-Memory APU / SoC (Shared CPU + GPU [+ Optional Accelerator/NPU])
- **Shared memory bus rule:** All engines share one DRAM bus.
  - **Bandwidth-bound steps:** Run exclusively on the highest-bandwidth engine (typically GPU). Concurrent second-engine streaming hurts via bus contention.
  - **Compute-bound steps:** When chunks/blocks use a small fraction of bus bandwidth per engine, splitting compute across GPU + auxiliary accelerator over **one shared zero-copy weight copy** can beat single-device execution.
- **Dual power-regime check:** Benchmark heterogeneous vs. single-device compute in **both boost and sustained/TDP-capped regimes**—shared power rails often flip the winner between peak and sustained load.
- **Memory pools & zero duplication:** Place read-only weights in the highest-caching zero-copy pool (aligned to runtime OS page size) so GPU L2/LLC works at full speed; place cross-device scratch in coherent buffers (or insert explicit cache flush/invalidate barriers on non-coherent pools). Never duplicate weights in RAM to repack or concatenate at startup.

### C. Multi-GPU Node
- **Parallelism choice:** Use **DP / DP+TP** first for multi-user serving whenever the model fits on fewer GPUs than the node provides (higher throughput than over-sharded TP); use **TP** for single-stream latency over fast peer-to-peer links (fusing all-reduce with residual/norm); use **PP** over narrower links; use **EP** with all-to-all overlap for sparse MoE.
- **Sharded loading & collective budget:** Stream rank-sharded weights directly into each GPU's local VRAM and measure collective latency/bandwidth on exact `[M, hidden_size]` activations in Stage 2.

### D. CPU-Only
- **Core/thread/NUMA sweep:** DRAM channels saturate below total logical threads, and SMT/hyperthreads or efficiency cores often regress decode. Sweep thread count, physical vs. SMT, P-core vs. E-core, and NUMA locality in Stage 2; pin threads to the winning physical-core set with NUMA-local/sharded weights.
- **ISA & pool:** Target widest SIMD/matrix ISA with clean FP32 compute fallback on CPUs lacking native BF16/FP16 vector MACs; use a **hybrid spin-then-park thread pool** (spin during forward passes, park when idle so servers never burn 100% CPU between requests) with per-thread scratch arenas.

---

## 3. Architecture-Specific Placement & Roofline Flips

- **MLA / Compressed-KV:** Cache compressed latent vectors only; absorb up-projections into `Q`/`O` during bandwidth-bound decode and use materialized projections during compute-bound prefill.
- **MoE:** Decode ceiling is set by **active** expert bytes per token, not total parameters; prefill/batched serving needs grouped GEMMs and router-imbalance awareness.
- **Hybrid / Sliding-Window / SSM:** Keep tiny fixed-size states (sliding-window KV, recurrent/SSM/conv states) in high precision; quantize only context-scaling global KV layers when memory or long-context bandwidth requires it.
- **Looped / Recurrent-Depth & Iterative / Diffusion:**
  - **Cache-resident reuse:** Small cores iterated $R\times$ per token may fit in L2/L3/SRAM—pin core weights in the fastest tier (VRAM, L2 persistence window, SRAM, local NUMA) while once-per-step embeddings/prelude/coda sit in slower tiers if memory is tight, and benchmark against warm-cache ceilings.
  - **State-bandwidth flip:** Per-loop KV caches multiply KV traffic by $R \times \text{seq\_len}$, making decode KV-bandwidth-bound far earlier than standard transformers.
  - **Compute-bound generation:** Multi-token block-diffusion runs compute-bound bidirectional passes over $T$ steps rather than `M=1` decode.
- **Speculative / MTP & Multimodal:** Align draft block size `K` to native matrix-tile `M` and co-locate drafters on the target device when sharing hidden states or output heads; lazy-map multimodal encoders on demand (offloading to an auxiliary accelerator when beneficial).
