---
name: narrow-inference-skill
description: >-
  End-to-end engineering workflow for building a narrow, hardware-tailored LLM
  inference engine from a pasted model checkpoint on any target hardware
  (discrete GPUs, unified-memory APUs/SoCs, multi-GPU nodes, heterogeneous
  compute + accelerators, or CPUs). Use when the user provides a model
  checkpoint or repository and wants a custom high-utilization inference engine,
  packed weight layout, benchmarks against silicon rooflines and reference
  runtimes, and a ready-to-run CLI and local OpenAI-compatible server.
---

# Narrow Inference Engine Workflow

Build a zero-bloat inference engine specialized exclusively to **one checkpoint** and **one target machine**. Optimize against measured silicon ceilings rather than general-purpose portability, prove every win against baselines, and deliver a ready-to-use CLI and local OpenAI-compatible server.

Load the reference guides on demand as you reach each stage:
- Hardware probing, memory topology, and placement rules: [references/hardware-playbook.md](./references/hardware-playbook.md)
- Weight container design, quantization math, kernels, attention, graphs, and speculative decoding: [references/kernel-and-format-engineering.md](./references/kernel-and-format-engineering.md)
- Roofline microbenchmarks, controlled A/B telemetry, parity gates, and adversarial review loop: [references/verification-and-benchmarking.md](./references/verification-and-benchmarking.md)

---

## Stage 0: Hardware & Checkpoint Recon

Inspect the real machine and real checkpoint files before proposing any design. Never rely on marketing specs or model-card summaries alone.

1. **Probe the hardware** (see [references/hardware-playbook.md](./references/hardware-playbook.md)):
   - Enumerate all compute units (discrete GPUs, integrated GPUs, accelerators/NPUs, CPU cores/sockets, native low-precision vector/matrix ISAs and accumulator widths).
   - Inspect memory topology: unified vs. discrete VRAM, addressable memory ceilings, cache hierarchy sizes (so later benchmarks flush past the last-level cache), NUMA domains, and device interconnects.
   - Check installed compilers, low-level device toolchains/SDKs, and any existing general-purpose inference engines available for baseline comparison.
2. **Inspect the checkpoint**:
   - Read the actual architecture config, quantization metadata (if any), tensor manifest/index, tokenizer/chat/reasoning templates, and reference modeling code.
   - Record every exact numerical detail that general runtimes frequently get wrong: norm placement and weight shifts (e.g., `+1` shifted vs. unshifted norms), epsilon differences, QK-norm/scaling, RoPE vs. NoPE vs. hybrid attention patterns, sliding-window sizes, MoE routing/expert counts, recurrent/SSM/conv blocks, logit softcapping/multipliers, tied weights, activation quant formulas, and cross-shard tensor splits.
   - Identify native acceleration opportunities present in or paired with the checkpoint: official QAT formats, compatible speculative drafters or multi-token prediction heads, and optional auxiliary towers (e.g., vision encoders) that can be lazy-loaded.

---

## Stage 1: Goal Intake (Ask Once, Then Run Autonomously)

Before writing the architecture plan or code, check whether the user has already stated their operational goals. For anything not yet specified, ask **one concise set of general questions** covering:

1. **Primary workload:** Single-stream low-latency decode, batched multi-user serving, or long-context prefill/processing?
2. **Quality vs. speed trade-off:** Preserve the checkpoint's exact weights/precision, or allow hardware-native quantization and/or speculative decoding for maximum speed?
3. **Compute scope:** Target the primary compute device only, or coordinate all usable compute units on the machine (multi-device or heterogeneous execution)?
4. **Context & memory envelope:** Desired default and maximum context lengths, and how much RAM/VRAM must remain free for the OS and other workloads?
5. **Scope choices (when applicable):** Include or skip auxiliary modalities (e.g., vision/audio), and any preferred project directory or CLI name?

**Autonomy rule:** Once these goals are clear, execute Stages 2 through 7 autonomously to completion without stopping for routine approvals. Pause only for a genuine unexpected blocker requiring user credentials, privileged system configuration changes, or an unresolvable cost/quality trade-off.

---

## Stage 2: Narrow Design & Placement Plan (`DESIGN.md`)

Write a concise `DESIGN.md` tailored strictly to this `(checkpoint, hardware, goal)` triple:

1. **Quantization & hardware-native math mapping:**
   - Map weights and activations to native hardware MAC/matrix/SIMD instructions.
   - Prefer **bit-exact repacking** whenever the checkpoint already uses a QAT or hardware-aligned quantized format; do not degrade a QAT checkpoint through a lossy intermediate format.
   - If the checkpoint is full precision (or quantized in a format incompatible with fast native hardware instructions) and the user's speed/memory target requires quantization, specify a hardware-native quantization path and gate it strictly on measured quality (KLD/perplexity/acceptance) **and** measured end-to-end speedup.
2. **Memory budget:**
   - Account for target weights, optional drafter/auxiliary modules, fixed vs. context-scaling KV/recurrent caches (keeping fixed small caches in high precision and quantizing only context-scaling caches when needed), workspaces, and OS headroom.
3. **Phase-aware device placement (Prefill vs. Decode):**
   - Separate bandwidth-bound regimes (small-batch decode) from compute-bound regimes (large-batch prefill or high-concurrency serving).
   - Use heterogeneous or multi-device co-execution only where aggregate throughput scales without regressing the bottleneck (see [references/hardware-playbook.md](./references/hardware-playbook.md)).
4. **Milestones & stop criteria:**
   - Define concrete milestones (baselines → weight container/converter → core math kernels → attention/auxiliary/accelerator kernels → full runtime/graphs → end-to-end audit & trim → CLI/server) with quantitative roofline targets.

---

## Stage 3: Silicon Roofline & Reference Baseline (`BENCHMARKS.md`)

Measure reality before writing engine code (see [references/verification-and-benchmarking.md](./references/verification-and-benchmarking.md)):

1. **Cold-cache memory bandwidth roofline:** Allocate buffers well larger than the largest on-chip cache and flush between runs to establish the true 100% bandwidth ceiling.
2. **Peak compute roofline:** Benchmark native matrix/vector instructions and vendor BLAS on exact model projection shapes.
3. **Memory-pool, coherency & NUMA probes:** On unified-memory, heterogeneous, or multi-socket systems, measure bandwidth and compute throughput across every relevant memory pool (device-local, cached/non-coherent shared, coherent/fine-grained shared, NUMA-pinned) to catch silent cache-bypass or cross-bus contention penalties on Day 1.
4. **Secondary-accelerator / multi-device Day-1 bring-up:** If the design uses a secondary accelerator or multiple devices, prove end-to-end dispatch, solo throughput, concurrent compute scaling, and decode-bus contention before designing higher layers.
5. **External reference baseline:** Benchmark an established general-purpose inference engine on the same hardware, same prompts/batch sizes, and controlled power/thermal conditions. Log clocks, power, temperature, and exact commands in `BENCHMARKS.md`.

---

## Stage 4: Hardware-Tailored Weight Container & Bit-Exact Converter

Design a minimal, versioned binary weight container specialized for the target hardware (see [references/kernel-and-format-engineering.md](./references/kernel-and-format-engineering.md)):

- **Zero-copy aligned layout:** Store packed weights, scales, and offsets in contiguous Structure-of-Arrays (SoA) buffers aligned to page/DMA/SIMD boundaries so all compute engines can share one copy without load-time repacking.
- **Pre-swizzled tiles & stride padding:** Bake hardware tile ordering and power-of-2 row-stride padding (to eliminate memory-channel/cache-bank aliasing) directly onto disk.
- **Pre-stacked projections:** Concatenate projections sharing the same input (e.g., `Q/K/V`, `gate/up`) on disk to cut kernel launches without extra load-time RAM spikes.
- **Exact metadata & integrity:** Store per-tensor norm flags, quant parameters, group sizes, and payload checksums in the header.
- **Streaming conversion & verification:** Convert chunk-by-chunk (safely handling cross-shard splits) to stay within host RAM, and verify **0 mismatches** against reference dequantization plus a live C++/runtime loader test.

---

## Stage 5: Iterative Kernel & Runtime Engineering (Adversarial Review Loop)

Build the engine milestone-by-milestone, using a strict **Implement → Adversarial Review → Fix → Verify** loop (see [references/verification-and-benchmarking.md](./references/verification-and-benchmarking.md)):

1. **Core math & fused kernels:**
   - Bandwidth-bound decode kernels (vectorized coalesced loads, wave/thread-tail balancing, Split-K where needed, fused norm/activation/quantization to avoid extra DRAM round-trips).
   - Compute-bound prefill / batched GEMM kernels (tiled register/shared-memory blocking, bank-conflict-free swizzling, hoisted zero-point/scale arithmetic).
   - Exact attention / KV / recurrent-state kernels (multi-token Q-tiling to avoid repeated KV reloads, split-KV for long contexts, safe ring-buffer margins for sliding windows and speculative rollback).
2. **Optional acceleration paths (per Stage 1–2 plan):**
   - Secondary accelerator / heterogeneous scheduler with zero unnecessary firmware/context switches and strict cross-device cache coherency.
   - Multi-device communication overlap (tensor/pipeline/expert parallelism) when required by model size or serving goals.
   - Speculative decoding / multi-token prediction aligned to native hardware tile widths, with mathematically exact deterministic and stochastic verification.
3. **Full runtime & launch-overhead elimination:**
   - Capture steady-state decode/verify/draft loops into execution graphs or command buffers.
   - Perform top-K / argmax / softcap reduction on-device to avoid transferring full-vocabulary logits across the bus.
   - Enforce deterministic greedy parity (`graph == eager`, `heterogeneous == single-device`) and clean LIFO resource teardown after draining all asynchronous work.
4. **Adversarial review gate per milestone:**
   - Have an independent reviewer (separate subagent if available, or a dedicated adversarial audit pass) check math exactness, ISA efficiency, register spills, race/coherency/lifetime hazards, bounds safety, and benchmark rigor.
   - Require `0` compiler warnings, `0` unintended register spills, poisoned-buffer tests, reference numerical parity, and `VERDICT: PASS` before advancing.

---

## Stage 6: Roofline Utilization Audit & Disciplined Trim Pass

Once end-to-end inference is green and verified:

1. **Profile end-to-end latency per component** (projections, attention, norms, sampling, drafting, sync/comms, host overhead) under clean, matched power/thermal conditions.
2. **Audit hardware utilization:** Report achieved throughput as a percentage of both theoretical hardware limits and Stage 3 measured silicon rooflines, alongside an apples-to-apples interleaved A/B comparison against the Stage 3 reference engine.
3. **Execute a targeted trim pass:** Attack only the highest-impact measured bottlenecks. Re-verify every optimization under target steady-state clocks and power (optimizations tuned under throttled clocks can regress at full clocks). **Revert any optimization or custom quantization that does not produce a verified net win.**
4. **Stop honestly at diminishing returns:** Once bandwidth-bound decode approaches the measured memory ceiling (or compute-bound serving approaches the compute ceiling) and remaining gaps are dominated by physics or marginal overhead, stop optimizing and ship.

---

## Stage 7: Ready-to-Run Interface & Clean Handoff

Wrap the verified engine for immediate daily use:

1. **Unified CLI:**
   - Clean subcommands for one-shot generation, local server, weight conversion, and configuration inspection/reset.
   - **Persistent settings:** When the user sets runtime options (context length, KV precision, sampling, reasoning effort, accelerator toggles, etc.), persist them in a user config file until changed or reset; display active saved values in `--help`.
2. **Local OpenAI-compatible HTTP/SSE server:**
   - Expose `/v1/chat/completions`, `/v1/completions`, `/v1/models`, and `/health` with streaming SSE.
   - Route model-specific reasoning/thinking or tool-call delimiters cleanly into structured API fields when supported by the checkpoint.
   - Harden HTTP/JSON/UTF-8 parsing, enforce timeouts and bounded worker concurrency, and handle `SIGTERM` cleanly with zero orphan processes.
3. **Minimal, clean documentation:**
   - Provide a concise `README.md` (build, convert, run, serve, and benchmark summary) and up-to-date `BENCHMARKS.md`.
   - Keep working scratch files and intermediate design notes cleanly separated from user-facing docs. Do not push to external git remotes, upload weights to model hubs, or wire third-party harnesses unless the user asks.
