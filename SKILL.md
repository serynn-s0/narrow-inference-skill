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
- Weight container layouts, quantization math, kernels, serving, and execution: [references/kernel-and-format-engineering.md](./references/kernel-and-format-engineering.md)
- Roofline microbenchmarks, controlled A/B telemetry, parity gates, and adversarial review loop: [references/verification-and-benchmarking.md](./references/verification-and-benchmarking.md)

---

## Stage 0: Hardware & Metadata-First Checkpoint Recon

Inspect the live machine and lightweight checkpoint metadata before downloading multi-GB weights or proposing any design. Never rely on marketing specs or model-card summaries alone.

1. **Probe the hardware** (see [references/hardware-playbook.md](./references/hardware-playbook.md)):
   - Enumerate all compute units (discrete GPUs, integrated GPUs, accelerators/NPUs, CPU sockets/cores/core-types, native vector/matrix ISAs and accumulator widths).
   - Inspect memory topology: unified vs. discrete VRAM, OS runtime page size, addressable memory ceilings, cache hierarchy sizes (so benchmarks flush past the last-level cache), NUMA domains, and device/host interconnects.
   - Check free disk space across volumes/mount points so multi-GB downloads and converted checkpoints land on a volume with ample headroom.
   - Check installed compilers, low-level device toolchains/SDKs, vendor math libraries, and existing general-purpose inference engines or reference frameworks for baseline comparison.
2. **Inspect checkpoint metadata first** (read only lightweight headers/manifests for whatever format the checkpoint uses—e.g., JSON configs/shard indexes, embedded container headers via seek or HTTP Range request, or adapter configs—before downloading full weights):
   - Record every exact architectural and numerical detail: norm type/placement/bias/shifts/eps/casting, activation variant, positional encoding (RoPE/mRoPE/ALiBi/NoPE), attention structure (GQA/MQA/MLA/sliding-window/cross-attention/bidirectional blocks), MoE routing/expert counts, SSM/recurrent/conv blocks, weight reuse/looping or dynamic-depth halting, output/logit transforms, tied weights, quantization scheme/scales/permutations, cross-shard tensor splits, and whether the checkpoint is a raw base model or chat/reasoning-tuned.
   - **Trace unfamiliar architectures live:** When the checkpoint uses a novel, non-standard, or sparsely documented architecture (e.g., custom modeling code, looped/recurrent-depth blocks, adaptive early-exit, mixture-of-depths, or iterative/block-diffusion generation), run a tiny reference forward pass on dummy inputs (instantiating small/random weights from config + modeling code before downloading full weights) to freeze the exact op DAG, weight-reuse counts, state read/write/indexing semantics, dynamic control-flow branches, and intermediate activation checkpoints.
   - Note whether the checkpoint is gated (requires credentials), and identify native acceleration opportunities: already-quantized/QAT formats, paired speculative drafters or multi-token prediction heads, and multimodal encoders/decoders (vision/audio) that can be lazy-loaded.

---

## Stage 1: Goal Intake (Ask Once, Then Run Autonomously)

Before writing the architecture plan or downloading large weights, ask **one concise set of general questions** for anything not yet specified. Skip any question already answered by the user or made moot by Stage 0 recon (e.g., omit compute scope on single-device machines; omit modalities for text-only checkpoints). If Stage 0 found a gated checkpoint, request access credentials here.

1. **Primary workload:** Single-stream low-latency interactive decode, batched multi-user serving, or long-context prefill/processing?
2. **Quality vs. speed trade-off:** Preserve the checkpoint's exact weights/precision, or allow hardware-native quantization and/or speculative decoding for maximum speed (including quantize vs. host-offload if Stage 0 shows the checkpoint exceeds primary device memory)?
3. **Compute scope:** Target the primary compute device only, or coordinate all usable compute units on the machine (multi-device or heterogeneous execution)?
4. **Context & memory envelope:** Desired default and maximum context lengths, and how much RAM/VRAM must remain free for the OS and other workloads?
5. **Scope & architecture-native knobs (when applicable):** Include or skip auxiliary modalities, set any architecture-native test-time compute controls exposed by the checkpoint (e.g., loop depth vs. adaptive halting threshold, iterative denoising steps), and specify any preferred project directory or CLI name?

**Autonomy rule:** Once these goals are clear, execute Stages 2 through 7 autonomously to completion without stopping for routine approvals. Pause only for a genuine unexpected blocker requiring user credentials, privileged system configuration changes, or an unresolvable cost/quality trade-off.

---

## Stage 2: Narrow Design & Placement Plan (`DESIGN.md`)

Write a concise `DESIGN.md` tailored strictly to this `(checkpoint, hardware, goal)` triple:

1. **Quantization & hardware-native math mapping:**
   - Map weights and activations to native hardware MAC/matrix/SIMD instructions (unscaled floating point, block-/microscaled floating point, weight-only quantized, activation-quantized, or super-block/LUT/sub-4-bit/ternary).
   - Prefer **bit-exact repacking or direct native consumption** whenever the checkpoint is already quantized in a hardware-compatible format; do not degrade already-quantized weights through lossy re-quantization unless a faster native instruction path yields a verified net quality + speed win.
   - If custom quantization is needed for the user's speed/memory goal, gate it strictly on measured quality (KLD/perplexity/speculative acceptance) **and** measured end-to-end speedup.
2. **Custom kernel vs. vendor library rule:**
   - Do not rewrite compute-bound standard GEMMs or attention from scratch if vendor BLAS/libraries already reach ≥90–95% of silicon roofline on those shapes. Focus custom kernels on bandwidth-bound decode, quantized unpack and epilogue fusion, non-standard attention/MLA/MoE/SSM ops, and underperforming accelerator targets.
3. **Memory budget & serving layout:**
   - Account for target weights, optional drafter/multimodal modules, KV/latent/recurrent state caches (keeping tiny fixed-size states in high precision; quantizing context-scaling KV caches only when memory or long-context bandwidth requires it; using paged block-table KV and/or slot-indexed recurrent state pools for batched serving), workspaces, and OS headroom.
4. **Phase-aware device placement:**
   - Separate bandwidth-bound regimes (small-batch decode) from compute-bound regimes (large-batch prefill or high-concurrency serving). Use heterogeneous, multi-GPU (TP/PP/EP/DP), or host-offloaded execution only where measured silicon behavior justifies it (see [references/hardware-playbook.md](./references/hardware-playbook.md)).
5. **Milestones & stop criteria:**
   - Define concrete milestones (baselines → weight layout/loader → core math kernels → attention/MoE/SSM/multimodal/accelerator kernels → full runtime/serving/graphs → end-to-end audit & trim → CLI/server) with quantitative roofline targets.

---

## Stage 3: Silicon Roofline & Reference Baseline (`BENCHMARKS.md`)

Measure silicon reality before writing engine code (see [references/verification-and-benchmarking.md](./references/verification-and-benchmarking.md)). While large checkpoint downloads stream in the background, start microbenchmarks and single-layer prototypes on synthetic shapes.

1. **Memory bandwidth rooflines:** Measure cold-cache bandwidth (flushing past the largest on-chip cache) for streamed unique weights—and also warm L2/L3/SRAM bandwidth whenever Stage 0 reveals high weight reuse (e.g., small looped cores) that can stay cache-resident across iterations. On CPUs, sweep thread counts, physical vs. SMT cores, performance vs. efficiency cores, and NUMA locality.
2. **Peak compute roofline:** Benchmark native matrix/vector instructions and vendor BLAS on exact model projection shapes.
3. **Memory-pool, interconnect & contention probes:** Measure `M=1` GEMV and `M>>1` GEMM across platform-exposed memory pools, measure pinned Host↔Device bandwidth (when offloading) and peer-to-peer/collective bandwidth (when multi-GPU), and verify secondary-accelerator or multi-device scaling under both boost and sustained power envelopes.
4. **External reference baseline:** Benchmark an established general-purpose inference engine on the same hardware, prompts/concurrency, and controlled power/thermal state (or fall back to the checkpoint's reference framework if no general engine supports the model or device). Log accessible telemetry and exact commands in `BENCHMARKS.md`.

---

## Stage 4: Hardware-Tailored Weight Layout & Bit-Exact Converter

Choose the weight format and layout that minimizes memory traffic and startup overhead for the target hardware and precision (see [references/kernel-and-format-engineering.md](./references/kernel-and-format-engineering.md) §1 for the layout matrix):

- **Match layout & tiering to hardware:** Use OS-page-aligned Structure-of-Arrays (SoA) buffers for GPU/accelerator zero-copy sharing, `Mr × Nr × Kr` tile-transposed packing for CPU SIMD/matrix micro-kernels, rank-sharded layouts for multi-GPU parallelism, split resident/pinned-or-CPU-packed layouts when offloading exceeds VRAM, tiered residency (pinning small high-reuse core blocks in the fastest memory/cache tier when weight reuse is skewed), or direct zero-copy mapping of the source checkpoint when its on-disk layout already fits native access patterns.
- **Eliminate runtime waste on disk:** Bake hardware tile swizzling, power-of-2 row-stride anti-aliasing padding, pre-stacked parallel input projections, lazy-mapped multimodal encoder/projector segments (if enabled), per-tensor metadata, and payload checksums offline.
- **Stream both conversion and verification:** Convert and verify row-chunked/layer-by-layer (handling cross-shard splits safely) so neither step OOMs host RAM. Require **0 bit mismatches** against reference dequantization (or exact tolerance for intentional quantization) plus a live runtime loader test.

---

## Stage 5: Iterative Kernel & Runtime Engineering (Adversarial Review Loop)

Build milestone-by-milestone using a strict **Implement → Adversarial Review → Fix → Verify** loop (see [references/verification-and-benchmarking.md](./references/verification-and-benchmarking.md)). Overlap disjoint workstreams (downloads, converters, independent kernel modules, read-only reviews) with strict non-overlapping file ownership, and pause competing builds/downloads before taking silicon timings.

1. **Core math, attention & architecture kernels:**
   - Bandwidth-bound decode GEMV/skinny-GEMM with fused norm/activation/quant chains; compute-bound prefill/batched/iterative-block GEMMs; exact attention/KV kernels (GQA/MQA/MLA, multi-token Q-tiling, split-KV for long contexts, safe sliding-window ring margins); plus MoE, SSM/recurrent, or looped/cache-resident kernels when present.
2. **Workload, modality & acceleration paths (per Stage 1–2 plan):**
   - **Batched multi-user serving (if selected):** Paged block-table KV cache (and slot-indexed recurrent/conv state pools for SSM/hybrid models), continuous iteration-level batching, chunked prefill, ragged batched attention, active-token compaction for early-exit/dynamic-depth models, and bucketed batch-size graph capture.
   - **Multimodal inference (if selected):** Exact media preprocessing (image resize/patchify/norm, audio feature extraction), lazy-mapped encoder/projector kernels, multimodal token/position splicing (e.g., 2D/3D positional IDs or cross-attention), and any native multimodal decoder heads.
   - **Speculative decoding / MTP (if selected):** Align draft blocks to native hardware tile widths with mathematically exact deterministic and stochastic verification.
   - **Heterogeneous / multi-device / offloaded (if selected):** Minimize accelerator context/program-image reloads (`0` in steady state), enforce required cache coherency, and overlap transfers or collectives where possible.
3. **Runtime & launch-overhead elimination:**
   - On **GPU/accelerator targets**, capture steady-state decode/verify/draft loops into execution graphs or command buffers—capturing **per iteration/segment** around dynamic control flow (adaptive halting, mixture-of-depths) or host-offloaded boundaries—and run any model-specific logit transforms and top-K/argmax on-device (combining per-rank top-K when output projections are vocab-sharded).
   - On **CPU targets**, use a persistent hybrid spin-then-park thread pool pinned to the winning physical-core/NUMA set with pre-allocated per-thread/NUMA arenas.
   - Enforce clean LIFO resource teardown after draining all asynchronous work.
4. **Mandatory verification & adversarial review gates:**
   - **Tokenizer & template parity:** Verify native encode/decode token-ID-for-token-ID against the checkpoint's reference tokenizer—including chat templates, roles, and reasoning/tool tags **when present** (raw encode/decode for base models).
   - **End-to-end reference forward parity:** Verify per-stage intermediate checkpoints (especially for traced novel architectures), 1-layer, and full-model logits / top-k agreement / greedy output on real weights against the reference implementation (or reference runtime/dequant math when no modeling script exists), multimodal preprocessing/encoder parity (when enabled), and live coherence/EOS sanity checks.
   - **Adversarial review per milestone:** Independent reviewer audits math exactness, compiler/ISA codegen quality (verifying `0` unintended spills where exposed by the toolchain, or pipeline/occupancy/profiler counters on closed-ISA targets), concurrency/coherency/lifetime safety, poisoned-buffer tests, and benchmark rigor until **`VERDICT: PASS`** with `0` compiler warnings.

---

## Stage 6: Roofline Utilization Audit & Disciplined Trim Pass

Once end-to-end inference and parity gates are green:

1. **Profile per-stage latency** using non-draining async hardware events/profilers (never synchronous device-drain barriers inside per-layer loops) under clean, isolated power/thermal conditions—including multimodal preprocessing/encoder latency when enabled.
2. **Audit hardware utilization & reference gap:** Report achieved utilization against the applicable Stage 3 measured rooflines (cold-DRAM or warm-cache bandwidth for bandwidth-bound decode; compute roofline for prefill and compute-bound/iterative block generation), and (for serving) `TTFT`, `ITL`, and aggregate throughput vs. concurrency in an interleaved A/B comparison against the Stage 3 reference baseline.
3. **Execute a targeted trim pass:** Attack only the largest measured bottlenecks. Re-verify every optimization under target steady-state clocks and power (changes tuned under throttled clocks can regress at full clocks). **Revert any optimization or custom quantization that does not deliver a verified net win.**
4. **Stop honestly at diminishing returns:** Once primary workloads approach the measured silicon ceiling and remaining gaps yield marginal returns, stop optimizing, remove discarded experimental multi-GB weights, and ship.

---

## Stage 7: Ready-to-Run Interface & Clean Handoff

Wrap the verified engine for immediate daily use:

1. **Production-ready defaults out of the box:**
   - Enable all verified accelerations built per Stage 1–2 by default (with graceful fallback and symmetric `--<feature>` / `--no-<feature>` toggles).
   - Inherit sampling, stop tokens, and reasoning defaults from checkpoint metadata when present (with clean sensible fallbacks for base models), and set default context to the Stage 1 memory envelope.
2. **Unified CLI (installed on an OS-appropriate `PATH` location, e.g. `~/.local/bin/<cli>` on POSIX or a user-`PATH` directory on Windows):**
   - Clean subcommands for one-shot generation, local server, weight conversion (when applicable), and `config` / `config --reset`, plus media input flags (`--image` / `--audio`) when multimodal is enabled and any architecture-native test-time compute flags (e.g., loop count, halting threshold, refinement steps) when applicable.
   - **Persistent settings:** Save any runtime flags passed (including set-only invocations without a prompt) to a user config file until changed or reset; show live saved values in a concise `--help` (no bloated example walls).
   - When the checkpoint emits reasoning/thinking tags, route reasoning cleanly to `stderr` and final answers to `stdout` (with a raw-output opt-out).
3. **Local OpenAI-compatible HTTP/SSE server:**
   - Expose `/v1/completions`, `/v1/chat/completions`, `/v1/models`, and `/health` with streaming SSE. Split reasoning (`reasoning_content`) and tool calls cleanly from `content` when supported, accept standard multimodal content parts (`image_url`, `input_audio`) when multimodal is enabled, and on base models without a chat template treat `/v1/completions` as primary while handling `/v1/chat/completions` explicitly (clear error or user-provided template).
   - Support continuous batching (when Stage 1 selected multi-user serving) or bounded worker concurrency, enforce RFC-compliant HTTP/JSON/UTF-8 parsing and timeouts, and shut down cleanly on OS termination signals (`SIGTERM`/`SIGINT` on POSIX; console control events on Windows) with zero orphan processes.
4. **Clean handoff:**
   - Provide a concise `README.md` (build, convert, run, serve, benchmark summary) and up-to-date `BENCHMARKS.md`. Keep internal working notes separate from user-facing docs. Do not push to external git remotes, upload weights to model hubs, or wire third-party harnesses unless the user asks.
