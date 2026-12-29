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
- Weight container layouts, quantization math, kernels, serving, and execution graphs: [references/kernel-and-format-engineering.md](./references/kernel-and-format-engineering.md)
- Roofline microbenchmarks, controlled A/B telemetry, parity gates, and adversarial review loop: [references/verification-and-benchmarking.md](./references/verification-and-benchmarking.md)

---

## Stage 0: Hardware & Metadata-First Checkpoint Recon

Inspect the live machine and lightweight checkpoint metadata before downloading multi-GB weights or proposing any design. Never rely on marketing specs or model-card summaries alone.

1. **Probe the hardware** (see [references/hardware-playbook.md](./references/hardware-playbook.md)):
   - Enumerate all compute units (discrete GPUs, integrated GPUs, accelerators/NPUs, CPU sockets/cores/core-types, native low-precision vector/matrix ISAs and accumulator widths).
   - Inspect memory topology: unified vs. discrete VRAM, addressable memory ceilings, cache hierarchy sizes (so benchmarks flush past the last-level cache), NUMA domains, and device interconnects.
   - Check free disk space across mount points so multi-GB downloads and converted checkpoints go to a volume with ample headroom.
   - Check installed compilers, low-level device toolchains/SDKs, vendor math libraries, and existing general-purpose inference engines for baseline comparison.
2. **Inspect checkpoint metadata first** (fetch only lightweight files—`config.json`, `generation_config.json`, tokenizer/chat templates, shard indexes, quantization specs, and reference modeling code—before downloading weight shards):
   - Record every exact numerical detail that general runtimes frequently get wrong: norm placement and weight shifts (e.g., `+1` shifted vs. unshifted final/auxiliary norms), epsilon differences, QK-norm/scaling, RoPE convention (`rotate_half` vs. interleaved) vs. NoPE, sliding-window vs. full attention patterns, MoE routing/expert counts, recurrent/SSM/conv blocks, logit softcapping/multipliers, tied weights, activation quant rules, and cross-shard tensor splits.
   - Note whether the checkpoint is gated (requires credentials), and identify native acceleration opportunities: official QAT/quantized formats, compatible speculative drafters or multi-token prediction heads, and optional auxiliary towers (e.g., vision/audio encoders) that can be lazy-loaded.

---

## Stage 1: Goal Intake (Ask Once, Then Run Autonomously)

Before writing the architecture plan or downloading large weights, ask **one concise set of general questions** for anything not yet specified. Skip any question already answered by the user or made moot by Stage 0 recon (e.g., omit compute scope on single-device machines; omit modalities for text-only checkpoints). If Stage 0 found a gated checkpoint, request access credentials here.

1. **Primary workload:** Single-stream low-latency interactive decode, batched multi-user serving, or long-context prefill/processing?
2. **Quality vs. speed trade-off:** Preserve the checkpoint's exact weights/precision, or allow hardware-native quantization and/or speculative decoding for maximum speed?
3. **Compute scope:** Target the primary compute device only, or coordinate all usable compute units on the machine (multi-device or heterogeneous execution)?
4. **Context & memory envelope:** Desired default and maximum context lengths, and how much RAM/VRAM must remain free for the OS and other workloads?
5. **Scope choices (when applicable):** Include or skip auxiliary modalities, and any preferred project directory or CLI name?

**Autonomy rule:** Once these goals are clear, execute Stages 2 through 7 autonomously to completion without stopping for routine approvals. Pause only for a genuine unexpected blocker requiring user credentials, privileged system configuration changes, or an unresolvable cost/quality trade-off.

---

## Stage 2: Narrow Design & Placement Plan (`DESIGN.md`)

Write a concise `DESIGN.md` tailored strictly to this `(checkpoint, hardware, goal)` triple:

1. **Quantization & hardware-native math mapping:**
   - Map weights and activations to native hardware MAC/matrix/SIMD instructions (native full/FP8 precision, weight-only `W4A16`/`W8A16`, or activation-quantized `W4A8`/`W8A8`).
   - Prefer **bit-exact repacking** whenever the checkpoint already uses a QAT or hardware-aligned quantized format; do not degrade a QAT checkpoint through a lossy intermediate format.
   - If custom quantization is needed for the user's speed/memory goal, gate it strictly on measured quality (KLD/perplexity/speculative acceptance) **and** measured end-to-end speedup.
2. **Custom kernel vs. vendor library rule:**
   - Do not rewrite compute-bound full-precision/FP8 GEMMs or standard attention from scratch if vendor BLAS/libraries already reach ≥90–95% of silicon roofline on those shapes. Focus custom kernels on bandwidth-bound decode, quantized unpack and epilogue fusion, non-standard attention/SSM/MoE ops, and underperforming accelerator targets.
3. **Memory budget & serving layout:**
   - Account for target weights, optional drafter/auxiliary modules, KV/recurrent caches (keeping tiny fixed-size states in high precision; quantizing context-scaling KV caches only when memory or long-context bandwidth requires it; using paged block-table KV for batched serving), workspaces, and OS headroom.
4. **Phase-aware device placement:**
   - Separate bandwidth-bound regimes (small-batch decode) from compute-bound regimes (large-batch prefill or high-concurrency serving). Use heterogeneous or multi-device co-execution only where measured silicon scaling beats single-device overhead (see [references/hardware-playbook.md](./references/hardware-playbook.md)).
5. **Milestones & stop criteria:**
   - Define concrete milestones (baselines → weight layout/loader → core math kernels → attention/MoE/SSM/accelerator kernels → full runtime/serving/graphs → end-to-end audit & trim → CLI/server) with quantitative roofline targets.

---

## Stage 3: Silicon Roofline & Reference Baseline (`BENCHMARKS.md`)

Measure silicon reality before writing engine code (see [references/verification-and-benchmarking.md](./references/verification-and-benchmarking.md)). While large checkpoint downloads stream in the background, start microbenchmarks and single-layer prototypes on synthetic shapes.

1. **Cold-cache memory bandwidth roofline:** Flush past the largest on-chip cache to establish the true 100% decode bandwidth ceiling. On CPUs, sweep thread counts, physical vs. SMT cores, performance vs. efficiency cores, and NUMA locality.
2. **Peak compute roofline:** Benchmark native matrix/vector instructions and vendor BLAS on exact model projection shapes.
3. **Memory-pool, coherency & contention probes:** On unified-memory, heterogeneous, or multi-socket systems, measure `M=1` GEMV and `M>>1` GEMM across candidate memory pools (device-local, cacheable shared, coherent shared, NUMA-pinned) and verify secondary-accelerator or multi-device bring-up under both boost and sustained power envelopes.
4. **External reference baseline:** Benchmark an established general-purpose inference engine on the same hardware, prompts/concurrency, and controlled power/thermal state. Log hardware telemetry and exact commands in `BENCHMARKS.md`.

---

## Stage 4: Hardware-Tailored Weight Layout & Bit-Exact Converter

Choose the weight format and layout that minimizes memory traffic and startup overhead for the target hardware and precision (see [references/kernel-and-format-engineering.md](./references/kernel-and-format-engineering.md) §1 for the layout matrix):

- **Match layout to hardware:** Use page-aligned Structure-of-Arrays (SoA) buffers for GPU/accelerator zero-copy sharing, `Mr × Nr × Kr` tile-transposed packing for CPU SIMD/matrix micro-kernels, rank-sharded layouts for multi-GPU parallelism, or direct zero-copy `safetensors` mmap when full-precision weights gain nothing from offline repacking.
- **Eliminate runtime waste on disk:** Bake hardware tile swizzling, power-of-2 row-stride anti-aliasing padding, pre-stacked projections (`Q/K/V`, `gate/up`), per-tensor norm/quant metadata, and payload checksums offline.
- **Stream both conversion and verification:** Convert and verify row-chunked/layer-by-layer (handling cross-shard splits safely) so neither step OOMs host RAM. Require **0 bit mismatches** against reference dequantization (or exact tolerance for intentional quantization) plus a live runtime loader test.

---

## Stage 5: Iterative Kernel & Runtime Engineering (Adversarial Review Loop)

Build milestone-by-milestone using a strict **Implement → Adversarial Review → Fix → Verify** loop (see [references/verification-and-benchmarking.md](./references/verification-and-benchmarking.md)). Overlap disjoint workstreams (downloads, converters, independent kernel modules, read-only reviews) with strict non-overlapping file ownership, and pause competing builds/downloads before taking silicon timings.

1. **Core math, attention & architecture kernels:**
   - Bandwidth-bound decode GEMV/skinny-GEMM with fused norm/activation/quant chains; compute-bound prefill/batched GEMMs; exact attention/KV kernels (multi-token Q-tiling, split-KV for long contexts, safe sliding-window ring margins); plus MoE or SSM/recurrent kernels when present in the checkpoint.
2. **Workload & acceleration paths (per Stage 1–2 plan):**
   - **Batched multi-user serving (if selected):** Paged block-table KV cache, continuous iteration-level batching, chunked prefill, ragged batched attention, and bucketed batch-size graph capture.
   - **Speculative decoding / MTP (if selected):** Align draft blocks to native hardware tile widths with mathematically exact deterministic and stochastic verification.
   - **Heterogeneous / multi-device (if selected):** Minimize accelerator context/program-image reloads (`0` in steady state), maintain strict warm-cache coherency, and overlap collectives where possible.
3. **Runtime & launch-overhead elimination:**
   - On **GPU/accelerator targets**, capture steady-state decode/verify/draft loops into execution graphs or command buffers and perform top-K/argmax/softcap on-device to avoid copying full vocab logits over the bus.
   - On **CPU targets**, use a persistent spin/barrier thread pool pinned to physical cores with pre-allocated per-thread/NUMA arenas.
   - Enforce clean LIFO resource teardown after draining all asynchronous work.
4. **Mandatory verification & adversarial review gates:**
   - **Tokenizer & chat-template parity:** Verify native encode/decode (special tokens, multi-turn/system/developer roles, UTF-8, reasoning/tool tags) token-ID-for-token-ID against the checkpoint's reference tokenizer and template.
   - **End-to-end reference forward parity:** Verify 1-layer and full-model logits / top-k agreement / greedy output on real weights against the reference implementation, plus live coherence/EOS checks across code, prose, and multi-turn prompts.
   - **Adversarial review per milestone:** Independent reviewer audits math exactness, ISA/assembly quality (`0` unintended register spills in hot kernels/inner loops, no accidental software-emulated math or hot-loop transcendentals), concurrency/coherency/lifetime safety, poisoned-buffer tests, and benchmark rigor until **`VERDICT: PASS`** with `0` compiler warnings.

---

## Stage 6: Roofline Utilization Audit & Disciplined Trim Pass

Once end-to-end inference and parity gates are green:

1. **Profile per-stage latency** using non-draining async hardware events/profilers (never synchronous device-drain barriers inside per-layer loops) under clean, isolated power/thermal conditions.
2. **Audit hardware utilization & reference gap:** Report achieved decode bandwidth (`%` of theoretical and `%` of Stage 3 measured cold-cache roofline), prefill compute utilization, and (for serving) `TTFT`, `ITL`, and aggregate throughput vs. concurrency in an interleaved A/B comparison against the Stage 3 reference engine.
3. **Execute a targeted trim pass:** Attack only the largest measured bottlenecks. Re-verify every optimization under target steady-state clocks and power (changes tuned under throttled clocks can regress at full clocks). **Revert any optimization or custom quantization that does not deliver a verified net win.**
4. **Stop honestly at diminishing returns:** Once primary workloads approach the measured silicon ceiling and remaining gaps yield marginal returns, stop optimizing, remove discarded experimental multi-GB weights, and ship.

---

## Stage 7: Ready-to-Run Interface & Clean Handoff

Wrap the verified engine for immediate daily use:

1. **Production-ready defaults out of the box:**
   - Enable all verified accelerations built per Stage 1–2 by default (with graceful fallback and symmetric `--<feature>` / `--no-<feature>` toggles).
   - Inherit sampling, stop tokens, and reasoning defaults from the checkpoint's `generation_config.json`, and set default context to the Stage 1 memory envelope (not a small dev default).
2. **Unified CLI (installed on `PATH`, e.g. `~/.local/bin/<cli>`):**
   - Clean subcommands for one-shot generation, local server, weight conversion, and `config` / `config --reset`.
   - **Persistent settings:** Save any runtime flags passed (including set-only invocations without a prompt) to a user config file until changed or reset; show live saved values in a concise `--help` (no bloated example walls).
   - Route model thinking/reasoning cleanly to `stderr` and final answers to `stdout` (with a raw-output opt-out) when the checkpoint emits reasoning tags.
3. **Local OpenAI-compatible HTTP/SSE server:**
   - Expose `/v1/chat/completions`, `/v1/completions`, `/v1/models`, and `/health` with streaming SSE, splitting reasoning (`reasoning_content`) and tool calls cleanly from `content` when supported.
   - Support continuous batching (when Stage 1 selected multi-user serving) or bounded worker concurrency, enforce RFC-compliant HTTP/JSON/UTF-8 parsing and timeouts, and shut down cleanly on `SIGTERM` with zero orphan processes.
4. **Clean handoff:**
   - Provide a concise `README.md` (build, convert, run, serve, benchmark summary) and up-to-date `BENCHMARKS.md`. Keep internal working notes separate from user-facing docs. Do not push to external git remotes, upload weights to model hubs, or wire third-party harnesses unless the user asks.
