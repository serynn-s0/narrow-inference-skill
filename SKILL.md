---
name: narrow-inference-skill
description: >-
  End-to-end engineering workflow for building a narrow, hardware-tailored LLM
  inference engine from a pasted model checkpoint on any target hardware
  (discrete GPUs, unified-memory APUs/SoCs, multi-GPU nodes, heterogeneous
  compute + accelerators, or CPUs). Use when the user provides a model
  checkpoint or repository and wants a custom high-utilization inference engine,
  packed weight layout, benchmarks against silicon rooflines and reference
  runtimes, and a ready-to-run CLI and optional local OpenAI-compatible server.
---

# Narrow Inference Engine Workflow

Build a zero-bloat inference engine specialized exclusively to **one checkpoint** and **one target machine**. Optimize against measured silicon ceilings, prove every win against baselines, and ship a verified, ready-to-run engine.

Load the reference guides on demand at each stage:
- Hardware probes and placement rules: [references/hardware-playbook.md](./references/hardware-playbook.md)
- Weight layouts, quantization math, and kernel traps: [references/kernel-and-format-engineering.md](./references/kernel-and-format-engineering.md)
- Rooflines, telemetry, numeric parity gates, and bounded review loop: [references/verification-and-benchmarking.md](./references/verification-and-benchmarking.md)

---

## Stage 0: Hardware & Metadata-First Recon

Inspect the live machine and lightweight checkpoint metadata **before** downloading multi-GB weights or designing anything.

1. **Probe the hardware** ([references/hardware-playbook.md](./references/hardware-playbook.md) §1): enumerate compute devices/ISAs, cache sizes, runtime OS page size, memory topology/pools, power limits, free volume space, compilers/BLAS, and installed reference runtimes.
2. **Inspect checkpoint metadata first** (JSON configs/shard indexes, embedded container headers via seek/HTTP Range, or adapter configs):
   - Extract **silent accuracy landmines**: norm type/bias/weight-shifts/eps/casting precision, positional & attention quirks, output/logit transforms, tied weights, quantization scales/zero-points/permutations, cross-shard tensor splits, and whether chat/reasoning templates exist.
   - **Trace unfamiliar architectures live:** If the checkpoint uses custom or sparsely documented modeling code (e.g., looped/recurrent-depth blocks, adaptive early-exit, iterative block-diffusion) *and* runnable modeling code is present, run a tiny dummy-weight forward trace (before full download) to freeze the op DAG, weight-reuse counts, state indexing, dynamic branches, and intermediate parity checkpoints. Otherwise inspect the checkpoint's reference runtime or format spec.
   - Note gated-access requirements, already-quantized/QAT formats, paired drafters/MTP heads, and auxiliary modalities.

---

## Stage 1: Goal Intake (Ask Once, Then Run Autonomously)

Ask **one concise set of questions** for anything not yet specified. Skip any question already answered or moot from Stage 0 (e.g., omit compute scope on single-device machines; omit modalities on text-only models). Request credentials here if the checkpoint is gated.

1. **Primary workload:** Single-stream low-latency decode, batched multi-user serving, or long-context processing?
2. **Quality vs. speed:** Preserve exact checkpoint weights/precision, or allow hardware-native quantization and/or speculative decoding (including quantize vs. host-offload if the checkpoint exceeds primary device memory)?
3. **Compute scope:** Primary device only, or coordinate multiple/heterogeneous compute units?
4. **Context, memory & interface:** Default/max context length, RAM/VRAM headroom to keep free, whether a local OpenAI-compatible HTTP/SSE server is needed alongside the CLI, and any architecture-native test-time compute knobs (e.g., loop depth, halting threshold, refinement steps) or optional modalities to include?

**Autonomy rule:** Once answered, execute Stages 2–7 autonomously. Pause only for a genuine blocker requiring credentials, privileged system changes, or an unresolvable cost/quality trade-off (including Stage 2's stop-or-narrow gate).

---

## Stage 2: Silicon Roofline & Reference Baseline (`BENCHMARKS.md`)

Measure silicon reality **before** designing the engine ([references/verification-and-benchmarking.md](./references/verification-and-benchmarking.md) §1–§2). Use Stage 0 shape metadata to overlap synthetic-shape microbenchmarks while checkpoint downloads stream in the background.

1. **Measure silicon ceilings:** Cold-cache DRAM bandwidth (and warm L2/L3/SRAM bandwidth for high-reuse looped cores), native compute/BLAS peak on exact model shapes, platform memory-pool penalties, CPU thread/core-type/NUMA sweeps, and offload/collective/heterogeneous scaling (under both boost and sustained power).
2. **Benchmark a reference baseline:** Run an installed or fast-to-install general engine on identical hardware, workloads, and power/thermal conditions (falling back to the checkpoint's reference framework—or measured rooflines alone if disk/platform cannot run a reference engine—and documenting the omission). Log accessible telemetry and exact commands in `BENCHMARKS.md`.
3. **Stop / narrow-scope reality check:** If the reference baseline already sits within ~10–15% of measured silicon roofline on the user's primary workload, report that honestly and narrow custom work strictly to the measured gap (e.g., missing quant, drafter, or accelerator offload)—or confirm with the user before building a full replacement.

---

## Stage 3: Narrow Design & Core-First Plan (`DESIGN.md`)

Write a tight `DESIGN.md` grounded directly in Stage 2 measurements and scoped strictly to this `(checkpoint, hardware, goal)` triple:

1. **Math & quantization mapping:** Match weights/activations to native hardware ops. Preserve already-quantized weights bit-exact unless a faster native op delivers a verified net quality + speed win; gate any custom quantization on quality metrics **and** end-to-end speedup.
2. **Custom kernel vs. vendor library rule:** Do not hand-write compute-bound standard GEMMs or attention where Stage 2 proved vendor BLAS/libraries already hit ≥90–95% of silicon roofline. Focus custom kernels on bandwidth-bound decode, quantized unpack/epilogue fusion, non-standard ops, and underperforming accelerators.
3. **Anti-NIH plumbing rule:** Zero-bloat applies to the **hot compute/memory path**, not peripheral plumbing. Reuse minimal battle-tested libraries or a thin wrapper around the engine's C ABI for HTTP/SSE/JSON, tokenization, chat templates, and media decoding unless profiling proves host overhead matters.
4. **Vertical-slice core-first ordering:** Build and verify a minimal, roofline-audited single-stream text core (`M=1` decode + prefill) passing full-model parity **first**. Only after the core is green and fast, layer optional features one at a time (speculative → batched serving → heterogeneous → multimodal), gating each on a measured win.
5. **Memory budget & milestones:** Budget weights, states/KV, workspaces, and OS headroom; define milestones with explicit Stage 2 roofline stop criteria.

---

## Stage 4: Hardware-Tailored Weight Layout & Converter

Select the layout matching the target hardware and precision ([references/kernel-and-format-engineering.md](./references/kernel-and-format-engineering.md) §1):

- **Adapt layout to silicon:** OS-page-aligned SoA for GPU/accelerator sharing, `Mr × Nr × Kr` tile packing for CPUs, rank-sharded files for multi-GPU, split resident/host segments for offloading, hot-tier pinning for skewed weight reuse, or direct zero-copy mapping when the source checkpoint already fits native loads.
- **Bake wins offline:** Apply tile swizzling, power-of-2 row-stride anti-aliasing padding, pre-stacked parallel projections, lazy-mappable multimodal segments, exact metadata, and payload checksums on disk.
- **Stream conversion AND verification:** Convert and verify row-chunked/layer-by-layer (safely resolving cross-shard splits) so vocab tables never OOM host RAM; require **0 bit mismatches** on pack/unpack against the exact target quantized/FP tensors plus a live loader test.

---

## Stage 5: Core-First Build & Bounded Review Loop

Execute vertically—core text forward pass first, then optional features one at a time ([references/kernel-and-format-engineering.md](./references/kernel-and-format-engineering.md) §2–§3, [references/verification-and-benchmarking.md](./references/verification-and-benchmarking.md) §3–§4). Overlap disjoint coding/download/review tracks with non-overlapping file ownership, and **serialize all silicon timings** away from background builds/downloads.

1. **Tiered mechanical & codegen gates:**
   - **Every edit (fast):** `0`-warning `Release` build + affected unit/microkernel/poisoned-buffer (`0xFF`/`NaN` + guard-padding) tests.
   - **Kernel / memory-path edits:** codegen/spill audit (or pipeline/profiler stats on closed ISAs) + warm-cache coherency test on non-coherent shared paths.
2. **Milestone parity & equivalence gates (before optimizing or layering features):** Token-ID-for-token-ID tokenizer/template parity (raw encode/decode on base models), quantitative 1-layer/traced/full-model parity against a **same-precision/same-quant reference** (evaluating custom quantization quality vs. unquantized FP separately), determinism & graph-vs-eager equivalence, and live coherence/EOS checks.
3. **Bounded adversarial reviews & checkpointing:** Run independent adversarial reviews at **2–3 high-leverage milestones** (core parity green, optimized kernels/graphs done, pre-ship)—capped at **2–3 fix cycles per review**—and `git commit` + update a brief `PROGRESS.md` after each milestone so long runs stay cleanly resumable.

---

## Stage 6: Roofline Utilization Audit & Disciplined Trim Pass

1. **Profile without pipeline stalls:** Measure per-stage latency using non-draining async hardware events/profilers under isolated, matched power/thermal conditions.
2. **Audit utilization vs. baselines:** Report achieved throughput against the applicable Stage 2 rooflines (cold-DRAM, warm-cache, or compute) and an interleaved A/B comparison against the Stage 2 reference baseline.
3. **Bounded trim pass:** Attack only the top measured bottlenecks (max **3 failed hypotheses per bottleneck** before documenting and moving on). Re-verify every gain at target steady-state clocks/power and **revert any change or custom quant without a clear net win**.
4. **Stop honestly at diminishing returns:** Once primary workloads approach measured silicon ceilings, clean up discarded experimental multi-GB weights and ship.

---

## Stage 7: Ready-to-Run Interface & Clean Handoff

1. **Production defaults out of the box:** Enable all verified accelerations by default (with symmetric `--<feature>`/`--no-<feature>` toggles), inherit sampling/stop/reasoning defaults from checkpoint metadata when present (sensible fallbacks for base models), and size default context to the Stage 1 memory envelope.
2. **Clean CLI (reproducible flags):** Provide subcommands for generation, conversion (when applicable), and server (if selected), plus media flags (`--image`/`--audio`) and architecture-native knobs when enabled. Keep flags strictly reproducible (never silently mutate global state from one-shot invocations); route reasoning tags cleanly to `stderr` vs. final answers to `stdout` when supported; keep the binary local and document optional `PATH` installation rather than modifying user `PATH` unasked.
3. **Local OpenAI-compatible HTTP/SSE server (when selected):** Wrap the engine ABI with lightweight battle-tested HTTP/JSON plumbing exposing `/v1/completions`, `/v1/chat/completions`, `/v1/models`, and `/health` (SSE streaming, reasoning/tool/multimodal handling when supported, `/v1/completions`-primary on base models, timeouts, bounded concurrency or continuous batching, and clean shutdown on target OS termination signals with zero orphan processes).
4. **Clean handoff:** Ship a concise `README.md` (build, convert, run, optional serve, benchmark summary) and up-to-date `BENCHMARKS.md`. Keep working notes out of user-facing docs and do not push to external remotes or model hubs unless asked.
