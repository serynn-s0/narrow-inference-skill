# Rooflines, Parity Gates & Bounded Review Protocol

Use this reference across **Stages 2, 5, and 6**.

---

## 1. Silicon Roofline Measurement Rules

1. **Memory bandwidth (cold-DRAM & warm-cache):**
   - Measure cold-cache streaming over buffers `≥ 4–8×` larger than the largest on-chip cache (`L3`/`LLC`/`SLC`), rotating/flushing cache lines between iterations.
   - For high-reuse cores (e.g., looped blocks), also measure warm L2/L3/SRAM working-set bandwidth at the core's exact byte footprint.
   - On CPUs, sweep thread count, physical vs. SMT, P-core vs. E-core, and NUMA-local vs. remote allocations.
2. **Compute roofline:** Benchmark synthetic native instruction peaks and vendor BLAS on the checkpoint's exact `[M, K] × [K, N]` projection shapes.
3. **Pools, interconnects & power regimes:** Measure `M=1` GEMV and `M>>1` GEMM across all platform-exposed memory pools; measure pinned Host↔Device DMA (if offloading) and P2P/collective latency & bandwidth (if multi-GPU); verify heterogeneous/multi-device scaling under **both boost and sustained/TDP-capped regimes**.

---

## 2. Controlled Benchmarking & Telemetry Discipline

- **Strict isolation:** Pause competing builds, downloads, and heavy background jobs before taking any silicon timing. Parallelize disjoint code/download/review tracks, but **always serialize silicon benchmarks**.
- **Thermally fair, non-draining measurements:** Run a brief pre-burn warmup, use steady-state windows, and profile per-stage latency with non-draining async hardware events/profilers (never synchronous device-drain barriers inside per-layer loops).
- **Telemetry & clock-regime checks:** Record all unprivileged accessible telemetry (clocks, power, temperature, AC/battery, background load; note unavailable sensors rather than blocking). Run interleaved A/B comparisons against baselines on identical prompts/settings, and re-verify every micro-optimization at full target steady-state clocks.
- **Workload-matched metrics:** Single-stream (`pp`, `tg`, speculative acceptance & `tok/cycle`, avg loop/refinement steps if adaptive/iterative, multimodal encoder latency if enabled, `%` of applicable Stage 2 rooflines); multi-user serving (`TTFT`, `ITL` p50/p95, aggregate `tok/s` across concurrency sweeps).

---

## 3. Tiered Mechanical, Parity & Lifecycle Gates

### A. Every Edit (Fast Loop)
- **`0` compiler warnings** (`Release` build).
- **Affected unit, microkernel & poisoned-buffer tests:** Pre-fill outputs with `0xFF`/`NaN` plus guard padding around stride-padded tensors; verify affected kernels against FP64/FP32 reference on synthetic edge shapes (tiny dims, non-multiple tails, zero/extreme/`NaN` values) and real loaded weights.

### B. Kernel & Memory-Path Edits
- **Codegen / resource audit:** On open-ISA toolchains (CUDA/SASS, HIP/AMDGPU, CPU asm/objdump), verify `0` unintended register/stack spills, `0` accidental software-emulated math or scalar gathers, and `0` redundant hot-loop transcendentals. On closed-ISA toolchains (Metal, Vulkan/SPIR-V, proprietary NPUs), audit compiler pipeline stats, occupancy/shared-memory limits, and hardware profiler counters.
- **Warm-cache coherency (non-coherent shared paths):** Run an explicit `Device A read → Device B overwrite → Device A read` warm-cache coherency test.

### C. Milestone & Integration Gates (Core Parity, Post-Optimization, Pre-Ship)
- **Tokenizer & template parity:** Verify encode/decode token-ID-for-token-ID against the reference tokenizer (including chat templates, roles, UTF-8, and reasoning/tool tags when present; raw encode/decode on base models).
- **Implementation fidelity (same-precision / same-quant reference):** Compare real-weight 1-layer, Stage 0 traced-intermediate (including early-exit/state evolution), and full-model outputs against a reference using the **same precision/quantization** (plus media preprocessing/encoder parity if multimodal):
  - Single-layer cosine similarity `≥ 0.9999` (tight max relative error).
  - Full-model next-token logit cosine `≥ 0.999`, KL divergence `< 1e-3`, and high top-1/top-5 agreement on calibration prompts (on deep low-precision models, verify per-layer parity first if benign FP accumulation slightly exceeds `1e-3`; do not chase harmless FP tie-breaks deep in a rollout).
- **Custom quantization quality (only when newly quantizing an FP checkpoint):** Evaluate perplexity delta and logit KL against the original unquantized FP checkpoint separately against expected error for that bitwidth (do not expect `KL < 1e-3` from 4-bit PTQ), plus live coherence and clean EOS checks across diverse prompts.
- **Determinism & lifecycle equivalence:** Deterministic (`temp=0`/fixed-seed) runs are 100% bit-exact across repeats; GPU execution-graph mode matches eager mode bit-for-bit; multi-device matches single-device within FP reduction-order tie tolerance (or matches a distributed/offloaded reference when sharded); speculative decoding preserves exact greedy/stochastic distributions; sliding-window/recurrent/paged-KV tests cover wraparound, rollback, and exact `max_ctx` teardown; servers shut down cleanly on target OS termination signals with active/slow clients and zero orphans.

---

## 4. Bounded Adversarial Review & Checkpointing Protocol

1. **Separate tiered gates from adversarial reviews:** Run §3A/B/C at their respective cadences; schedule full independent adversarial reviews (separate review subagent/thread or fresh-eyes audit pass) at **2–3 high-leverage milestones**—after core end-to-end parity, after optimized kernels/graphs, and pre-ship.
2. **Adversarial scope:** Reviewer actively tries to break math fidelity, codegen/occupancy, races/barriers/coherency, async teardown UAFs, integer overflows, tail-warp divergence, and benchmark fairness—returning `VERDICT: PASS` or `VERDICT: REVISE` with `CRITICAL`/`MAJOR`/`MINOR` file:line findings.
3. **Hard iteration caps & durable state:** Fix `CRITICAL`/`MAJOR` findings with regression tests, capped at **2–3 fix cycles per review** (and max **3 failed optimization hypotheses per bottleneck** in Stage 6) before documenting remaining edge trade-offs and moving forward. Commit clean milestones to git and update a concise `PROGRESS.md` so long autonomous runs remain resumable.
