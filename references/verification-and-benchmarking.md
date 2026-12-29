# Verification, Benchmarking & Adversarial Review Protocol

Use this reference across **Stage 3 (Baselines)**, **Stage 5 (Review Loop)**, and **Stage 6 (Roofline Audit & Trim Pass)**.

---

## 1. Silicon Roofline Measurement Rules

1. **Cold-cache bandwidth (true decode ceiling):**
   - Measure read-only and read/write streaming over buffers at least 4–8× larger than the largest on-chip cache (L3/LLC/SLC), rotating or flushing cache lines between timed iterations.
   - Report median and min latency alongside achieved GB/s and % of theoretical bus bandwidth.
2. **Compute roofline (true prefill ceiling):**
   - Benchmark both synthetic peak instruction loops and vendor BLAS on the checkpoint's actual projection matrix dimensions (`[M, K] × [K, N]`).
3. **Memory-pool & contention matrix:**
   - Measure `M=1` GEMV and `M>>1` GEMM across every candidate memory pool (device-local vs. cached shared vs. coherent shared vs. NUMA-remote) to catch L2-bypass or interconnect regressions immediately.
   - If using multiple compute units, measure solo throughput, simultaneous compute-bound scaling, and decode-bus contention under identical thermal/power conditions.

---

## 2. Controlled Benchmarking & Telemetry Discipline

Every entry in `BENCHMARKS.md` must be reproducible and free of confounding factors:

- **Thermally fair windows:** Run a brief pre-burn warmup before timing, and keep timed windows long enough to reflect steady-state behavior.
- **Telemetry alongside every result:** Record device clocks (core + memory/fabric), power draw, temperature, power mode (AC vs. battery on laptops), and background CPU/GPU load.
- **Interleaved A/B testing:** When comparing two engine revisions or comparing against an external reference engine, run them back-to-back / interleaved in the same power and thermal state on identical prompts, token counts, sampling parameters, and reasoning settings.
- **Beware clock-regime traps:** Never finalize a micro-optimization tuned while thermally throttled or on battery without re-verifying at full target power/clocks—tile sizes and Split-K choices that win at low clocks can regress at full memory bandwidth.
- **Honest utilization reporting:** Report achieved decode bandwidth as `% of theoretical` **and** `% of measured cold-cache roofline`, and achieved prefill/serving compute as `% of measured compute peak`.

---

## 3. Numerical Parity & Safety Gates

Require every milestone to pass automated tests before sign-off:

- **Zero compiler warnings** across the entire build (`Release` mode).
- **Zero register spills** on hot GPU/accelerator kernels (verified from compiled object/assembly metadata).
- **Poisoned-buffer & sentinel verification:** Pre-fill output buffers with non-zero sentinel bytes (`0xFF` / `NaN`) and add guard padding around stride-padded tensors so uninitialized writes, skipped tail threads, and out-of-bounds accesses fail loudly.
- **Reference numerical parity:** Compare custom kernels against an independent FP64/FP32 reference on both synthetic edge shapes (tiny dims, non-multiple tails, zero/extreme values, `NaN`/subnormal checks) and real weights loaded from the packed container.
- **End-to-end determinism & equivalence:**
  - Greedy (`temp=0`) outputs must be 100% bit-exact across repeated runs.
  - Execution-graph mode must match eager mode bit-for-bit.
  - Heterogeneous / multi-device prefill must match single-device prefill on greedy token outputs.
  - Speculative decoding must preserve exact greedy output (and exact distribution under stochastic verification).
  - Sliding-window / long-context tests must exercise wraparound past `window_size` including rollback.
- **Server & lifecycle hardening:** Test `SIGTERM` shutdown with active/slow clients (`0` hung workers, `0` orphan processes), malformed HTTP/JSON/UTF-8 inputs, and exact `max_ctx` boundary teardown.

---

## 4. Adversarial Review Loop Protocol

Structure every milestone around a strict separation of **implementation** and **independent adversarial review**:

1. **Implement:** Write the milestone's code, unit/parity tests, and hardware microbenchmarks. Run all builds, spill/warning checks, tests, and benchmarks before handing off.
2. **Adversarial Review:** Delegate to an independent reviewer (a separate review subagent/thread if the harness supports it, or an explicit fresh-eyes adversarial audit pass) tasked with *trying to break the milestone*:
   - Verify exact mathematical alignment with the checkpoint's reference implementation.
   - Inspect hot-kernel ISA/assembly, register pressure, memory coalescing, bank conflicts, and roofline efficiency.
   - Hunt for data races, missing barriers, cache-coherency bugs, async use-after-free on teardown, integer overflows, and partial-wave/tail divergence.
   - Audit benchmark fairness (cache flushes, thermal/power parity, post-run output verification).
   - Return a structured verdict: **`VERDICT: PASS`** or **`VERDICT: REVISE`** with severity-tagged findings (`CRITICAL`, `MAJOR`, `MINOR`) and concrete file/line references.
3. **Iterate:** Fix all `CRITICAL` and `MAJOR` findings (plus trivial `MINOR` polish), add regression tests for every bug caught, re-run all verification gates, and re-submit to the reviewer until **`VERDICT: PASS`** with zero blocking findings.
4. **Milestone Sign-Off:** Before closing major architectural milestones (baselines, container/loader, core kernels, accelerator/multi-device integration, full runtime/server), perform a deeper full-scope audit across module boundaries and resource lifetimes, then commit/tag the clean milestone state.
