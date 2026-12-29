# Verification, Benchmarking & Adversarial Review Protocol

Use this reference across **Stage 3 (Baselines)**, **Stage 5 (Review Loop)**, and **Stage 6 (Roofline Audit & Trim Pass)**.

---

## 1. Silicon Roofline Measurement Rules

1. **Memory bandwidth rooflines (cold-DRAM & warm-cache):**
   - Measure cold-cache read-only and read/write streaming over buffers at least 4–8× larger than the largest on-chip cache (L3/LLC/SLC), rotating or flushing cache lines between timed iterations.
   - When an architecture reuses a small weight block repeatedly per token (e.g., looped/recurrent-depth cores), also measure warm L2/L3/SRAM working-set bandwidth at that core's exact byte footprint so decode rooflines reflect true cache residency rather than underestimating against cold DRAM.
   - Report median and min latency alongside achieved GB/s and `%` of theoretical bus bandwidth.
   - **CPU-only sweep:** Sweep thread counts, physical vs. SMT cores, performance vs. efficiency cores (on hybrid CPUs), and NUMA-local vs. NUMA-remote allocations to find the true peak-bandwidth core set and thread count.
2. **Compute roofline (true prefill / batched ceiling):**
   - Benchmark both synthetic peak instruction loops and vendor BLAS on the checkpoint's actual projection matrix dimensions (`[M, K] × [K, N]`).
3. **Memory-pool, interconnect & contention matrix:**
   - Measure `M=1` GEMV and `M>>1` GEMM across whichever memory pools the platform exposes (device-local/private, cacheable vs. coherent shared, pinned host, NUMA-local) to catch cache-bypass or access penalties immediately.
   - **Offload & multi-GPU interconnects:** Measure pinned Host↔Device DMA bandwidth (when offloading) and peer-to-peer/collective latency & bandwidth on exact activation message sizes (when multi-GPU).
   - **Multi-device / heterogeneous scaling:** Measure solo throughput, simultaneous compute-bound scaling, and decode-bus contention under **both peak/boost and sustained/power-capped regimes**.

---

## 2. Controlled Benchmarking, Isolation & Telemetry Discipline

Every entry in `BENCHMARKS.md` must be reproducible and free of confounding factors:

- **Benchmark isolation:** Pause competing builds, weight downloads, and heavy background processes before taking any silicon timing. Parallelize disjoint coding/download/review tracks, but **always serialize silicon benchmarks**.
- **Thermally fair windows:** Run a brief pre-burn warmup before timing, and keep timed windows long enough to reflect steady-state behavior.
- **Non-draining async profiling:** Measure per-stage engine latency (`--profile`) using async hardware events or non-draining profilers—never insert synchronous device-drain barriers inside per-layer profiling loops, which distort timings and hide overlap.
- **Telemetry alongside every result:** Record device clocks (core + memory/fabric), power draw, temperature, power mode (AC vs. battery on laptops), and background CPU/GPU load (all metrics accessible without privileged overrides; note unavailable sensors explicitly rather than blocking).
- **Interleaved A/B testing:** When comparing engine revisions or comparing against an external reference engine/framework, run them back-to-back / interleaved in the same power and thermal state on identical prompts, token counts, sampling parameters, and reasoning settings.
- **Beware clock-regime traps:** Re-verify every micro-optimization under full target steady-state clocks and power—tile sizes or Split-K settings tuned while thermally throttled or on battery can regress at full bandwidth.
- **Workload-matched metrics:**
  - Single-stream / long-context: prompt prefill (`pp`), decode/generation (`tg`), speculative acceptance & `tok/cycle`, average loop/refinement steps per token or block (when adaptive/iterative), multimodal preprocessing + encoder latency (when enabled), `%` of theoretical and Stage 3 measured silicon rooflines.
  - Batched multi-user serving (when selected in Stage 1): `TTFT`, `ITL`/TPOT (`p50`/`p95`), and aggregate throughput (`tok/s`) across concurrency sweeps (`B = 1, 2, 4, 8, ...`).

---

## 3. Numerical Parity, Codegen & Safety Gates

Require every milestone to pass automated gates before sign-off:

- **Zero compiler warnings** across the full `Release` build.
- **Codegen & resource audit (adapted to toolchain visibility):**
  - **Open-ISA / exposed-metadata toolchains** (e.g., CUDA/SASS, HIP/AMDGPU, CPU asm/objdump): inspect compiled objects on hot kernels and inner micro-kernels for `0` unintended register/stack spills, `0` accidental software-emulated math or unintended scalar gathers, and `0` redundant hot-loop transcendentals (precompute frequency/trig tables).
  - **Closed-ISA toolchains** (e.g., Metal, Vulkan/SPIR-V, proprietary NPUs): audit compiler pipeline statistics, threadgroup/shared-memory limits, occupancy, and hardware profiler counters for spill/bandwidth/ALU bottlenecks.
- **Poisoned-buffer & sentinel verification:** Pre-fill output buffers with non-zero sentinel bytes (`0xFF` / `NaN`) and add guard padding around stride-padded tensors so uninitialized writes, skipped tail threads, and out-of-bounds accesses fail loudly.
- **Warm-cache coherency test (non-coherent / software-managed shared-memory paths):** Explicitly test `Device A read → Device B overwrite → Device A read` on an already-warm cache line so stale cache-visibility bugs fail immediately instead of passing on cold buffers.
- **Microkernel numerical parity:** Compare custom kernels against an independent FP64/FP32 reference on both synthetic edge shapes (tiny dims, non-multiple tails, zero/extreme values, `NaN`/subnormal checks) and real weights loaded from the engine's loader.
- **Tokenizer & template parity gate:** Verify native encode/decode token-ID-for-token-ID against the checkpoint's reference tokenizer—including chat templates, roles, UTF-8/emoji, and reasoning/tool tags **when present** (raw encode/decode for base models).
- **End-to-end reference forward & modality parity gate:** Verify traced intermediate checkpoints (critical for novel/looped/dynamic-depth/diffusion architectures—including early-exit halting decisions and multi-step state evolution), 1-layer, and full-model logits / top-k agreement / greedy continuation on real weights against the checkpoint's reference implementation (or reference runtime / exact dequant math when no modeling script exists), plus media preprocessing + encoder parity when multimodal is enabled, and live coherence / clean EOS sanity checks.
- **Determinism & runtime equivalence:**
  - Deterministic (`temp=0` / fixed-seed) outputs are 100% bit-exact across repeated runs.
  - On GPU/accelerator targets, execution-graph mode matches eager mode bit-for-bit.
  - Multi-device / heterogeneous equivalence: when the model fits on one device, compare against single-device output (allowing for floating-point reduction-order differences on near-tie logits); when the model only fits sharded across devices, verify layer-by-layer and full-model logit parity against a distributed or CPU-offloaded reference run.
  - Speculative decoding preserves exact greedy output (and exact distribution under stochastic verification).
  - Sliding-window / recurrent / paged-KV tests exercise wraparound past `window_size`, speculative rollback, and exact `max_ctx` boundary teardown.
- **Server & lifecycle hardening:** Test clean shutdown on OS termination signals (`SIGTERM`/`SIGINT` on POSIX; console control events on Windows) with active/slow clients (`0` hung workers, `0` orphan processes), malformed HTTP/JSON/UTF-8 inputs, and clean LIFO resource release after async queue drain.

---

## 4. Adversarial Review Loop Protocol

Structure every milestone around a strict separation of **implementation** and **independent adversarial review**:

1. **Implement:** Write the milestone's code, unit/parity tests, and hardware microbenchmarks. Run all builds, warning/codegen checks, tests, and isolated benchmarks before handing off.
2. **Adversarial Review:** Delegate to an independent reviewer (a separate review subagent/thread if the harness supports it, or an explicit fresh-eyes adversarial audit pass) tasked with *trying to break the milestone*:
   - Verify exact mathematical alignment with the checkpoint's reference implementation.
   - Audit hot-kernel codegen/ISA or pipeline/profiler stats, register/occupancy pressure, software-emulated math, memory coalescing, bank conflicts, and roofline efficiency.
   - Hunt for data races, missing barriers, cache-coherency bugs, async use-after-free on teardown, integer overflows, and partial-wave/tail divergence.
   - Audit benchmark fairness (isolation, cache flushes, thermal/power parity, post-run output verification).
   - Return a structured verdict: **`VERDICT: PASS`** or **`VERDICT: REVISE`** with severity-tagged findings (`CRITICAL`, `MAJOR`, `MINOR`) and concrete file/line references.
3. **Iterate:** Fix all `CRITICAL` and `MAJOR` findings (plus trivial `MINOR` polish), add regression tests for every bug caught, re-run all verification gates, and re-submit to the reviewer until **`VERDICT: PASS`** with zero blocking findings.
4. **Milestone Sign-Off:** Before closing major architectural milestones (baselines, weight layout/loader, core kernels, accelerator/multi-device/multimodal/serving integration, full runtime/server), perform a deeper full-scope audit across module boundaries and resource lifetimes, then commit/tag the clean milestone state.
