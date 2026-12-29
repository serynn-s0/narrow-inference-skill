# narrow-inference-skill

General agent skill for building a narrow, hardware-tailored LLM inference engine from a model checkpoint on any hardware (GPUs, unified-memory APUs/SoCs, multi-GPU nodes, heterogeneous compute + accelerators, or CPUs).

## Install

Clone or copy this repository into your agent's skills directory (for example `~/.gemini/config/skills/narrow-inference-skill` or `.agents/skills/narrow-inference-skill`).

## Usage

Paste a model checkpoint or repository and invoke the skill. It probes your hardware and checkpoint, asks brief goal-framing questions (workload, quality vs. speed, compute scope, memory/context budget), then runs autonomously to produce a tuned engine, packed weight layout, roofline benchmarks, CLI, and optional local OpenAI-compatible server.
