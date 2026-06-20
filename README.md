# Etched Inference Time Compute Hackathon

Working repository for the Inference Time Compute Hackathon at Etched.

## Project Document

- [Detailed approach](docs/approach.md)
- [Infrastructure roadmap](docs/infrastructure-roadmap.md)
- [vLLM optimization focus](docs/vllm-optimization-focus.md)
- [vLLM improvement checklist](docs/vllm-improvement-checklist.md)
- [Benchmark plan for Prime Intellect](docs/benchmark-plan-prime-intellect.md)
- [GPU access checklist](docs/gpu-access-checklist.md)

## Participants

- Cognition
- Etched
- Mercor
- Anthropic
- Prime Intellect

## Kickoff Notes

- Cognition gave a general introduction and shared access for Devin Teams.
- A Cognition speaker name was not recorded in the notes.
- Adarsh Hiremath, Co-Founder of Mercor, introduced the Talent Marketplace / Applied AI track.
- Carter from Etched discussed the chip, system design, and cooling stack.
- Working interpretation from the room notes: Etched's differentiation is at the system and memory-architecture level, with emphasis on how SRAM and HBM are composed together, rather than on inventing a new silicon process.

## Memory Hierarchy Cube

The sketch below treats `SRAM`, `HBM`, and `DDRX` as the three axes of a simple 2x2x2 cube:

- Left to right: lower to higher `SRAM` emphasis
- Bottom to top: lower to higher `HBM` emphasis
- Front to back: lower to higher `DDRX` emphasis

This is a rough hackathon mental model, not a market map.

![Memory hierarchy cube](assets/memory-cube.svg)

### Reading The Cube

- `Etched` sits in the high-`SRAM`, high-`HBM`, low-`DDRX` corner.
- `Prime Intellect` is placed toward the high-`DDRX` side to reflect distributed infrastructure and broader system-memory orientation.
- `Cognition`, `Anthropic`, and `Mercor` are grouped in a lower direct-memory-focus cubelet because they were discussed more from the application, model, and marketplace layer than from the chip-memory stack itself.

## Overview

This repository is set up as the working space for hackathon code, experiments, and supporting materials.
