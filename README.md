# Sound Detox by Lil Grass Block

Research for a Windows-first, fully local browser that finds audio samples and Serum presets by how they actually sound. The goal is to spend less time browsing packs in Bitwig Studio and more time making music.

**Status: research and planning only.** No app, plugin binaries, pretrained weights, or proprietary sounds are included. Windows rendering reliability and electronic-timbre retrieval quality are not yet established.

- [Research](RESEARCH.md) — upstream code, model cards, capabilities, and evidence gaps.
- [Architecture](ARCHITECTURE.md) — proposed desktop, worker, storage, and search design.
- [Experiments](EXPERIMENTS.md) — repeatable Windows feasibility and listening tests.
- [Implementation plan](IMPLEMENTATION_PLAN.md) — milestones, dependencies, and go/no-go gates.
- [Risks](RISKS.md) — unresolved questions, mitigations, and fallback paths.

Start with experiments A (Serum rendering) and C (retrieval quality), with B providing the inference baseline. Build the production browser only after those gates have useful results.
