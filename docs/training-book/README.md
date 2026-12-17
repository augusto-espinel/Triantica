# Triantica: A Practical Guide to Reinforcement Learning

**From Zero to RL Practitioner — Learning Through a Real Game AI Project**

---

## About This Guide

This document is both a training journal and a comprehensive introduction to reinforcement learning (RL). If you're not an ML engineer but want to understand RL through hands-on experience, this guide walks through every concept, mistake, and breakthrough from the Triantica project.

**What is Triantica?** A grid-based strategy game where players place triangles to enclose territory. The AI learns through self-play reinforcement learning — playing millions of games against itself and improving over time.

**What you'll learn:**
- Core RL concepts (policy networks, actor-critic evaluation, MCTS search, and exploration vs exploitation)
- How 2D convolutional filters scan canonical board tensors to detect spatial geometry (diagonals, corners, and enclosures)
- How the Policy Head ("where to play") and Value Head ("who is winning") collaborate inside MCTS and during backpropagation
- Exact matrix and tensor dimensions at every layer—and how they map to Apple M2 Ultra Unified Memory and Metal GPU cores
- How to diagnose and fix subtle engine, search, encoding, and loss-scaling bugs when an AI appears to learn but fails to win

**Prerequisites:** Basic programming knowledge. No ML background required.

> 📰 **Companion Narrative Essay (Substack):** Want the story behind the 15-day engineering sprint, the Ljubljana debugging moments, and the token economics in plain prose? Read **[*"How I Overspent on Tokens to Build a Game Nobody Might Ever Play and Trained It to Beat Me — And Why I Would Encourage You to Try the Same"*](https://substack.com/home/post/p-223955141)** ([canonical Substack URL](https://epsilen.substack.com/p/how-i-overspent-on-tokens-to-build)).

> **Modular Chapter Layout:** To make updates fast and prevent LLM context-window saturation, the Training Book is organized into standalone chapter files under `docs/training-book/` (with Chapter 11 further split into 5 sub-parts `11a`–`11e`, keeping every file under 500 lines).

---

## Table of Contents

| Chapter | File | Scope & Key Topics |
|---------|------|--------------------|
| **1** | **[The Game: Why Triantica is Interesting for RL](./01-the-game.md)** | Game rules, $T^2$ toroidal topology, enclosure cascades, and the 3-stage state representation evolution (`401` flat → `10×10×18` canonical → $T^2$ circular manifold). |
| **2** | **[RL Fundamentals Through This Project](./02-rl-fundamentals.md)** | The RL loop, policies, Policy Gradient vs Actor-Critic vs AlphaZero MCTS, credit assignment, exploration vs exploitation, and telemetry metrics. |
| **3** | **[The Architecture Journey: brain.js → TensorFlow.js](./03-architecture-journey.md)** | Phase 1 (`brain.js` CPU baseline) to Phase 2 (`@tensorflow/tfjs-node`), migration challenges, and forensic comparison of `exp20` vs `TF-B1`. |
| **4** | **[Hardware: Mac Studio M2 Ultra & Matrix Sizing Deep Dive](./04-hardware-m2-ultra.md)** | Unified memory architecture, exact tensor dimensions at every layer, Apple AMX / Accelerate vs Metal GPU dispatch, and wall-clock cycle breakdown. |
| **5** | **[Parameters Explored](./05-parameters-explored.md)** | Hyperparameter overview across Phases 1–6, learning rate schedules (constant vs cosine annealing), and loss weighting. |
| **6** | **[Training Strategies](./06-training-strategies.md)** | Pure self-play, mixed opponents ("Learn from the Master"), $TD(\lambda)$ cluster shaping vs true Value Critics, and sliding-window FIFO replay. |
| **7** | **[Critical Bugs, Forensic Audits, and Why They Matter](./07-critical-bugs-and-audits.md)** | Detailed post-mortems of all 14 critical bugs across training, perspective encoding, MCTS value backups, and batched quiescence search. |
| **8** | **[The Heuristic Wall: Architectural Limits & How We Broke It](./08-the-heuristic-wall.md)** | Why feedforward networks plateaued at `0%` vs Heuristic, and the 5-stage architectural climb (`0% → 63% → 90% → 100%`). |
| **9** | **[Experiment Reference](./09-experiment-reference.md)** | Complete cross-stage experiment results table (`exp12` through `TF-B15`), telemetry signatures, and parameter glossary. |
| **10** | **[Key Takeaways for RL Practitioners](./10-key-takeaways.md)** | Core engineering lessons, diagnostic checklists, recommendations for board-game RL projects, and further reading. |
| **11** | **[Deep Dive Overview: Convolutions, Dual Heads, MCTS & Consolidation](./11-deep-dive-convolutions-mcts.md)** | Chapter 11 hub & baseline-vs-champion comparison table across Phases 1–6. |
| **↳ 11A** | **[Phase 1 & 2: Replay Buffer & Canonical ConvNet Encoding](./11a-replay-and-conv-encoding.md)** | Experience Replay Buffer (`ReplayBuffer.cjs`), Canonical `10×10×18` 1-to-1 Slot Encoding, 3-Layer `Conv2D` receptive fields, and Policy/Value head wiring. |
| **↳ 11B** | **[Phase 2 Results & Milestone Runs (`TF-B5` → `TF-B13`)](./11b-milestone-runs-tf-b5-to-b13.md)** | Experimental progression (`TF-B5` to `TF-B13`), the `400x` Policy CE sum fix, and theoretical analysis of Initial Error sawtoothing across cycles. |
| **↳ 11C** | **[Phase 3 & 4: Value Head (Actor-Critic) & Batch Normalization](./11c-actor-critic-and-batchnorm.md)** | Actor-Critic shared trunk design, Value MSE loss dynamics, and stabilizing deep convolutional layers with `BatchNormalization`. |
| **↳ 11D** | **[Phase 5: Monte Carlo Tree Search (MCTS) Theory & Implementation](./11d-mcts-theory-and-implementation.md)** | Complete PUCT MCTS derivation, 4-step search loop, M2 Ultra batched leaf evaluation, virtual loss, Dirichlet noise, and annotated `MCTS.cjs` code. |
| **↳ 11E** | **[Phase 5.5 & 6: Quiescence MCTS, Full Torus ($T^2$) Mastery & Summary](./11e-quiescence-mcts-and-torus-mastery.md)** | Horizon effect & enclosure cascades, `QuiescenceMCTS.cjs` math, `TF-B14` (45K FIFO pure self-play), `TF-B15` (`ToroidalPad2D` + Safety Filter), and Phase 1–6 summary. |
| **12** | **[Toroidal 3D Visualization, Dual-View Projection & Human Telemetry](./12-toroidal-3d-and-telemetry.md)** | 2.5D tilted toroidal viewport (`game.js`), parametric 3D ring torus projection, and continuous human match telemetry (`HumanGameLogger`). |
| **Appendices** | **[Appendices A, B & C: Commands, Project Structure & Telemetry](./appendices.md)** | Reproducible CLI commands for all 6 phases, repository directory tree, and dashboard JSON schema. |
| **↳ D** | **[AI-Assisted Engineering Token Economics (GLM-5 vs Argon)](./appendix_d.md)** | OpenRouter server-side billing reconciliation, model cost efficiency, daily spend vs. Git milestones, compaction thrashing diagnosis, and 65–75% reduction playbook. |

---

## Interactive Reader (Zero-Build SPA)

This Training Book ships with a custom **Zero-Build Single-Page Application** reader that provides an enhanced reading experience on both GitHub Pages and local development:

- **Open `index.html`** in any browser — no build step, no Node server required
- Dynamic Markdown rendering via **Marked.js** with full **KaTeX** math support
- **SPA hash routing** (`#/ch01`, `#/ch11e`) for deep-linkable chapters
- **Full-text search** across all 18 chapter files (press `/` to focus)
- **Reading progress** tracking via `localStorage`
- **Syntax highlighting** (Highlight.js) for code blocks
- **Mermaid.js** diagram rendering for flowcharts
- **Neon Manifold** visual theme (Obsidian Void `#03060C` + Cyber-Glass accents)

### Visual Assets

| Type | Files | Purpose |
|------|-------|---------|
| **SVG Diagrams** | `assets/diagrams/*.svg` (11 files) | Vector architecture diagrams, topology visualizations, training loop flows, token economics charts |
| **Screenshots** | `assets/*.png` (5 files) | In-game captures showing toroidal viewport, dashboard telemetry, gameplay |

All diagrams are **pure SVG** — infinitely scalable, no rasterization artifacts. The original ASCII box-drawing versions are preserved inside collapsible `<details>` sections within each chapter for offline/reference reading.

### Running Locally

```bash
# Option 1: Open directly
open docs/training-book/index.html

# Option 2: Python HTTP server (for GitHub Pages parity)
cd docs/training-book && python3 -m http.server 8080
# → http://localhost:8080

# Option 3: Deploy to GitHub Pages
# Push to main branch; the docs/ folder is served automatically
```

---

**Version:** 4.3 (Modular Chapter Edition — Phase 1 to Phase 6 Full Torus $T^2$ Mastery)  
**Reference Training Runtime:** TensorFlow.js (`@tensorflow/tfjs-node`) on Apple Silicon (AMX / Accelerate / Unified Memory); portable to Linux/Windows CPU/CUDA (`@tensorflow/tfjs-node-gpu`), pure-JS inference (`src/ai/ConvNetwork.cjs`), or external PyTorch/JAX pipelines.
