# Triantica Project Context & Maintainer Guide

**Last Updated:** 2026-12-17  
**Current Production Status:** ✅ **Phase 3 Complete (`TF-B15` Champion Deployed)** — Full $T^2$ Toroidal Manifold (`toroidalPlacement = true`) + Circular Convolutions (`ToroidalPad2D`) + Inference-Time Tactical Safety Filter (`topK = 12`).  
**Deployed Champion (`trainedAI_network.json`):** `TF-B15_best_network.json` (`99.0%` Peak / `95.9%` 10-Cycle Avg Raw 1-Ply Policy vs. `HeuristicPlayer`, **`100.0%` (`1,000W / 0L / 0D` across all 10 cycles) with Tactical Safety Filter**, `100.0%` vs. `RandomPlayer`).  
**Official 2D Baseline Branch:** `2d-variant` (Git tag `v1.0.0-2d`, powered by `TF-B14_best_network.json`: `90.0%` Peak / `80.1%` Avg vs. `HeuristicPlayer` under planar-corner / toroidal-enclosure hybrid topology).  
**Canonical Experiment Reference:** [`docs/training-book/09-experiment-reference.md`](./docs/training-book/09-experiment-reference.md) and [`dashboard/experiments.json`](./dashboard/experiments.json)  
**Architectural Roadmap:** [`docs/EXECUTION_ROADMAP.md`](./docs/EXECUTION_ROADMAP.md)

---

## Quick Start (Maintainer & Developer Commands)

```bash
npm test                  # Run all 20 automated validation tests (GridManager, Sessions, HumanGameLogger)
npm run test:ai           # Run AI integration tests (AI vs Random, AI vs AI)
npm run dev               # Start local Vite dev server (http://localhost:5173)
npm run build             # Build production bundle to dist/
npm run serve             # Start local Express API server on :8080
```

See [`README_QUICKSTART.md`](./README_QUICKSTART.md) for full training and evaluation CLI flags.

---

## Unified Architecture Overview

```
┌──────────────────────────────────────────────────────────────────────┐
│                  CORE GAME ENGINE (src/core/GridManager.js)          │
│  • Dual Face-Adjacency Manifold Graph G = (V_T, E_edge, E_vertex)    │
│  • Full T² Toroidal Topology (main) & Hybrid 2D (2d-variant)         │
│  • Canonical 10×10×18 One-Hot State Encoding (getCanonicalState)     │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │
             ┌─────────────────────┴─────────────────────┐
             ▼                                           ▼
┌─────────────────────────────────┐         ┌─────────────────────────────────┐
│     BROWSER / PWA CLIENT        │         │     NODE.JS TRAINING SERVER     │
├─────────────────────────────────┤         ├─────────────────────────────────┤
│ game.js (Phaser 3 Neon Manifold)│         │ src/server/train_tfjs.cjs       │
│  • 2.5D Tilted Toroidal Viewport│         │  • TFConvNetwork + ToroidalPad2D│
│  • Mode A Stencil / Mode B Ghost│         │  • QuiescenceMCTS.cjs (50 sims) │
│  • Easy / Medium / Hard AI Tiers│         │  • ReplayBuffer.cjs (45K FIFO)  │
│ AIPlayer.js (BrowserConvNetwork)│         │ src/ai/ConvNetwork.cjs (Pure JS)│
└────────────────┬────────────────┘         └────────────────┬────────────────┘
                 │                                           │
                 └─────────────────────┬─────────────────────┘
                                       ▼
                         ┌───────────────────────────┐
                         │ TELEMETRY & DATA PIPELINE │
                         ├───────────────────────────┤
                         │ src/data/GameLogger.js    │
                         │  • HumanGameLogger (FIFO) │
                         │ dashboard/data/TF-B*.json │
                         └───────────────────────────┘
```

---

## Key Repository Files & Status

| File | Purpose | Status |
| :--- | :--- | :--- |
| `src/core/GridManager.js` | Pure game logic, $T^2$ manifold graph, `isValidMove`, `executeMove`, `getCanonicalState` | ✅ Production |
| `src/ai/ConvNetwork.cjs` | Pure-JS 2-Head ConvNet (`ToroidalPad2D`) + $O(1)$ `countWouldBeEnclosed` + $5\times 5$ Safety Filter | ✅ Production |
| `src/server/train_tfjs.cjs` | Hardware-accelerated `@tensorflow/tfjs-node` self-play & 3-way evaluation pipeline | ✅ Production |
| `src/server/MCTS.cjs` | Batched PUCT Monte Carlo Tree Search (`mctsBatchSize = 8`, root-perspective backups) | ✅ Production |
| `src/server/QuiescenceMCTS.cjs` | Forced greedy enclosure-cascade rollouts at non-quiet MCTS leaves + root risk shaping | ✅ Production |
| `src/server/ReplayBuffer.cjs` | Sliding-window circular FIFO experience replay buffer (`45,000` default capacity) | ✅ Production |
| `AIPlayer.js` | Browser AI player (`BrowserConvNetwork` + Top-12 Safety Filter + `brain.js` legacy fallback) | ✅ Production |
| `src/players/AIPlayer.js` | Node.js `PlayerInterface` wrapper around `ConvNetwork.cjs` and legacy `brain.js` | ✅ Production |
| `src/players/HeuristicPlayer.js` | Deterministic greedy enclosure & cluster-expansion baseline opponent | ✅ Production |
| `src/data/GameLogger.js` | Unified match telemetry & `HumanGameLogger` (`schemaVersion: "2.0-canonical"`) | ✅ Production |
| `game.js` | Phaser 3 *Neon Manifold* UI (`BootScene`, `MenuScene`, `GameScene`, 2.5D toroidal viewport, tutorial) | ✅ Production |
| `trainedAI_network.json` | Deployed champion weights (`TF-B15_best_network.json`, Cycle 7) | ✅ Deployed |
| `docs/TRAINING_BOOK.md` | Entry point to the 18-chapter modular RL Training Book (`docs/training-book/`) | ✅ Complete (v4.3) |
| `tests/validate.js` | 20 automated validation tests covering engine rules, sessions, and `HumanGameLogger` | ✅ 20/20 Pass |

---

## Single Source of Truth for Experiment Results

To avoid stale or conflicting numbers across documentation files, **do not hardcode duplicate experiment summary tables** in general architecture or setup guides. Instead, reference:

1. **[`docs/training-book/09-experiment-reference.md`](./docs/training-book/09-experiment-reference.md):** Complete cross-stage benchmark table (`exp12` through `TF-B15`), telemetry signatures, and hyperparameter glossary.
2. **[`docs/training-book/11e-quiescence-mcts-and-torus-mastery.md`](./docs/training-book/11e-quiescence-mcts-and-torus-mastery.md):** Detailed cycle-by-cycle breakdown of `TF-B12`, `TF-B13`, `TF-B14`, and `TF-B15`.
3. **[`dashboard/experiments.json`](./dashboard/experiments.json) & `dashboard/data/*.json`:** Authoritative machine-readable telemetry rendered on the [Live Dashboard](https://augusto-espinel.github.io/Triantica/dashboard/).

---

## Critical Engineering Invariants & Lessons Learned

For the full forensic post-mortems of all 14 bugs discovered and fixed during development, see **[`docs/training-book/07-critical-bugs-and-audits.md`](./docs/training-book/07-critical-bugs-and-audits.md)**. Keep these core invariants in mind whenever modifying the engine or training loop:

1. **Diagonal Slot Geometry (`GridManager.getDiagonalGroup`):**
   - Group 0 (`╱` slash): rotations `0` and `2`. Group 1 (`╲` backslash): rotations `1` and `3`.
   - Two triangles in the same cell **must belong to the same diagonal group** and have opposite rotations (`rot0 + rot2` or `rot1 + rot3`). Crossing diagonals physically overlaps by 50% and is illegal.
2. **Canonical `10×10×18` Encoding (`GridManager.getCanonicalState`):**
   - Because two triangles in a full cell share the same diagonal group, the two 9-channel cell slots **must** be partitioned by `rotation < 2` (`Slot 0: rot ∈ {0, 1}`) vs. `rotation >= 2` (`Slot 1: rot ∈ {2, 3}`), never by diagonal group.
3. **Enclosure Extra-Turn Invariant & Risk Asymmetry:**
   - Claiming $\ge 1$ enclosed triangle grants an immediate extra turn (`claimed > 0` $\implies$ active player retains the turn). Therefore, an enclosing move **never** carries immediate opponent enclosure risk (`risk = 0`). Only non-enclosing moves (`claimed === 0`) pass the turn to the opponent and can leave 3-sided cavities vulnerable to opponent enclosure cascades.
4. **Policy Cross-Entropy Scaling (`TFConvNetwork.trainBatchWithIsolation`):**
   - Because MCTS policy targets $\pi(a)$ form a probability distribution summing to $1.0$ across 400 actions, cross-entropy loss must be **summed over the 400 actions and averaged over the batch** (`.neg().sum(-1).mean()`), never averaged over `256 × 400` (which dilutes policy gradients by $400\times$ relative to the Value Head).
5. **Node.js v20 LTS for Native `@tensorflow/tfjs-node` Bindings:**
   - `@tensorflow/tfjs-node` C++ bindings require the Node v20 LTS V8 ABI (`fnm use v20.20.2`). Pure-JS inference (`src/ai/ConvNetwork.cjs`, `npm test`) runs on any modern Node version (`v18–v25+`).

---

## Dashboard Data Management Workflow

GitHub Pages serves directly from the `main` branch root (`/`):
- **Game:** `https://augusto-espinel.github.io/Triantica/`
- **Dashboard:** `https://augusto-espinel.github.io/Triantica/dashboard/`
- **Training Book SPA:** `https://augusto-espinel.github.io/Triantica/docs/training-book/`

### Adding a New Training Experiment

1. **Run the training experiment:**
   ```bash
   fnm use v20.20.2
   node src/server/train_tfjs.cjs --cycles 10 --games 100 --architecture conv --mcts-sims 50 --quiescence-mode greedy --output dashboard/data/TF-B16.json
   ```
2. **Validate JSON integrity:**
   ```bash
   jq '.cycles | length' dashboard/data/TF-B16.json
   ```
3. **Register the run in `dashboard/experiments.json`**, then verify and clean `dashboard/data/`:
   ```bash
   ./scripts/publish-dashboard.sh
   ```
4. **Update the canonical experiment table** in `docs/training-book/09-experiment-reference.md`.
5. **Commit and push to `main`:**
   ```bash
   git add dashboard/ docs/training-book/09-experiment-reference.md
   git commit -m "docs(experiments): add TF-B16 telemetry and reference entry"
   git push origin main
   ```
