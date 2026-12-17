# Metrics Integration Guide

## Metrics in the Training Pipeline (`src/server/train_tfjs.cjs`)

The TensorFlow.js self-play training pipeline (`src/server/train_tfjs.cjs`) records per-cycle self-play, gradient optimization, and 3-way evaluation telemetry automatically into `dashboard/data/*.json`.

> **Canonical Experiment Reference:** For complete benchmark tables and diagnostic interpretations across all architectural stages (`exp1` through `TF-B15`), see **[`docs/training-book/09-experiment-reference.md`](./training-book/09-experiment-reference.md)** and the **[Live Telemetry Dashboard](https://augusto-espinel.github.io/Triantica/dashboard/)** (`dashboard/experiments.json`).

---

## Tracked Per-Cycle Metrics

| Metric | JSON Location | What It Measures |
| :--- | :--- | :--- |
| **`openingDiversity`** | `selfPlay` | Shannon entropy of first-move distribution (in bits; max $\approx 6.6\text{ bits}$ for 100 unique openings). |
| **`boardDiversity`** | `selfPlay` | Shannon entropy of terminal board state distributions (in bits). |
| **`winsByOpponent`** | `selfPlay` | Self-play win/loss/draw breakdown by opponent type (`network`, `heuristic`, `random`) and P1/P2 role. |
| **`scoresByOpponent`** | `selfPlay` | Contiguous triangle cluster score statistics (`mean`, `median`, `max`, `min`) per opponent type. |
| **`initialError`** | `training` | Combined Policy CE + Value MSE loss (or legacy MSE) at Epoch 1 on newly generated cycle data. |
| **`finalError`** | `training` | Loss at the final epoch of the cycle after replay-buffer gradient updates. |
| **`errorSnapshots`** | `training` | Per-epoch loss trajectory within the cycle. |
| **`evaluation.vsRandom`** | `evaluation` | 1-ply policy win rate (`aiWinRate`, `p1WinRate`, `p2WinRate`) and cluster score stats vs. `RandomPlayer` across 100 random-2-ply openings. |
| **`evaluation.vsHeuristic`** | `evaluation` | Unfiltered (Raw) 1-ply policy win rate (`aiWinRate`, `p1WinRate`, `p2WinRate`) and cluster score stats vs. `HeuristicPlayer`. |
| **`evaluation.vsHeuristicSafe`** | `evaluation` | 1-ply policy + $O(1)$ Tactical Safety Filter (`topK = 12`) win rate and cluster score stats vs. `HeuristicPlayer`. |

---

## Running with Automated Game Auditing (`--audit true`)

```bash
node src/server/train_tfjs.cjs \
  --cycles 10 \
  --games 100 \
  --architecture conv \
  --mcts-sims 50 \
  --quiescence-mode greedy \
  --audit true \
  --audit-rate 0.05 \
  --output dashboard/data/experiment.json
```

The `GameAuditor` (`src/server/GameAuditor.js`) validates that sampled self-play games satisfy strict engine invariants:
- Games play to terminal board completion (`200` total triangles placed or claimed).
- Both players execute legal moves with zero overlapping diagonal slots.
- Final contiguous cluster sizes match `GridManager.getLargestContiguousCluster(player)`.

---

## Interpreting Telemetry Signatures

### 1. Diversity Metrics (`openingDiversity` & `boardDiversity`)
- **Opening Diversity:** `4.0–6.5 bits` indicates healthy Dirichlet root exploration across the $10 \times 10$ torus. Values below `2.5 bits` warn of premature policy collapse onto a single deterministic opening.
- **Board Diversity:** Tracks whether self-play games explore varied territorial partitions (`~1.85–1.98 bits` in healthy MCTS self-play).

### 2. Loss Dynamics (`initialError` $\to$ `finalError`)
- **Sawtooth Pattern Across Cycles:** In AlphaZero MCTS self-play with a sliding-window replay buffer (`45,000` samples), `initialError` naturally steps up at the start of each cycle as new MCTS search distributions arrive, then decays smoothly to `finalError` across the cycle's mini-batch updates (see **[Chapter 11B (`docs/training-book/11b-milestone-runs-tf-b5-to-b13.md`)](./training-book/11b-milestone-runs-tf-b5-to-b13.md)**).
- **Crash-to-Zero Warning (Feedforward / No Replay):** If `finalError` drops to `0.0000`, the network has overfit the current cycle's trajectories and suffered catastrophic forgetting. Enable `--replay-buffer true` and reduce `--iterations`.

### 3. Evaluation Win Rates & Role Balance (`P1` vs. `P2`)
- Every evaluation suite plays `100` games (`50` as Player 1, `50` as Player 2) initialized with 2 random opening plies (`100` distinct starting boards) to prevent deterministic 1-game memorization.
- Tracking `p1WinRate` and `p2WinRate` separately exposes perspective-encoding or value-sign bugs immediately (which historically caused extreme `P1`/`P2` asymmetry before the fixes documented in **[Chapter 7 (`docs/training-book/07-critical-bugs-and-audits.md`)](./training-book/07-critical-bugs-and-audits.md)**).
- For the complete progression from the `0%` Heuristic Wall to the **`TF-B15` Champion (`100.0%` vs. Random, `99.0%` Peak / `95.9%` Avg Raw Policy & `100.0%` +Safety Filter vs. Heuristic)**, see **[`docs/training-book/09-experiment-reference.md`](./training-book/09-experiment-reference.md)**.

---

## Publishing to the Telemetry Dashboard

Training results are visualized at:
**[https://augusto-espinel.github.io/Triantica/dashboard/](https://augusto-espinel.github.io/Triantica/dashboard/)**

To add a new experiment to the dashboard:
1. Save the training output to `dashboard/data/<EXP_ID>.json`.
2. Add the experiment metadata entry to `dashboard/experiments.json`.
3. Run `./scripts/publish-dashboard.sh` to validate that all referenced `dataFile` entries exist.
4. Commit and push to `main`.
