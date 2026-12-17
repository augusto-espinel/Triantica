> **[📚 Training Book Index](./README.md)** | [← Chapter 12: Toroidal 3D Visualization & Human Telemetry](./12-toroidal-3d-and-telemetry.md) | [Book Index →](./README.md)

---

## Appendix A: Command Reference

```bash
# Phase 1: Basic Feedforward Training (pure self-play)
node src/server/train_tfjs.cjs --cycles 20 --games 100 --architecture dense

# Phase 2–3: 2-Head Canonical ConvNet Actor-Critic (TF-B5 / TF-B6)
node src/server/train_tfjs.cjs --cycles 20 --games 100 \
  --architecture conv --learning-rate 0.001 --batch-size 256

# Phase 4: Consolidated AlphaZero MCTS-50 (TF-B9 / TF-B10)
node src/server/train_tfjs.cjs --cycles 10 --games 100 --eval-games 100 \
  --mcts-sims 50 --architecture conv --learning-rate 0.001

# Phase 5: Quiescence MCTS + Sliding-Window Pure Self-Play (TF-B14 — 2D Champion)
node src/server/train_tfjs.cjs --cycles 10 --games 100 --eval-games 100 --iterations 10 \
  --mcts-sims 50 --mcts-batch-size 8 --architecture conv \
  --learning-rate 0.0004 --lr-schedule cosine --min-learning-rate 0.0001 \
  --quiescence-mode greedy --quiescence-depth 5 --risk-penalty 0.25 \
  --replay-buffer-size 45000 --start-from dashboard/data/TF-B13_network.json \
  --output dashboard/data/TF-B14.json

# Phase 6: Full T² Toroidal Manifold + Circular Conv + Safety Filter (TF-B15 — 100% Champion)
node src/server/train_tfjs.cjs --cycles 10 --games 100 --eval-games 100 --iterations 10 \
  --mcts-sims 50 --mcts-batch-size 8 --architecture conv \
  --learning-rate 0.0003 --lr-schedule cosine --min-learning-rate 0.00008 \
  --quiescence-mode greedy --quiescence-depth 5 --risk-penalty 0.25 \
  --safety-filter true --safety-top-k 12 --replay-buffer-size 45000 \
  --start-from dashboard/data/TF-B14_best_network.json \
  --output dashboard/data/TF-B15.json
```

### Evaluation Commands

```bash
# Run automated validation and AI integration tests
npm test
npm run test:ai

# Evaluate a ConvNet checkpoint against HeuristicPlayer & RandomPlayer (100 random-2-ply openings, P1/P2 split)
node scripts/eval_random_2ply.cjs trainedAI_network.json 100

# Run CLI experiment session (vs-random or self-play)
npm run experiment -- --type vs-random --count 100
```

---

## Appendix B: Project Structure

<details>
<summary>📐 Diagram: triantica/ (click to expand ASCII)</summary>

```
triantica/
├── src/
│   ├── core/
│   │   ├── GridManager.js         # T² toroidal game engine, enclosures & cluster BFS
│   │   └── GameSession.js         # Headless match orchestrator between any 2 players
│   ├── ai/
│   │   └── ConvNetwork.cjs        # Pure-JS 10×10×18 2-Head ConvNet + ToroidalPad2D + Safety Filter
│   ├── players/
│   │   ├── PlayerInterface.js     # Standardized player contract
│   │   ├── AIPlayer.js            # Node.js AI player (ConvNetwork + brain.js fallback)
│   │   ├── HeuristicPlayer.js     # Deterministic 1-ply tactical baseline opponent
│   │   └── RandomPlayer.js        # Uniform random baseline opponent
│   ├── data/
│   │   ├── GameLogger.js          # Unified experiment & HumanGameLogger telemetry (schema 2.0-canonical)
│   │   └── ReplayBuffer.js        # ES module replay helper
│   └── server/
│       ├── MCTS.cjs               # Batched PUCT Monte Carlo Tree Search
│       ├── QuiescenceMCTS.cjs     # Quiescence cascade rollouts + root prior risk shaping
│       ├── ReplayBuffer.cjs       # Sliding-window FIFO experience replay buffer
│       ├── GameAuditor.js         # Automated game invariant auditor
│       ├── train_tfjs.cjs         # Unified TF.js self-play training & 3-way evaluation pipeline
│       ├── runExperiment.js       # CLI experiment runner
│       └── server.js              # Local Express API server
├── dashboard/
│   ├── index.html                 # Interactive training telemetry dashboard UI
│   ├── experiments.json           # Experiment catalog & milestone summaries
│   └── data/                      # Published training JSON logs & model checkpoints
├── docs/
│   ├── TRAINING_BOOK.md           # Training Book entry-point index
│   ├── training-book/             # Modular Training Book chapters (01..12 + Appendices)
│   ├── AI_ARCHITECTURE.md         # Deep-dive tensor & network reference
│   ├── EXECUTION_ROADMAP.md       # 2D release & 3D manifold generalization roadmap
│   ├── QUIESCENCE_MCTS.md         # Quiescence MCTS mathematical specification
│   ├── TOROIDAL_3D_VISUALIZATION_CONCEPT.md # 2.5D/3D viewport projection spec
│   └── UI_VISUAL_IDENTITY_SPEC.md # "Neon Manifold" design system
├── game.js                        # Phaser 3 client (MenuScene, GameScene, 2.5D toroidal viewport, HumanGameLogger)
├── AIPlayer.js                    # Browser AI wrapper (BrowserConvNetwork + Easy/Med/Hard tiers)
└── trainedAI_network.json         # Production champion weights (TF-B15 Cycle 7: 99% Raw / 100% +Safety)
```

</details>

---

## Appendix C: CLI & Dashboard Telemetry Parameters

### 1. Self-Play Training Pipeline CLI Flags (`src/server/train_tfjs.cjs`)

| CLI Flag | Default | Description |
|----------|---------|-------------|
| `--cycles` | `10` | Number of self-play + gradient descent cycles |
| `--games` | `100` | Self-play games generated per cycle |
| `--eval-games` | `100` | Evaluation games per opponent (`RandomPlayer` & `HeuristicPlayer`, 50 P1 / 50 P2) |
| `--architecture` | `dense` | Network architecture (`conv` 18-channel Actor-Critic + `ToroidalPad2D` or `dense` 401-input MLP) |
| `--mcts-sims` | `0` | MCTS simulations per move during self-play training (`50` for AlphaZero runs) |
| `--mcts-batch-size` | `8` | Virtual-loss leaf batch size for parallel neural network evaluation inside MCTS |
| `--quiescence-mode` | `none` | Quiescence rollout mode at MCTS leaves (`none`, `greedy`, `heuristic`, `hybrid`) |
| `--quiescence-depth` | `5` | Maximum forced enclosure-cascade depth simulated at MCTS leaves |
| `--risk-penalty` | `0.15` | Leaf value & root prior penalty weight for moves leaving opponent enclosures (`0.20–0.25` for `greedy`) |
| `--safety-filter` | `true` | Enable inference-time top-$K$ tactical safety filter during 3-way evaluation |
| `--safety-top-k` | `12` | Number of top policy candidates inspected by the tactical safety filter |
| `--replay-buffer-size` | `45000` | Sliding-window FIFO experience replay capacity (`~3.2` cycles of dual-side MCTS) |
| `--learning-rate` | `0.05` | Initial learning rate (`0.0003–0.001` with Adam for `--architecture conv`) |
| `--lr-schedule` | `cosine` | Learning rate schedule across cycles (`cosine`, `step`, or `constant`) |
| `--min-learning-rate` | `0.2 × LR` | Floor learning rate at final cycle when `--lr-schedule cosine` is active |

### 2. Dashboard Telemetry Schema (`dashboard/data/TF-*.json`)

The training dashboard (`dashboard/index.html`, hosted at `/dashboard/`) visualizes these experiment parameters and per-cycle telemetry fields:

| Dashboard Field | Description |
|-----------------|-------------|
| `cycles` / `games` / `evalGames` | Total training cycles, self-play games/cycle, and evaluation games/opponent |
| `learningRate` / `lrSchedule` | Initial learning rate ($\alpha$) and schedule (`constant` vs `cosine` decay) |
| `mctsSims` / `quiescenceMode` | MCTS simulations per move (`50`) and leaf cascade mode (`greedy`, depth `5`) |
| `toroidalPad` / `toroidalPlacement` | Whether `ToroidalPad2D` circular convs and full $T^2$ corner symmetry are active |
| `eval.vsRandom` / `eval.vsHeuristic` | Win rates (`0–100%`) across 100 random-2-ply openings (`P1` and `P2` role splits) |
| `eval.vsHeuristicRaw` | Unfiltered 1-ply Policy Head win rate vs `HeuristicPlayer` (`99.0%` peak in `TF-B15`) |
| `eval.vsHeuristicSafe` | 1-ply Policy Head + Top-12 Tactical Safety Filter win rate (`100.0%` across all 10 cycles) |
| `scoreStats` (`mean`, `median`, `max`) | Contiguous triangle cluster sizes for AI vs Opponent (`174.2 vs 14.7` in `TF-B15`) |
| `initialError` / `finalError` | Combined Policy CE + Value MSE loss at Epoch 1 vs Epoch 10 of each cycle |
| `openingDiversity` / `boardDiversity` | Shannon entropy (in bits) of opening moves (`~4.4b`) and final board states (`~1.90b`) |

---

## Appendix D: AI-Assisted Engineering Telemetry — Token Economics, Model Selection (`GLM-5` vs. `Argon`) & Context Architecture {#appendix-d-token-economics}

➜ **[Read Appendix D as a standalone chapter →](./appendix_d.md)**

*This appendix covers OpenRouter server-side billing reconciliation, GLM-5 vs Argon cost efficiency analysis, daily spend vs. Git milestone correlation, compaction thrashing diagnosis, and the architectural playbook for 65–75% token reduction. Due to its length, it is maintained as a separate file.*

### 1. Model Efficiency Comparison: `z-ai/glm-5` vs. `google/gemini-4-argon`

| Metric | `z-ai/glm-5` (Oct 18–25 + Sub-Agent Runs) | `google/gemini-4-argon` (Oct 26 – Nov 1) | `ollama/gemma4:e4b` (Local M2 Ultra) |
| :--- | :--- | :--- | :--- |
| **Total API Calls** | **13,312 calls** (`11,879` tool calls / `1,417` stops) | **4,540 calls** (`3,973` tool calls / `567` stops) | **79 calls** (local compaction/utility) |
| **Total Prompt Volume (In + Cache)** | **859.33M tokens** | **315.79M tokens** | **5.10M tokens** |
| **Uncached Input Tokens** | **44.62M tokens** (`5.2%` of prompt) | **73.68M tokens** (`23.3%` of prompt) | **5.10M tokens** |
| **Cached Input Tokens (`cacheRead`)** | **805.48M tokens** (**`94.8%` cache hit rate**) | **241.51M tokens** (**`76.7%` cache hit rate**) | `0` (local unified memory) |
| **Output Tokens** | **3.12M tokens** | **1.79M tokens** | **0.08M tokens** |
| **Total Logged Cost** | **$129.65** | **$189.50** | **$0.00** (On-device Metal GPU) |
| **Average Cost per Turn / Tool Call** | **$0.0097 / call** (`< 1¢`) | **$0.0417 / call** (`~4.3×` higher per call) | **$0.0000 / call** |
| **Effective Blended Rate** | **$0.150 / 1M tokens** | **$0.597 / 1M tokens** (`~4.0×` higher per token) | **$0.000 / 1M tokens** |

> [← Chapter 12: Toroidal 3D Visualization & Human Telemetry](./12-toroidal-3d-and-telemetry.md) | **[📚 Training Book Index](./README.md)** | [Book Index →](./README.md)
