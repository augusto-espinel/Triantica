# Triantica Quick Start

## Prerequisites

- **Node.js v20 LTS** (recommended when building or running `@tensorflow/tfjs-node` native C++ bindings; pure-JS evaluation and the browser game run on any modern Node version `v18+`)
- [fnm](https://github.com/Schniz/fnm) or `nvm` (optional, for switching Node versions)
- `npm`

## Installation

```bash
git clone https://github.com/augusto-espinel/Triantica.git
cd Triantica
fnm use v20.20.2                   # Optional: switch to Node v20 LTS for tfjs-node
npm install
npm rebuild @tensorflow/tfjs-node  # Rebuild native C++ bindings if needed
```

## Running Tests & Playing Locally

```bash
# Run the 20 automated engine & telemetry validation tests
npm test

# Start the local Vite development server with hot reload (http://localhost:5173)
npm run dev
```

Or play the deployed web / PWA version directly:
- **Play Triantica:** [https://augusto-espinel.github.io/Triantica/](https://augusto-espinel.github.io/Triantica/)
- **Telemetry Dashboard:** [https://augusto-espinel.github.io/Triantica/dashboard/](https://augusto-espinel.github.io/Triantica/dashboard/)
- **Interactive RL Training Book:** [https://augusto-espinel.github.io/Triantica/docs/training-book/](https://augusto-espinel.github.io/Triantica/docs/training-book/)

---

## Training the AI (`src/server/train_tfjs.cjs`)

> **Canonical Experiment Results:** To avoid duplicating performance tables across documentation files, all historical and champion experiment benchmarks (`exp1` through `TF-B15`) are maintained in **[`docs/training-book/09-experiment-reference.md`](docs/training-book/09-experiment-reference.md)** and visualized interactively on the **[Telemetry Dashboard](https://augusto-espinel.github.io/Triantica/dashboard/)** (`dashboard/experiments.json`).

### 1. Quick Smoke Test (~2 minutes)

Runs 2 short cycles of the convolutional Actor-Critic network with MCTS to verify your environment:

```bash
node src/server/train_tfjs.cjs \
  --cycles 2 \
  --games 10 \
  --eval-games 20 \
  --architecture conv \
  --mcts-sims 25 \
  --quiescence-mode greedy \
  --output dashboard/data/quick_test.json
```

### 2. Full $T^2$ Toroidal Champion Pipeline (`TF-B15` Configuration)

Trains the `10×10×18` Dual-Head `TFConvNetwork` with circular toroidal padding (`ToroidalPad2D`), Dual-Side `QuiescenceMCTS-50`, a `45,000`-sample sliding-window FIFO replay buffer, cosine learning-rate annealing, and 3-way evaluation (`vsRandom`, `vsHeuristic` Raw Policy, and `vsHeuristic` + Top-12 Tactical Safety Filter):

```bash
node src/server/train_tfjs.cjs \
  --cycles 10 \
  --games 100 \
  --eval-games 100 \
  --iterations 10 \
  --architecture conv \
  --learning-rate 0.0003 \
  --lr-schedule cosine \
  --min-learning-rate 0.00008 \
  --batch-size 256 \
  --replay-buffer-size 45000 \
  --replay-batch-size 256 \
  --replay-ratio 2.0 \
  --self-play-mode network \
  --opponent-mix network \
  --mcts-sims 50 \
  --mcts-batch-size 8 \
  --quiescence-mode greedy \
  --quiescence-depth 5 \
  --risk-penalty 0.25 \
  --safety-filter true \
  --safety-top-k 12 \
  --start-from dashboard/data/TF-B14_best_network.json \
  --output dashboard/data/TF-B15.json
```

### 3. Curriculum / Mixed-Opponent Training (`TF-B12` / `TF-B13` Style)

When bootstrapping a fresh Convolutional network before pure self-play mastery, mix self-play with `HeuristicPlayer` so MCTS observes enclosure cascades directly:

```bash
node src/server/train_tfjs.cjs \
  --cycles 10 \
  --games 100 \
  --eval-games 100 \
  --iterations 10 \
  --architecture conv \
  --learning-rate 0.0005 \
  --opponent-mix mixed \
  --network-ratio 0.75 \
  --heuristic-ratio 0.25 \
  --random-ratio 0.0 \
  --mcts-sims 50 \
  --quiescence-mode greedy \
  --quiescence-depth 5 \
  --risk-penalty 0.25 \
  --output dashboard/data/mixed_conv.json
```

### 4. Legacy Feedforward Baseline (`dense` 401-Input MLP)

```bash
node src/server/train_tfjs.cjs \
  --cycles 20 \
  --games 100 \
  --eval-games 100 \
  --iterations 10 \
  --architecture dense \
  --learning-rate 0.05 \
  --exploration 0.3 \
  --output dashboard/data/dense_baseline.json
```

---

## CLI Parameters Reference (`src/server/train_tfjs.cjs`)

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `--cycles` | `10` | Number of self-play + training + evaluation cycles |
| `--start-cycle` | `1` | Starting cycle index (useful when resuming a multi-part run) |
| `--games` | `100` | Self-play games generated per cycle |
| `--eval-games` | `100` | Evaluation games per opponent per cycle (`50` as P1, `50` as P2, random 2-ply openings) |
| `--architecture` | `dense` | `conv` (`10×10×18` Dual-Head ConvNet + `ToroidalPad2D`) or `dense` (`401 → 200 → 400` MLP) |
| `--iterations` | `10` | Training epochs over the current cycle's data |
| `--learning-rate` | `0.05` | Initial learning rate (use `0.0003–0.001` with Adam for `--architecture conv`) |
| `--lr-schedule` | `cosine` | Learning rate schedule across cycles: `cosine`, `step`, or `constant` |
| `--min-learning-rate` | `0.2 × LR` | Floor learning rate at final cycle when `--lr-schedule cosine` is active |
| `--batch-size` | `256` | Mini-batch size for gradient updates |
| `--replay-buffer` | `true` | Enable circular FIFO experience replay buffer |
| `--replay-buffer-size` | `45000` | Maximum samples retained in the sliding-window replay buffer (`~3.2` cycles of Dual-Side MCTS) |
| `--replay-batch-size` | `256` | Mini-batch size sampled from the replay buffer |
| `--replay-ratio` | `2.0` | Ratio of replay gradient steps to current-cycle gradient steps |
| `--mcts-sims` | `0` | MCTS simulations per move (`0` = 1-ply policy, `50` = standard AlphaZero training) |
| `--mcts-batch-size` | `8` | Virtual-loss leaf batch size for parallel neural network evaluation inside MCTS |
| `--quiescence-mode` | `none` | Leaf cascade extension mode: `none`, `greedy` (recommended), `heuristic`, or `hybrid` |
| `--quiescence-depth` | `5` | Maximum forced enclosure-cascade depth rolled out at non-enclosing MCTS leaves |
| `--risk-penalty` | `0.15` | Penalty weight per triangle left open to opponent enclosure (use `0.20–0.25` for `greedy`) |
| `--safety-filter` | `true` | Evaluate with the $O(1)$ inference-time tactical safety filter (`evaluateOpponentReplyRisk`) |
| `--safety-top-k` | `12` | Number of top policy candidates inspected by the tactical safety filter |
| `--opponent-mix` | `network` | `network` (100% pure self-play), `random`, or `mixed` |
| `--network-ratio` | `1.0` | Fraction of self-play games vs. Network when `--opponent-mix mixed` |
| `--heuristic-ratio` | `0.0` | Fraction of self-play games vs. `HeuristicPlayer` when `--opponent-mix mixed` |
| `--random-ratio` | `0.0` | Fraction of self-play games vs. `RandomPlayer` when `--opponent-mix mixed` |
| `--start-from` | `null` | Path to a saved `*_network.json` checkpoint to warm-start weights |
| `--output` | `dashboard/data/training.json` | Output path for cycle telemetry JSON (also writes `*_network.json` and `*_best_network.json`) |
| `--audit` | `false` | Enable `GameAuditor` invariant verification on a sample of self-play games |

---

## Hardware & Training Framework Context

The training pipeline (`src/server/train_tfjs.cjs`) uses **TensorFlow.js (`@tensorflow/tfjs-node`)** so that the game engine (`src/core/GridManager.js`), MCTS tree search (`src/server/QuiescenceMCTS.cjs`), and neural network training run in a single Node.js process without cross-language IPC overhead.

- **Reference Hardware Profile (Apple Silicon Unified Memory):** The benchmark experiments in this repository were trained on an Apple Mac Studio M2 Ultra (`64GB` unified memory). In AlphaZero-style MCTS, execution alternates thousands of times per game between CPU-bound tree traversal and batched neural network evaluation (`mctsBatchSize = 8`). On unified memory architectures (Apple M-series MacBook Pro / Mac Studio), CPU `Float32Array` state buffers and native C++/Accelerate/Metal tensors share physical memory without PCIe bus copy latency.
- **Alternative Hardware & Frameworks (Linux, Windows, CUDA, PyTorch):**
  - **x86_64 / Linux / Windows:** `@tensorflow/tfjs-node` runs out of the box on standard x86_64 CPUs, and `@tensorflow/tfjs-node-gpu` can be substituted for NVIDIA CUDA acceleration (for discrete PCIe GPUs, consider increasing `--mcts-batch-size` from `8` to `16` or `32` to amortize PCIe transfer latency).
  - **Pure JavaScript Inference (`src/ai/ConvNetwork.cjs`):** For evaluation, testing, or browser deployment, `ConvNetwork.cjs` and `AIPlayer.js` (`BrowserConvNetwork`) run with zero native C++ dependencies on any OS and Node version.
  - **External Python / PyTorch / JAX Pipelines:** Both `train_tfjs.cjs` and the in-browser `HumanGameLogger` export standardized JSON trajectories (`10×10×18` canonical one-hot tensors + `400`-logit policy targets + scalar value targets) that can be ingested directly by PyTorch or JAX training loops.

---

## Viewing & Publishing Results

### Local Inspection with `jq`

```bash
# Inspect final cycle evaluation summary for TF-B15
jq '.cycles[-1].evaluation | {vsRandom: .vsRandom.aiWinRate, vsHeuristicRaw: .vsHeuristic.aiWinRate, vsHeuristicSafe: .vsHeuristicSafe.aiWinRate}' dashboard/data/TF-B15.json
```

### Deploying New Runs to the Dashboard

```bash
# 1. Validate that all dataFiles in dashboard/experiments.json exist and clean stale files
./scripts/publish-dashboard.sh

# 2. Commit and push (GitHub Pages serves directly from main /)
git add dashboard/
git commit -m "docs(dashboard): publish new experiment telemetry"
git push origin main
```

---

## Playing the Game & Exporting Human Telemetry

### Viewport & Game Controls

| Input | Action |
| :--- | :--- |
| **Click / Tap** | Place triangle (or select preview on mobile) |
| **`R` / `Space` / Mouse Wheel** | Rotate triangle preview ($0^\circ, 90^\circ, 180^\circ, 270^\circ$) |
| **Drag Board (`> 8px`)** | Smoothly pan across the periodic $10 \times 10$ toroidal surface ($T^2$) |
| **Pinch / Scroll (`Ctrl`)** | Zoom between `1.0×` ($10\times 10$ full torus) and `2.5×` ($4\times 4$ tactical view) |
| **`◈ TILT` Pill** | Toggle between **2.5D Tilted Tabletop Slab** and **2D Flat Projection** |
| **`⟳ WRAP` Pill** | Toggle between **Mode A (Strict $10\times 10$ Zero-Duplication Stencil)** and **Mode B ($12\times 12$ Ghost Ring)** |
| **`⌖ CENTER` Pill** | Smoothly tween pan offset $(\Delta u, \Delta v) \to (0, 0)$ and reset zoom |

### AI Difficulty Tiers (`Human vs. AI`)

All three browser difficulty tiers use the production `TF-B15` `ConvNetwork` (`trainedAI_network.json`):

| Tier | Policy Selection | Tactical Safety Filter | Strength vs. `HeuristicPlayer` |
| :--- | :--- | :--- | :--- |
| **Easy** | `35%` random exploration + `65%` ConvNet policy | Disabled (`false`) | Casual / introductory play |
| **Medium** | `100%` raw 1-ply ConvNet policy (`exploration = 0`) | Disabled (`false`) | **`99.0%` Peak (`95.9%` Avg)** |
| **Hard** | `100%` ConvNet policy (`exploration = 0`) | **Enabled (`topK = 12` $O(1)$ filter)** | **`100.0%` (`1,000W / 0L / 0D`)** |

### Exporting Human vs. AI Games (`HumanGameLogger`)

During **Human vs. AI (`HvAI`)** matches, every human and AI ply is automatically logged to `localStorage` (`triantica_human_games`) in a rotating 100-game FIFO ring buffer:

1. **In-Game Indicator:** The **📤** button next to the scoreboard displays the number of completed games currently stored in the buffer.
2. **Download & Flush:** Click **📤** to download `triantica_human_games_YYYY-MM-DD.json` and automatically clear the local buffer.
3. **Training-Ready Schema (`schemaVersion: "2.0-canonical"`):**
   - `move.state`: Pre-move **10×10×18 canonical one-hot state** (`1,800` floats, player-relative) directly compatible with `TFConvNetwork` in `src/server/train_tfjs.cjs`.
   - `move.legacyState`: Pre-move **401-float vector** (`r / 4.0` rotation normalization + player flag) for legacy feedforward networks.
   - `move.actionIndex`: Flat policy index `(y * 10 + x) * 4 + rotation` (`0..399`).
   - `move.valueTarget`: Terminal outcome $+1$ (win), $0$ (draw), or $-1$ (loss) from the moving player's perspective (respecting forfeits).

---

## Troubleshooting

**`@tensorflow/tfjs-node` native binding errors:**
```bash
fnm use v20.20.2
npm rebuild @tensorflow/tfjs-node
```

**Verify active TensorFlow.js backend:**
```bash
node -e "const tf = require('@tensorflow/tfjs-node'); console.log(tf.getBackend())"
# Prints: "tensorflow" (native C++ backend)
```
