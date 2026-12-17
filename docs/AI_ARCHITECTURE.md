# AI Architecture Technical Reference

**Version:** 4.0 (Phase 3 Full $T^2$ Toroidal ConvNet + Quiescence MCTS + Tactical Safety Filter)  
**Last Updated:** 2026-12-17  
**Production Status:** ✅ `TF-B15` Champion Deployed (`trainedAI_network.json`) — `99.0%` Peak (`95.9%` 10-Cycle Avg) Raw 1-Ply Policy vs. `HeuristicPlayer`, **`100.0%` (`1,000W / 0L / 0D` across all 10 cycles) with Tactical Safety Filter**, and `100.0%` vs. `RandomPlayer`.  
**Canonical Experiment Reference:** For complete benchmark tables across all architectural stages (`exp1` through `TF-B15`), see **[`docs/training-book/09-experiment-reference.md`](./training-book/09-experiment-reference.md)** and the **[Live Telemetry Dashboard](https://augusto-espinel.github.io/Triantica/dashboard/)** (`dashboard/experiments.json`).

---

## 1. Production Architecture: Dual-Head Toroidal Convolutional Actor-Critic (`TFConvNetwork` / `ConvNetwork`)

To capture spatial adjacency, multi-cell enclosure cavities, and exact translation equivariance across the periodic $10 \times 10$ flat torus ($T^2$), Triantica's production AI (`src/server/train_tfjs.cjs`, `src/ai/ConvNetwork.cjs`, and `BrowserConvNetwork` in `AIPlayer.js`) uses an AlphaZero-style **Dual-Head Convolutional Actor-Critic** architecture (`148,404` `float32` parameters, `~594 KB`).

### 1.1 Network Topology & Tensor Pipeline

```
┌──────────────────────────────────────────────────────────────────────────────┐
│           DUAL-HEAD TOROIDAL CONVNET PIPELINE (Batch Size B)                 │
├──────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  [Input: Canonical 10×10×18 One-Hot Slot Tensor]                             │
│   Shape: [B, 10, 10, 18]  (10×10 cells × 2 slots/cell × 9 states/slot)       │
│         │                                                                    │
│         ▼  ToroidalPad2D(1) [B,12,12,18] → 3×3 Conv2D(32, valid) + BN + ReLU │
│  [Conv Block 1 — Local Edge & Diagonal Detector]                             │
│   Output Shape: [B, 10, 10, 32]  (5,344 params)                              │
│         │                                                                    │
│         ▼  ToroidalPad2D(1) [B,12,12,32] → 3×3 Conv2D(64, valid) + BN + ReLU │
│  [Conv Block 2 — Multi-Cell Corner & Wedge Detector]                         │
│   Output Shape: [B, 10, 10, 64]  (18,752 params)                             │
│         │                                                                    │
│         ▼  ToroidalPad2D(1) [B,12,12,64] → 3×3 Conv2D(64, valid) + BN + ReLU │
│  [Conv Block 3 — 7×7 Receptive Field Enclosure Detector]                     │
│   Output Shape: [B, 10, 10, 64]  (37,184 params)                             │
│         │                                                                    │
│         ├───────────────────────────────────────┐                            │
│         ▼                                       ▼                            │
│  [POLICY HEAD ("Where to Play")]         [VALUE HEAD ("Who Is Winning")]     │
│   1×1 Conv2D (2 filters): [B, 10, 10, 2]  1×1 Conv2D (1 filter): [B,10,10,1] │
│   Flatten:                [B, 200]        Flatten:               [B, 100]    │
│   Dense (200 → 400):      [B, 400]        Dense 1 (100 → 64):    [B, 64] ReLU│
│   Activation:             Sigmoid ∈ (0,1) Dense 2 (64 → 1):      [B, 1]      │
│   (400 actions = 10×10 × 4 rotations)     Activation:            tanh ∈ [-1,1]│
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────┘
```

For the complete `im2col` General Matrix Multiplication (`GEMM`) derivation and per-layer FLOP breakdown, see **[Chapter 4 of the Training Book (`docs/training-book/04-hardware-m2-ultra.md`)](./training-book/04-hardware-m2-ultra.md)**.

### 1.2 Canonical `10×10×18` Player-Relative Slot Encoding (`GridManager.getCanonicalState`)

Every cell $(x, y) \in \{0\dots 9\}^2$ on the Triantica board can hold up to **2 non-overlapping triangles** that share the same diagonal (`Group 0` `╱`: rotations `0` and `2`; `Group 1` `╲`: rotations `1` and `3`).

To ensure the encoding is **100% order-independent** (canonical regardless of which triangle in a cell was placed first) and **collision-free** when a cell contains two triangles along the same diagonal, `grid.getCanonicalState(forPlayer)` (`src/core/GridManager.js`) partitions each cell into two 9-channel one-hot slots based on rotation index:
- **Slot 0 (Channels `0–8`):** Holds the triangle with `rotation < 2` (`rot ∈ {0, 1}`), or marks `Channel 0 = 1` if empty.
  - `Ch 0`: Slot 0 is empty
  - `Ch 1–4`: Active player (`forPlayer`) owns a triangle at rotation `0, 1, 2, 3`
  - `Ch 5–8`: Opponent owns a triangle at rotation `0, 1, 2, 3`
- **Slot 1 (Channels `9–17`):** Holds the complementary triangle with `rotation >= 2` (`rot ∈ {2, 3}`), or marks `Channel 9 = 1` if empty.
  - `Ch 9`: Slot 1 is empty
  - `Ch 10–13`: Active player (`forPlayer`) owns a triangle at rotation `0, 1, 2, 3`
  - `Ch 14–17`: Opponent owns a triangle at rotation `0, 1, 2, 3`

Because a valid cell can contain at most one triangle from `{0, 1}` and at most one complementary triangle from `{2, 3}`, both triangles in a full cell are always visible to the ConvNet without collision.

### 1.3 Differentiable Toroidal Circular Padding (`ToroidalPad2D`)

On a periodic $10 \times 10$ torus ($T^2$), Row `0` is adjacent to Row `9` and Column `0` is adjacent to Column `9`. Standard zero-padding (`padding: 'same'`) surrounds the grid with zeros, blinding $3 \times 3$ filters to enclosures that straddle the border seam.

Both the training pipeline (`ToroidalPad2D` in `src/server/train_tfjs.cjs` and `BrowserConvNetwork` in `AIPlayer.js`) and the pure-JS inference engine (`src/ai/ConvNetwork.cjs`) wrap the last $p=1$ row/column to the top/left and the first $p=1$ row/column to the bottom/right (`[B, 10, 10, C] → [B, 12, 12, C]`) prior to each `3×3` `valid` convolution, achieving exact 2D periodic translation equivariance (`max abs diff < 6e-8` across shifted board states).

### 1.4 Loss Function: Masked Action Cross-Entropy Sum + Value MSE

During backpropagation (`TFConvNetwork.trainBatchWithIsolation` in `src/server/train_tfjs.cjs`), the network minimizes a combined Policy + Value objective:

$$\mathcal{L}(\theta) = \mathcal{L}_{\text{policy}}(\theta) + c_v \mathcal{L}_{\text{value}}(\theta)$$

1. **Action-Summed Policy Cross-Entropy ($\mathcal{L}_{\text{policy}}$):**
   - When trained with MCTS (`mctsSims > 0`), the policy target $\pi(a)$ is the normalized root visit-count distribution across all 400 actions ($\sum_{a=0}^{399} \pi(a) = 1$).
   - Crucially, binary cross-entropy is **summed across the 400 action dimensions and averaged across the mini-batch $B$** (`.neg().sum(-1).mean()`), rather than averaged across `B × 400`. Averaging across `B × 400` dilutes policy gradients by a factor of $400\times$ relative to the scalar Value Head (see Bug #11 in [`docs/training-book/07-critical-bugs-and-audits.md`](./training-book/07-critical-bugs-and-audits.md)).
2. **Value Mean-Squared Error ($\mathcal{L}_{\text{value}}$):**
   - Trains the `tanh` Value Head $V_\theta(s) \in [-1, +1]$ against the true game outcome $z \in \{-1, 0, +1\}$ from the active player's perspective at state $s$.

---

## 2. Search & Tactical Inference: Quiescence MCTS + Inference-Time Safety Filter

### 2.1 Batched PUCT Monte Carlo Tree Search (`src/server/MCTS.cjs`)

During self-play training, `MCTS.cjs` builds a lookahead search tree of `50` simulations per move using the AlphaZero PUCT selection formula:

$$\text{PUCT}(s, a) = Q(s, a) + c_{\text{puct}} \cdot P(s, a) \frac{\sqrt{N(s)}}{1 + N(s, a)}$$

- **Exact Rules Execution (`grid.executeMove`):** Every node expansion (`MCTSNode.expand`) executes `grid.executeMove(x, y, rotation, player)`, which places the triangle, claims any enclosed slots (`claimEnclosedTriangles`), awards extra turns (`claimed > 0`), and determines `nextPlayer`.
- **Root-Perspective Value Backpropagation:** Because `TFConvNetwork` evaluates leaf states from `leaf.player`'s perspective, backpropagation negates the value (`leaf.player === rootPlayer ? v : -v`) whenever the leaf turn belongs to the opponent.
- **Virtual-Loss Batched Evaluation (`mctsBatchSize = 8`):** Collects 8 distinct leaf nodes per forward pass using virtual loss so the ConvNet evaluates `[8, 10, 10, 18]` batches in parallel.

### 2.2 Quiescence MCTS for Enclosure-Aware Search (`src/server/QuiescenceMCTS.cjs`)

Standard 50-simulation MCTS suffers from **Horizon Blindness** at non-quiet leaf states: if a leaf move (`claimed === 0`) passes the turn while leaving a 3-sided cavity on the board, the raw neural Value Head evaluates the static pre-cascade board before the opponent can trigger a multi-turn enclosure cascade.

`QuiescenceMCTS.cjs` resolves this without altering the 2-head network architecture:
1. **True-State Leaf Expansion + Post-Cascade Quiescence Evaluation:** Leaves are expanded using priors from `leaf.grid`, while a deterministic greedy rollout (`_runQuiescenceRollout`, depth $\le 5$) plays out any immediate forced enclosure cascades using an $O(1)$ local 5-cell neighborhood detector (`countWouldBeEnclosed`). The Value Head evaluates the resulting **quiescent** board state, adjusted by `+claimed × enclosureBonusWeight` (`0.15`) and `-opponentClaimed × riskPenaltyWeight` (`0.25`).
2. **Root Prior & Target Risk Shaping:** At the root node, enclosing moves (`claimed > 0`, which retain the turn and therefore carry zero opponent risk) receive an explicit bonus, while non-enclosing moves (`claimed === 0`) that leave opponent enclosure cavities are penalized in both UCT priors and stored replay policy targets.

See **[`docs/QUIESCENCE_MCTS.md`](./QUIESCENCE_MCTS.md)** and **[Chapter 11E (`docs/training-book/11e-quiescence-mcts-and-torus-mastery.md`)](./training-book/11e-quiescence-mcts-and-torus-mastery.md)** for full mathematical details.

### 2.3 Inference-Time Tactical Safety Filter (`ConvNetwork.predictMove`)

During fast 1-ply browser play and headless evaluation (`0` MCTS simulations), `ConvNetwork.predictMove` (`src/ai/ConvNetwork.cjs` and `AIPlayer.js`) optionally applies an $O(1)$ **Tactical Safety Filter** across the top $K = 12$ policy candidates (`< 0.4 ms` total per move):
- Checks whether candidate move $a_i$ immediately claims enclosed triangles (`countWouldBeEnclosed > 0`, granting an extra turn and `+0.25` score bonus per claim).
- If `claimed === 0` (turn passes to opponent), scans the local $5 \times 5$ toroidal neighborhood (`evaluateOpponentReplyRisk`) to count how many triangles the opponent could immediately enclose on their next ply, penalizing blunder moves by `-0.35` per exposed enclosure.

### 2.4 Browser AI Difficulty Tiers (`AIPlayer.js` & `game.js`)

In the playable web/PWA game, all three difficulty levels run the champion `TF-B15` `ConvNetwork` (`trainedAI_network.json`) with distinct inference configurations:

| Difficulty Tier | Exploration Rate | Inference Policy | Tactical Safety Filter (`topK=12`) | Benchmark vs. `HeuristicPlayer` |
| :--- | :---: | :--- | :---: | :---: |
| **Easy** | `35%` random | `65%` 1-ply ConvNet policy | Disabled (`false`) | Casual / introductory play |
| **Medium** | `0%` (greedy) | `100%` raw 1-ply ConvNet policy | Disabled (`false`) | **`99.0%` Peak (`95.9%` Avg)** |
| **Hard** | `0%` (greedy) | `100%` 1-ply ConvNet policy | **Enabled (`true`)** | **`100.0%` (`1,000W / 0L / 0D`)** |

---

## 3. Legacy Architecture (`--architecture dense` / `brain.js` Compatibility)

For historical reproducibility (`exp1–exp22`, `TF-B1–TF-B4`) and lightweight fallback, the codebase retains support for the original 1-ply feedforward MLP (`TFNeuralNetwork` in `src/server/train_tfjs.cjs` and `brain.NeuralNetwork` in `AIPlayer.js`):

- **Input (`401` floats):** Flattened $10 \times 10 \times 4$ grid representation (`[P1, R1, P2, R2]` per cell, with rotation normalized as `r / 4.0`) + `1` active-player flag.
- **Hidden Layers:** `[200]` (`Medium` default; `[100]` Easy, `[267, 160]` Hard in legacy `brain.js` mode).
- **Output (`400` floats):** Sigmoid score in `(0, 1)` for each `(y * 10 + x) * 4 + rotation` action index, trained via isolated-action MSE against immediate cluster/enclosure rewards plus terminal win/loss outcome (`±1.0`).

---

## 4. Hardware & Framework Portability

### Why `@tensorflow/tfjs-node` Was Selected for Reference Training
Because MCTS self-play executes `~650,000` tree simulations and `~81,250` batched neural network forward calls (`mctsBatchSize = 8`) per 100-game cycle, running both `GridManager` and TensorFlow inside a single Node.js process eliminates cross-language IPC serialization. On the reference Apple Mac Studio M2 Ultra (`64GB` unified memory), CPU `Float32Array` state buffers and native C++/Accelerate/Metal tensors share physical memory pages with zero PCIe copy latency.

### Running or Extending on Other Platforms
- **Linux / Windows (CPU or NVIDIA CUDA):** `src/server/train_tfjs.cjs` runs on any x86_64/ARM64 machine via `@tensorflow/tfjs-node` (CPU) or `@tensorflow/tfjs-node-gpu` (CUDA). Use Node.js v20 LTS (`fnm use v20.20.2`) so native `tfjs-node` C++ bindings match the V8 ABI.
- **Zero-Dependency Pure JavaScript (`src/ai/ConvNetwork.cjs`):** Requires no native compilation and runs on any Node.js version (`v18–v25+`) or browser.
- **External Python / PyTorch / JAX Training:** Both `train_tfjs.cjs` and the browser `HumanGameLogger` (`src/data/GameLogger.js`, `schemaVersion: "2.0-canonical"`) export standard JSON tensors (`10×10×18` canonical one-hot state + `400`-dim action target + scalar value target $z \in \{-1, 0, +1\}$) that can be loaded directly into PyTorch or JAX.
