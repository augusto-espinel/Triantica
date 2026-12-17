# Triantica

**Triantica** is a zero-sum topological territory-control strategy game played on a $10 \times 10$ flat torus ($T^2$), paired with an AlphaZero-style **Dual-Head Convolutional Actor-Critic (`ConvNetwork`) + Quiescence MCTS (`QuiescenceMCTS`)** reinforcement learning engine, an interactive **2.5D/3D Toroidal Viewport (`game.js`)**, a live **Telemetry Dashboard (`dashboard/`)**, and a comprehensive **Zero-Build SPA Training Book (`docs/training-book/`)**.

---

## 🌐 Live Links & Companion Essay

| Resource | Link | Description |
| :--- | :--- | :--- |
| **🎮 Play Triantica (Web / PWA)** | **[https://augusto-espinel.github.io/Triantica/](https://augusto-espinel.github.io/Triantica/)** | Playable browser & mobile PWA featuring the *Neon Manifold* 2.5D/3D toroidal viewport and 3 AI difficulty tiers (`Easy`, `Medium`, `Hard`). |
| **📊 Training Telemetry Dashboard** | **[https://augusto-espinel.github.io/Triantica/dashboard/](https://augusto-espinel.github.io/Triantica/dashboard/)** | Interactive per-cycle charts for win rates (`P1`/`P2` splits), cluster score distributions, loss curves, and Shannon entropy across all experiments. |
| **📚 Interactive RL Training Book** | **[https://augusto-espinel.github.io/Triantica/docs/training-book/](https://augusto-espinel.github.io/Triantica/docs/training-book/)** | 18-chapter technical guide covering the 5-stage architectural climb from a `0%` feedforward baseline to `100%` toroidal mastery. |
| **📰 Substack Companion Essay** | **[How I Overspent on Tokens to Build a Game Nobody Might Ever Play and Trained It to Beat Me](https://epsilen.substack.com/p/how-i-overspent-on-tokens-to-build)** | Narrative engineering post-mortem on the 15-day AlphaZero sprint, debugging horizon blindness, and agentic LLM token economics ([Substack Home link](https://substack.com/home/post/p-223955141)). |

---

## 🧠 Executive Summary (For ML Practitioners & Researchers)

Triantica poses a deceptive reinforcement learning challenge: each cell of the $10 \times 10$ periodic grid holds up to two triangles along shared diagonals (`400` total action slots), and enclosing an empty slot claims it **and** grants an immediate extra turn. A single non-enclosing blunder that leaves a 3-sided cavity allows a deterministic greedy opponent (`HeuristicPlayer`) to chain a multi-turn **enclosure cascade** across the board.

Rather than duplicating per-cycle tables across multiple files, all experiment metrics are maintained in a single canonical location:
- **Canonical Experiment Reference:** [`docs/training-book/09-experiment-reference.md`](docs/training-book/09-experiment-reference.md) and [`docs/training-book/11e-quiescence-mcts-and-torus-mastery.md`](docs/training-book/11e-quiescence-mcts-and-torus-mastery.md)
- **Live Machine-Readable Catalog:** [`dashboard/experiments.json`](dashboard/experiments.json) and `dashboard/data/*.json`

### Key Architectural Milestones (Breaking the Heuristic Wall)

1. **Stage 1 — Feedforward Policy Gradient (`brain.js` `exp1–exp22`, `TF-B1–TF-B4`):**
   - A 1-layer MLP (`401 → 200 → 400`) reached `91%` vs. `RandomPlayer` (`exp20` with heuristic curriculum), but scored **`0%` vs. `HeuristicPlayer`** across 3,000+ games due to lack of spatial invariance and tactical lookahead.
2. **Stage 2 — Ego-Centric `10×10×18` Dual-Head ConvNet (`TF-B5–TF-B7`):**
   - Replaced the flat state vector with a player-relative, order-independent `10×10×18` one-hot slot encoding (`2` diagonal slots $\times$ `9` states) feeding a 3-layer `Conv2D` + `BatchNorm` trunk (`32 → 64 → 64` filters, $1\times 1$ bottleneck heads, `148,404` parameters). Still **`0%` vs. `HeuristicPlayer`** at 1-ply without search.
3. **Stage 3 — Batched PUCT MCTS-50 & Forensic Bug Audit (`TF-B8–TF-B10`):**
   - Resolving 6 coupled bugs (diagonal overlap geometry, missing enclosure claims inside `MCTSNode.expand()`, canonical slot collisions, value backup sign inversion, and `1/400` policy cross-entropy dilution) lifted MCTS-50 to `87%` vs. `RandomPlayer`, yet it remained at **`0%` vs. `HeuristicPlayer`** due to **Horizon Blindness** at non-quiet leaf states.
4. **Stage 4 — Quiescence MCTS + Sliding-Window Replay (`TF-B12–TF-B14`, Tag `v1.0.0-2d`):**
   - Extended MCTS with **forced greedy enclosure-cascade rollouts** (`src/server/QuiescenceMCTS.cjs`, depth $\le 5$) at non-enclosing leaf nodes using an $O(1)$ local neighborhood check (`countWouldBeEnclosed`), combined with root prior risk penalties and a `45,000`-sample FIFO sliding-window replay buffer with cosine LR annealing.
   - **Broke the Heuristic Wall:** Climbed from `63.0%` (`TF-B12`) $\to$ `89.0%` peak (`TF-B13`) $\to$ **`90.0%` peak / `80.1%` 10-cycle average** in pure self-play (`TF-B14`, frozen on the `2d-variant` branch).
5. **Stage 5 — Full $T^2$ Toroidal Topology, Circular Convolutions & Tactical Safety Filter (`TF-B15`, Production Champion):**
   - Unified corner-placement legality and flood-fill enclosure across the periodic $T^2$ manifold (`100` unique vertices, each shared by `12` triangles), replaced zero-padding with differentiable **Toroidal Circular Padding (`ToroidalPad2D`)**, and added an $O(1)$ **Inference-Time Tactical Safety Filter (`topK = 12`)**.
   - **Result:** **`99.0%` peak (`95.9%` 10-cycle average) raw 1-ply policy** vs. `HeuristicPlayer`, and **`100.0%` (`1,000W / 0L / 0D` across all 10 cycles)** with the Tactical Safety Filter enabled (`trainedAI_network.json`).

---

## 🛠️ Hardware & Framework Context (For Contributors & Forks)

To keep the entire stack—Phaser 3 browser UI, core rules engine (`src/core/GridManager.js`), MCTS search, and neural network training—inside a **single unified JavaScript/Node.js repository** with zero cross-language IPC serialization during tree search, training was implemented using **`@tensorflow/tfjs-node`**.

- **Why the docs mention Apple Silicon (`M2 Ultra`) & Node v20 LTS:** The reference training runs (`TF-B1` through `TF-B15`) were executed on an Apple Mac Studio M2 Ultra (`64GB` unified memory), where CPU-bound JavaScript MCTS tree traversal and native C++/Accelerate/Metal tensor operations share memory pages without PCIe copy overhead. Because `@tensorflow/tfjs-node` native C++ bindings depend on the Node v20 LTS V8 ABI, Node v20 is recommended when running `train_tfjs.cjs` locally.
- **Bringing Your Own Hardware or Framework:** Nothing in the game engine or RL formulation is locked to macOS or Apple Silicon:
  - **Linux / Windows (CUDA or CPU):** `@tensorflow/tfjs-node` (CPU) or `@tensorflow/tfjs-node-gpu` (NVIDIA CUDA) runs `src/server/train_tfjs.cjs` out of the box.
  - **Pure JS Inference (No Native Addons):** `src/ai/ConvNetwork.cjs` provides a zero-dependency, pure-JavaScript implementation of the `10×10×18` circular-padded ConvNet and Tactical Safety Filter that runs on any Node.js version (`v18–v25+`) and in any browser.
  - **Python / PyTorch / JAX:** Both the self-play pipeline and the browser `HumanGameLogger` export standard JSON tensors (`10×10×18` canonical one-hot states, `400`-dim MCTS policy targets, and scalar value targets $z \in \{-1, 0, +1\}$) that can be loaded directly into a PyTorch or JAX DataLoader.

---

## 🚀 Quick Start

```bash
git clone https://github.com/augusto-espinel/Triantica.git
cd Triantica
npm install

# 1. Run the 20 automated architecture & engine validation tests
npm test

# 2. Start the local Vite development server (play at http://localhost:5173)
npm run dev

# 3. Run a headless AI evaluation benchmark
npm run test:ai
```

For full CLI training commands, checkpoint resumption, and dashboard publishing instructions, see **[README_QUICKSTART.md](README_QUICKSTART.md)**.

---

## 📚 Documentation Map

| Document | Audience & Purpose |
| :--- | :--- |
| **[README_QUICKSTART.md](README_QUICKSTART.md)** | Step-by-step setup, CLI training flags (`train_tfjs.cjs`), evaluation scripts, and browser controls. |
| **[docs/TRAINING_BOOK.md](docs/TRAINING_BOOK.md)** | Entry point to the **18-chapter RL Training Book** (`docs/training-book/`) covering theory, matrix sizing, bug post-mortems, and token economics. |
| **[docs/AI_ARCHITECTURE.md](docs/AI_ARCHITECTURE.md)** | Technical specification of the `10×10×18` `TFConvNetwork` / `ConvNetwork` (`ToroidalPad2D`, Policy/Value heads, Safety Filter) and legacy `401`-input MLP. |
| **[docs/QUIESCENCE_MCTS.md](docs/QUIESCENCE_MCTS.md)** | Mathematical formulation and empirical verification of `QuiescenceMCTS.cjs` for resolving enclosure-cascade horizon blindness. |
| **[ARCHITECTURE.md](ARCHITECTURE.md)** | Platform-agnostic software architecture, engine-view separation, and `HumanGameLogger` telemetry schema. |
| **[docs/EXECUTION_ROADMAP.md](docs/EXECUTION_ROADMAP.md)** | Project milestone log: Official 2D Variant (`2d-variant` branch, tag `v1.0.0-2d`), Full $T^2$ Torus (`main`), and 3D manifold generalization. |
| **[docs/TOROIDAL_3D_VISUALIZATION_CONCEPT.md](docs/TOROIDAL_3D_VISUALIZATION_CONCEPT.md)** | Mathematical & UX specification for the 2.5D tilted toroidal viewport, stencil/ghost-ring modes, and 3D surface projection. |
| **[docs/UI_VISUAL_IDENTITY_SPEC.md](docs/UI_VISUAL_IDENTITY_SPEC.md)** | *"Neon Manifold"* visual design system, color tokens, typography, and 3D D20 menu centerpiece. |
| **[docs/QUICK_REFERENCE.md](docs/QUICK_REFERENCE.md)** | Concise cheat sheet of Triantica rules, triangle rotations, enclosure mechanics, and AI difficulty tiers. |
| **[FOLDER_STRUCTURE.md](FOLDER_STRUCTURE.md)** | Repository layout, GitHub Pages deployment structure, and data flow. |
| **[CONTEXT.md](CONTEXT.md)** | Maintainer operational guide: current repository status, dashboard publishing workflow, and documentation maintenance checklist. |

---

## 🗂️ Core Codebase Overview

| File | Primary Responsibility |
| :--- | :--- |
| **`src/core/GridManager.js`** | Pure platform-agnostic game engine: $T^2$ toroidal / hybrid-2D manifold graph $G=(V_T, E_{\text{edge}}, E_{\text{vertex}})$, move validation (`isValidMove`), flood-fill enclosure (`claimEnclosedTriangles`), cluster BFS, and canonical `10×10×18` state encoding (`getCanonicalState`). |
| **`src/ai/ConvNetwork.cjs`** | Pure-JS inference & safety-filter implementation of the 3-layer circular-padded ConvNet (`10×10×18` $\to$ `400` Policy + `1` Value), including $O(1)$ `countWouldBeEnclosed` and $5\times 5$ `evaluateOpponentReplyRisk`. |
| **`src/server/train_tfjs.cjs`** | Hardware-accelerated `@tensorflow/tfjs-node` self-play RL pipeline (`TFConvNetwork`, `ToroidalPad2D`, cosine LR scheduler, isolated action gradients, 3-way evaluation harness, and automatic `*_best_network.json` checkpointing). |
| **`src/server/MCTS.cjs`** | Batched PUCT Monte Carlo Tree Search with virtual loss, Dirichlet root noise, temperature scheduling, and root-perspective value backups. |
| **`src/server/QuiescenceMCTS.cjs`** | Subclasses `MCTS` to add forced greedy enclosure-cascade rollouts at non-quiet leaves and root prior risk/enclosure shaping. |
| **`src/server/ReplayBuffer.cjs`** | Sliding-window FIFO circular experience replay buffer storing `(state, mctsPolicy, chosenIndex, valueTarget)`. |
| **`AIPlayer.js` & `src/players/AIPlayer.js`** | Browser (`BrowserConvNetwork`) and Node.js AI player interfaces supporting `Easy` (exploratory), `Medium` (`99%` raw ConvNet), and `Hard` (`100%` ConvNet + Top-12 Tactical Safety Filter) tiers, plus legacy `brain.js` compatibility. |
| **`src/players/HeuristicPlayer.js`** | Deterministic greedy tactical baseline that prioritizes immediate enclosure claims and cluster expansion. |
| **`game.js`** | Phaser 3 client (`BootScene`, `MenuScene`, `GameScene`) implementing the *Neon Manifold* 2.5D tilted toroidal viewport, smooth wrap-around panning, zoom, interactive tutorial, and `HumanGameLogger`. |
| **`src/data/GameLogger.js`** | Unified match telemetry logger (`GameLogger` & `HumanGameLogger`, `schemaVersion: "2.0-canonical"`) for exporting human-vs-AI trajectories to JSON. |
| **`trainedAI_network.json`** | Deployed production champion checkpoint (`TF-B15` Cycle 7: `99.0%` Raw / `100.0%` +Safety Filter vs. Heuristic). |
