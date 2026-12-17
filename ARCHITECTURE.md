# Triantica Unified Architecture

**Goal:** A single, modular JavaScript codebase that powers the interactive browser/PWA game (`game.js`), headless Node.js MCTS self-play training (`src/server/train_tfjs.cjs`), and telemetry dashboard (`dashboard/`) from one shared topological rules engine (`src/core/GridManager.js`).

---

## Design Principles

1. **Single Source of Truth (`src/core/GridManager.js`):** All placement legality, toroidal/manifold adjacency, enclosure detection, cluster BFS scoring, and `10×10×18` canonical state encoding live in one platform-agnostic module with zero DOM or Phaser dependencies.
2. **Strict Engine–View Separation:** The 2.5D tilted toroidal viewport, wrap-around panning, zoom, and 3D manifold projections (`game.js`) operate purely in the View-Projection layer via forward/inverse coordinate transforms, never mutating canonical grid coordinates $(g_x, g_y) \in \{0\dots 9\}^2$.
3. **Standardized Player Interface (`src/players/PlayerInterface.js`):** Uniform contract across `RandomPlayer`, `HeuristicPlayer`, `AIPlayer`, and human UI input.
4. **Hardware-Agnostic Tensor Portability:** Model weights (`trainedAI_network.json`, `dashboard/data/*_network.json`) and human/self-play match trajectories (`schemaVersion: "2.0-canonical"`) are serialized in portable JSON formats runnable in `@tensorflow/tfjs-node` (C++/Accelerate/Metal/CUDA), pure-JS (`src/ai/ConvNetwork.cjs`), or external Python/PyTorch pipelines.

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────────────┐
│              CORE GAME ENGINE (Platform-Agnostic ES Module)          │
│  ┌────────────────────────────────────────────────────────────────┐  │
│  │                   src/core/GridManager.js                      │  │
│  │  • Dual Face-Adjacency Manifold Graph G = (V_T, E_edge, E_vert)│  │
│  │  • Full T² Toroidal Topology (main) & Hybrid 2D (2d-variant)   │  │
│  │  • Canonical 10×10×18 One-Hot Encoding (getCanonicalState)     │  │
│  └────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │
         ┌─────────────────────────┼─────────────────────────┐
         ▼                         ▼                         ▼
┌─────────────────┐       ┌─────────────────┐       ┌─────────────────┐
│  BROWSER / PWA  │       │ NODE.JS SERVER  │       │ EVALUATION CLI  │
├─────────────────┤       ├─────────────────┤       ├─────────────────┤
│ game.js         │       │ train_tfjs.cjs  │       │ runExperiment.js│
│ (Phaser 3 UI)   │       │ QuiescenceMCTS  │       │ eval_tfjs.cjs   │
│                 │       │ ReplayBuffer    │       │                 │
│ AIPlayer.js     │       │ TFConvNetwork   │       │ ConvNetwork.cjs │
│ (BrowserConvNet)│       │ (ToroidalPad2D) │       │ HeuristicPlayer │
└────────┬────────┘       └────────┬────────┘       └────────┬────────┘
         │                         │                         │
         └─────────────────────────┼─────────────────────────┘
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│                    TELEMETRY & PERSISTENCE LAYER                     │
│  ┌────────────────────────────────────────────────────────────────┐  │
│  │  • Browser HvAI: HumanGameLogger (localStorage FIFO + Export)  │  │
│  │  • Training Runs: dashboard/data/TF-B*.json & *_network.json   │  │
│  │  • Dashboard UI: dashboard/index.html & experiments.json       │  │
│  └────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Repository Layout

```
triantica/
├── src/
│   ├── core/
│   │   ├── GridManager.js        # Pure game logic, T² manifold graph & 10×10×18 encoding
│   │   └── GameSession.js        # Headless match orchestrator between any 2 players
│   │
│   ├── ai/
│   │   └── ConvNetwork.cjs       # Pure-JS 2-Head ConvNet + ToroidalPad2D + Safety Filter
│   │
│   ├── players/
│   │   ├── PlayerInterface.js    # Base player contract
│   │   ├── AIPlayer.js           # Node.js AI player (ConvNetwork + brain.js legacy)
│   │   ├── HeuristicPlayer.js    # Deterministic greedy enclosure & cluster baseline
│   │   └── RandomPlayer.js       # Uniform random legal-move baseline
│   │
│   ├── data/
│   │   ├── GameLogger.js         # Unified experiment & HumanGameLogger telemetry
│   │   └── ReplayBuffer.js       # ES module replay helper
│   │
│   └── server/
│       ├── train_tfjs.cjs        # Self-play RL pipeline (TFConvNetwork + QuiescenceMCTS)
│       ├── MCTS.cjs              # Batched PUCT Monte Carlo Tree Search
│       ├── QuiescenceMCTS.cjs    # Enclosure-cascade leaf rollouts & risk shaping
│       ├── ReplayBuffer.cjs      # Sliding-window circular FIFO replay buffer
│       ├── GameAuditor.js        # Automated game invariant auditor
│       ├── runExperiment.js      # CLI benchmark runner
│       └── server.js             # Local Express API server
│
├── dashboard/
│   ├── index.html                # Interactive training telemetry dashboard
│   ├── experiments.json          # Canonical machine-readable experiment catalog
│   └── data/                     # Per-cycle training JSON logs & model checkpoints
│
├── docs/
│   ├── TRAINING_BOOK.md          # Entry point to the 18-chapter RL Training Book
│   ├── training-book/            # Zero-Build SPA reader & modular markdown chapters
│   ├── AI_ARCHITECTURE.md        # Neural network & MCTS technical specification
│   ├── QUIESCENCE_MCTS.md        # Quiescence MCTS mathematical specification
│   ├── EXECUTION_ROADMAP.md      # 2D release & 3D manifold roadmap
│   ├── TOROIDAL_3D_VISUALIZATION_CONCEPT.md # 2.5D/3D viewport projection spec
│   └── UI_VISUAL_IDENTITY_SPEC.md # "Neon Manifold" design system
│
├── tests/
│   ├── validate.js               # 20 automated validation tests
│   └── test_ai_integration.js    # AI integration test suite
│
├── index.html                    # Main game entry point (PWA enabled)
├── game.js                       # Phaser 3 scenes (BootScene, MenuScene, GameScene)
├── AIPlayer.js                   # Browser AI wrapper (BrowserConvNetwork + Safety Filter)
└── trainedAI_network.json        # Production champion weights (TF-B15 Cycle 7)
```

---

## Player Interface Contract (`src/players/PlayerInterface.js`)

```javascript
export class PlayerInterface {
  constructor(playerNumber, config = {}) {
    this.playerNumber = playerNumber;
    this.config = config;
  }

  // Returns a Promise resolving to { x, y, rotation }
  async getMove(gridManager) {
    throw new Error('Must implement getMove()');
  }

  isReady() {
    return true;
  }

  recordResult(winner) {}

  async initialize() {}
}
```

---

## Training Acceleration & Runtime Portability

### Unified Node.js + TensorFlow.js Architecture (`@tensorflow/tfjs-node`)
Because AlphaZero-style self-play alternates between CPU-bound tree traversal (`GridManager.clone()`, `executeMove()`, `countWouldBeEnclosed()`) and neural network leaf evaluation (`mctsBatchSize = 8`) thousands of times per game, keeping both the rules engine and the tensor backend inside a single Node.js process avoids cross-process IPC serialization bottlenecks.

- **On Apple Silicon (MacBook Pro / Mac Studio with Unified Memory):** `@tensorflow/tfjs-node` executes native C++ / Apple Accelerate / Metal operations directly against shared unified memory pages (`800 GB/s` on M2 Ultra), eliminating CPU$\leftrightarrow$GPU PCIe copy stalls on small MCTS batches (`B = 8`) and saturating SIMD tiles during replay-buffer backpropagation (`B = 256`).
- **On Linux / Windows (x86_64 CPU or NVIDIA CUDA):** The exact same `src/server/train_tfjs.cjs` pipeline runs on standard x86_64 CPUs via `@tensorflow/tfjs-node` or on NVIDIA GPUs via `@tensorflow/tfjs-node-gpu`.
- **Zero-Dependency Pure-JS Inference (`src/ai/ConvNetwork.cjs` & `AIPlayer.js`):** For browser play (`index.html`), automated tests (`npm test`), or lightweight CLI evaluation without native C++ addons, `ConvNetwork.cjs` implements the complete 3-layer circular-padded ConvNet (`ToroidalPad2D`), Batch Normalization, Policy/Value heads, and $O(1)$ Tactical Safety Filter in pure JavaScript.

---

## Telemetry & Data Schemas

### 1. Self-Play Cycle Telemetry (`dashboard/data/TF-B*.json`)
See **[`docs/training-book/appendices.md`](./docs/training-book/appendices.md)** for the full schema of per-cycle evaluation metrics (`vsRandom`, `vsHeuristic` Raw, `vsHeuristicSafe` with P1/P2 splits, cluster score percentiles, and loss curves) and **[`docs/training-book/09-experiment-reference.md`](./docs/training-book/09-experiment-reference.md)** for the canonical experiment benchmark table.

### 2. Human vs. AI Telemetry Export (`HumanGameLogger` — `schemaVersion: "2.0-canonical"`)

Browser and PWA `HvAI` sessions persist completed matches in `localStorage` (`triantica_human_games`) using a 100-game FIFO ring buffer with deduplication and quota-safe eviction. Clicking the **📤 Export** button next to the scoreboard downloads the JSON payload and flushes the buffer:

```json
{
  "schemaVersion": "2.0-canonical",
  "exportedAt": "2026-10-30T19:20:00.000Z",
  "gameCount": 12,
  "stateEncoding": {
    "state": "10x10x18 canonical one-hot (1800 floats, pre-move, player-relative)",
    "legacyState": "10x10x4 + 1 legacy vector (401 floats, pre-move, rotation=r/4.0)",
    "actionIndex": "(y * 10 + x) * 4 + rotation (0..399)",
    "valueTarget": "+1 if move.player won, -1 if lost, 0 if draw"
  },
  "games": [
    {
      "id": "human-1793388000000-a1b2c3",
      "timestamp": "2026-10-30T19:15:00.000Z",
      "mode": "HvAI",
      "difficulty": "hard",
      "humanPlayer": 1,
      "finalScores": { "1": 94, "2": 82 },
      "winner": 1,
      "forfeitedBy": null,
      "totalMoves": 148,
      "gridDimensions": { "rows": 10, "cols": 10 },
      "moves": [
        {
          "ply": 0,
          "player": 1,
          "isHuman": true,
          "state": [1, 0, 0, "... (1,800 pre-move floats)"],
          "legacyState": [0, -1, 0, -1, "... (401 pre-move floats)"],
          "move": { "x": 5, "y": 5, "rotation": 0 },
          "actionIndex": 220,
          "claimed": 0,
          "valueTarget": 1.0,
          "timestamp": 1793388002150
        }
      ]
    }
  ]
}
```
