> **[📚 Training Book Index](./README.md)** | [← 11E: Quiescence MCTS & Full Torus (T²)](./11e-quiescence-mcts-and-torus-mastery.md) | [Appendices A, B & C →](./appendices.md)

---

## 12. Toroidal 3D Visualization, Dual-View Projection & Human Telemetry {#12-toroidal-visualization}

![Toroidal Pan — Wrap-around seam visible on the tilted 2.5D viewport](./assets/triantica-toroidal-pan-seam.png)

![Toroidal Wrap-Around — Seamless edge connections on T²](./assets/diagrams/toroidal-wrap.svg)

To make the $T^2$ topology intuitive for human players while preserving the mathematical integrity of the core engine and AI tensor pipeline, Triantica enforces a strict **Engine-View Separation Architecture**:

<details>
<summary>📐 Diagram: STRICT ENGINE / VIEW-PROJECTION SEPARATION (click to expand ASCII)</summary>

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                 STRICT ENGINE / VIEW-PROJECTION SEPARATION                   │
├──────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   CORE ENGINE & AI LAYER (`GridManager.js`, `ConvNetwork.cjs`, `MCTS.cjs`)   │
│   ────────────────────────────────────────────────────────────────────────   │
│   • Canonical discrete `[10 × 10]` cell coordinates (`x, y ∈ {0..9}`)        │
│   • Planar-Corner Baseline (`TF-B14`): Planar corners + Toroidal flood-fill  │
│   • Full Torus (`TF-B15`): Full $T^2$ modulo vertex & edge adjacency (100    │
│     unique vertices, each shared by 12 triangles) + `ToroidalPad2D`          │
│   • Zero dependency on camera angles, 3D meshes, or Phaser rendering         │
│                                                                              │
│                                      │                                       │
│                         Pure State Projection $(u, v)$                       │
│                                      ▼                                       │
│   VIEW-PROJECTION LAYER (`GameScene` in `game.js` + 3D Companion Concept)    │
│   ────────────────────────────────────────────────────────────────────────   │
│   • 2.5D Tilted Toroidal Viewport (`boardToScreen` / `screenToBoard`):       │
│     Shifts visual origin `(panOffset.u, panOffset.v)` modulo 10 so any       │
│     wrap-around cluster can be centered seamlessly on the flat/tilted screen.│
│   • Synchronized 3D Surface Projection (`docs/TOROIDAL_3D_VISUALIZATION_...`)│
│     Maps normalized grid coordinates $(u, v) = (x/10, y/10) \in [0, 1)^2$    │
│     onto a closed 3D ring torus ($R = 2.5, r = 1.0$) or hinged polyhedron:   │
│       $X(\theta, \phi) = (R + r \cos\phi)\cos\theta$                         │
│       $Y(\theta, \phi) = (R + r \cos\phi)\sin\theta$                         │
│       $Z(\theta, \phi) = r \sin\phi$                                         │
│     where $\theta = 2\pi u$ (major ring) and $\phi = 2\pi v$ (minor tube).   │
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────┘
```

</details>

### Dual-View Projection Mechanics: How 2D Panning and the 3D Parametric Ring Torus Synchronize

1. **Translation-Invariant 2.5D Toroidal Viewport (`GameScene` in `game.js`):**
   On a traditional flat board, pieces near $(x=0, y=0)$ and $(x=9, y=9)$ sit at opposite corners of the screen, making it difficult for human players to spot wrap-around enclosures. The interactive 2.5D Toroidal Viewport (`boardToScreen` and `screenToBoard` in `game.js`) decouples logical board coordinates $(x, y) \in \{0\dots 9\}^2$ from screen coordinates $(s_x, s_y)$ via a continuous viewport offset $(\Delta u, \Delta v) \in [0, 10)^2$:
   $$u = (x + \Delta u) \bmod 10, \qquad v = (y + \Delta v) \bmod 10$$
   Dragging the board (`> 8px` threshold) shifts $(\Delta u, \Delta v)$ smoothly at 60 FPS across both **Mode A (Strict $10\times 10$ Zero-Duplication Stencil Slab)** and **Mode B ($12\times 12$ Translucent Ghost Ring)**, allowing a player to center any cross-seam battle directly in the middle of the 2.5D tabletop without mutating a single coordinate in `GridManager.js`.
2. **Parametric 3D Ring Torus & Hinged Surface Projection (`docs/TOROIDAL_3D_VISUALIZATION_CONCEPT.md`):**
   Alongside the 2.5D tabletop slab (and the rotating 3D D20 geodesic icosahedron centerpiece in `MenuScene`), the dual-view mathematical formulation maps normalized board coordinates $(u, v) = (x/10, y/10) \in [0, 1)^2$ onto a continuous 3D ring torus with major radius $R = 2.5$ and minor tube radius $r = 1.0$:
   $$X(\theta, \phi) = (R + r\cos\phi)\cos\theta, \quad Y(\theta, \phi) = (R + r\cos\phi)\sin\theta, \quad Z(\theta, \phi) = r\sin\phi$$
   where $\theta = 2\pi u$ sweeps around the major ring and $\phi = 2\pi v$ sweeps around the minor tube cross-section.

### Continuous Learning from Human Play (Human Match Telemetry Logger, `HumanGameLogger` in `src/data/GameLogger.js` & `game.js`)
With `TF-B15` deployed to production (`trainedAI_network.json`) across **Easy** (`35%` random exploration), **Medium** (`99.0%` Raw 1-ply ConvNet), and **Hard** (`100.0%` ConvNet + Top-12 Tactical Safety Filter), the browser and PWA client includes a built-in **human match telemetry logger** (`HumanGameLogger` in `game.js` and `src/data/GameLogger.js`, persisted in a 100-game FIFO ring buffer under `localStorage['triantica_human_games']` with one-click JSON export).

Every completed human match records pre-move canonical `10×10×18` ego-centric states (`1,800` floats), legacy `401`-float states, chosen action indices (`0..399`), immediate enclosure claims, and terminal value targets ($z \in \{-1, 0, +1\}$). Because human trajectories use the exact same canonical format as self-play MCTS trajectories (`schemaVersion: "2.0-canonical"`), they can be injected directly into the experience replay buffer (`src/server/ReplayBuffer.cjs`)—enabling continuous human-in-the-loop reinforcement learning without altering the core training pipeline.

#### Early Playtesting Findings & Next-Generation Strategic Horizons
Early human playtesting against the `TF-B15` champion network at its peak setting (`Hard`: Master ConvNet + Tactical Safety Filter) reveals a **well-balanced, tactically sharp midgame**, but exposes **limits in multi-turn strategic depth during the late game**, highlighting exactly why human-in-the-loop trajectory logging is essential for the next training phase:

1. **Late-Game Greedy Baiting & Forced Sacrifice Traps (Zugzwang / Tempo Counting):**
   - In the late game, as free board space tightens, a human player can deliberately construct **bait traps**—offering the AI a small, immediately completable cluster (or forcing it to fill a minor cavity) in a way that compels the AI, on its subsequent turn, to play the final wall move that grants the human a much larger adjacent cluster.
   - Because the browser inference engine (`AIPlayer.js` / `src/ai/ConvNetwork.cjs`) evaluates moves using the 1-ply policy head plus a 1-step tactical safety filter (`topK = 12`), and even training-time `QuiescenceMCTS.cjs` (`50` simulations) prioritizes immediate greedy enclosure rollouts, the AI currently lacks **non-greedy tempo counting**.
   - **Strategic Remedy:** Rather than greedily claiming or filling a small cluster immediately, a deeper multi-ply search (or a policy refined on human trap trajectories) must count the remaining safe liberties and explicitly model the opponent's response—assuming the human will attempt to capture the larger cluster—and intentionally decline or delay the greedy capture to pass the unfavorable tempo back to the opponent.
2. **Latent "Trains of Enclosures" (Multi-Cluster Chain-Reaction Seeding):**
   - A second, even deeper strategic horizon involves placing seemingly disconnected triangles across the $T^2$ manifold so that, many turns later, they align into a **continuous "train" (daisy-chain) of sequential enclosures**—where closing one small territory automatically supplies the missing wall for the next adjacent cavity in a cascading domino effect.
   - This long-horizon topological pattern is still an open frontier of mastery for both human play and the current neural network. Capturing human-vs-AI games via `HumanGameLogger` (`src/data/GameLogger.js`) alongside deeper MCTS lookahead during future self-play cycles provides the ideal testbed for discovering, formalizing, and training these multi-stage enclosure trains.

---

> [← 11E: Quiescence MCTS & Full Torus (T²)](./11e-quiescence-mcts-and-torus-mastery.md) | **[📚 Training Book Index](./README.md)** | [Appendices A, B & C →](./appendices.md)
