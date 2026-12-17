# Triantica Folder Structure

Last updated: 2026-12-17

## Deployment (`main` branch root `/`)

GitHub Pages serves directly from the `main` branch root (`/`):

```
main/
├── index.html                    # Playable browser / PWA entry point
├── game.js                       # Phaser 3 scenes + 2.5D toroidal viewport + HumanGameLogger
├── AIPlayer.js                   # Browser AI wrapper (BrowserConvNetwork + Safety Filter)
├── trainedAI_network.json        # Deployed champion weights (TF-B15 Cycle 7)
├── manifest.json                 # PWA web app manifest
├── sw.js                         # Service worker for offline PWA support
├── .nojekyll                     # Prevent Jekyll processing on GitHub Pages
│
├── dashboard/                    # Training Telemetry Dashboard (served at /dashboard/)
│   ├── index.html                # Interactive dashboard UI
│   ├── experiments.json          # Canonical machine-readable experiment catalog
│   └── data/                     # Per-cycle training JSON logs & model checkpoints
│       └── TF-B*.json            # Individual experiment telemetry & *_network.json weights
│
└── docs/
    ├── TRAINING_BOOK.md          # Entry point to the 18-chapter RL Training Book
    └── training-book/            # Zero-Build SPA reader (served at /docs/training-book/)
        ├── index.html            # SPA reader entry point
        ├── reader.js             # Hash router, Marked + KaTeX renderer, full-text search
        ├── triantica-book.css    # Neon Manifold book stylesheet
        ├── 01-the-game.md .. 12-toroidal-3d-and-telemetry.md
        └── assets/               # Custom SVG diagrams & high-DPI gameplay screenshots
```

### Live URLs
- **Game (Web / PWA):** `https://augusto-espinel.github.io/Triantica/`
- **Telemetry Dashboard:** `https://augusto-espinel.github.io/Triantica/dashboard/`
- **Interactive RL Training Book:** `https://augusto-espinel.github.io/Triantica/docs/training-book/`

## Source Code & Tooling (`main` branch)

```
triantica/
├── src/
│   ├── core/
│   │   ├── GridManager.js        # Pure game logic, T² manifold graph & 10×10×18 encoding
│   │   └── GameSession.js        # Headless match orchestrator
│   ├── ai/
│   │   └── ConvNetwork.cjs       # Pure-JS 2-Head ConvNet + ToroidalPad2D + Safety Filter
│   ├── players/
│   │   ├── PlayerInterface.js    # Standardized player contract
│   │   ├── AIPlayer.js           # Node.js AI player (ConvNetwork + brain.js fallback)
│   │   ├── HeuristicPlayer.js    # Deterministic greedy enclosure & cluster baseline
│   │   └── RandomPlayer.js       # Uniform random baseline
│   ├── data/
│   │   ├── GameLogger.js         # Unified experiment & HumanGameLogger telemetry
│   │   └── ReplayBuffer.js       # ES module replay helper
│   └── server/
│       ├── train_tfjs.cjs        # Self-play RL pipeline (TFConvNetwork + QuiescenceMCTS)
│       ├── MCTS.cjs              # Batched PUCT Monte Carlo Tree Search
│       ├── QuiescenceMCTS.cjs    # Enclosure-cascade leaf rollouts & root risk shaping
│       ├── ReplayBuffer.cjs      # Sliding-window circular FIFO replay buffer
│       ├── GameAuditor.js        # Automated game invariant auditor
│       ├── runExperiment.js      # CLI benchmark runner
│       └── server.js             # Local Express API server
├── scripts/
│   ├── publish-dashboard.sh      # Validates dashboard/data/ against dashboard/experiments.json
│   ├── eval_random_2ply.cjs      # 100-game random-2-ply checkpoint evaluation script
│   └── evaluate.cjs              # Legacy feedforward evaluation script
├── tests/
│   ├── validate.js               # 20 automated architecture & telemetry validation tests
│   └── test_ai_integration.js    # AI integration test suite
└── experiments/                  # Historical baseline artifacts & backups
```

## Dashboard Publishing Workflow

```bash
# 1. Validate and clean dashboard/data/ against dashboard/experiments.json:
./scripts/publish-dashboard.sh

# 2. Commit and push to main (GitHub Pages deploys automatically from main /):
git add dashboard/
git commit -m "docs(dashboard): update experiment telemetry"
git push origin main
```

## Data Flow

```
src/server/train_tfjs.cjs ──► dashboard/data/TF-B15.json              (Cycle telemetry)
                          ──► dashboard/data/TF-B15_network.json      (Final cycle weights)
                          ──► dashboard/data/TF-B15_best_network.json (Peak vs-Heuristic weights)
                                       │
                                       ▼ (Promoted to production)
                              trainedAI_network.json                  (Loaded by browser AIPlayer.js)
```
