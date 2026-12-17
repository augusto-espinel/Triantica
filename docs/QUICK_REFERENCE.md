# Triantica Quick Reference

## Game Rules Summary

### Setup
- **Board:** $10 \times 10$ periodic toroidal grid (`100` cells, `400` total triangle action slots).
- **Players:** 2 players (**Player 1: Red / Ares**, **Player 2: Blue / Tron**).
- **Cell Capacity:** Each cell can hold up to **2 non-overlapping triangles** sharing the same diagonal (`Group 0` `╱`: rotations `0` and `2`; `Group 1` `╲`: rotations `1` and `3`).

### Turn Sequence
1. Rotate your triangle preview (`0°`, `90°`, `180°`, `270°`).
2. Place on any valid empty slot.
3. Automatically claim any newly **enclosed** empty triangle slots (`claimEnclosedTriangles`).
4. **Bonus Turn Rule:** If your move encloses $\ge 1$ triangle (`claimed > 0`), you earn an **immediate extra turn** (`nextPlayer === currentPlayer`).

### Placement Rules
| Rule | Details |
| :--- | :--- |
| **First Move** | Anywhere on the empty board. |
| **Subsequent Moves** | Must share at least one vertex (corner) with any existing triangle on the board (`hasCorner`). |
| **No Diagonal Overlap** | A second triangle in the same cell must share the existing triangle's diagonal (`rot0 ↔ rot2` or `rot1 ↔ rot3`). Crossing diagonals overlaps by 50% and is illegal. |
| **Toroidal Topology ($T^2$)** | On `main` (`TF-B15`), both corner placement and orthogonal edge enclosure wrap seamlessly modulo 10 across all four borders (`100` unique vertices, each shared by `12` triangle slots). *(Note: The `2d-variant` branch preserves the `v1.0.0-2d` hybrid ruleset where enclosures wrap toroidally while corner placement is bounded to planar borders.)* |

### Enclosure & Contiguous Clusters
- **Enclosure:** Empty triangle slots are claimed when a contiguous region of empty slots is completely surrounded along all three triangle edges (`isTriangleEnclosed` flood-fill across orthogonal cell boundaries and same-cell diagonals).
- **Contiguous Cluster:** Two triangles belong to the same cluster if they belong to the same player and share a full edge (either across an orthogonal cell boundary or across the shared diagonal inside the same cell).
- **Winning Condition:** The game ends when all `200` triangle slots (`2` per cell $\times$ `100` cells) are filled. The player with the **largest single contiguous cluster** wins.

---

## Viewport & Game Controls

| Input | Action |
| :--- | :--- |
| **Click / Tap** | Place triangle (or position preview on mobile touchscreens) |
| **Mouse Wheel / `R` / `Space`** | Rotate triangle preview (`0° → 90° → 180° → 270°`) |
| **Drag Board (`> 8px`)** | Smoothly pan the periodic $10 \times 10$ toroidal surface ($T^2$) in any direction |
| **Pinch / Scroll (`Ctrl`)** | Zoom between `1.0×` ($10\times 10$ full torus) and `2.5×` ($4\times 4$ tactical view) |
| **`◈ TILT` Pill** | Toggle between **2.5D Tilted Tabletop Slab** and **2D Flat Projection** |
| **`⟳ WRAP` Pill** | Toggle between **Mode A (Strict $10\times 10$ Zero-Duplication Stencil)** and **Mode B ($12\times 12$ Ghost Ring)** |
| **`⌖ CENTER` Pill** | Smoothly reset toroidal pan offset $(\Delta u, \Delta v) \to (0, 0)$ and zoom |
| **`📤` Export Button** | Download completed `HvAI` match telemetry (`triantica_human_games_YYYY-MM-DD.json`) and flush the buffer |

---

## Triangle Orientations

```
Group 0 (╱ Slash Diagonal):             Group 1 (╲ Backslash Diagonal):
Rotation 0 (0°):    Rotation 2 (180°):  Rotation 1 (90°):   Rotation 3 (270°):
  ┌───┐               ┌───┐               ┌───┐               ┌───┐
  │▲ /│               │  /│               │\ ▲│               │\  │
  │ / │               │ / │               │ \ │               │ \ │
  │/  │               │/ ▼│               │  \│               │▼ \│
  └───┘               └───┘               └───┘               └───┘
 (Top-Left)         (Bottom-Right)       (Top-Right)        (Bottom-Left)
```

---

## AI Difficulty Levels (`Human vs. AI`)

All three browser difficulty tiers use the production `TF-B15` Dual-Head Toroidal `ConvNetwork` (`trainedAI_network.json`, `148,404` parameters):

| Level | Policy Selection | Tactical Safety Filter (`topK = 12`) | Benchmark vs. `HeuristicPlayer` |
| :--- | :--- | :--- | :--- |
| **Easy** | `35%` random exploration + `65%` 1-ply ConvNet policy | Disabled (`false`) | Casual / introductory play |
| **Medium** | `100%` raw 1-ply ConvNet policy (`exploration = 0`) | Disabled (`false`) | **`99.0%` Peak (`95.9%` Avg)** |
| **Hard** | `100%` 1-ply ConvNet policy (`exploration = 0`) | **Enabled (`true`, $O(1)$ 1-ply hole check)** | **`100.0%` (`1,000W / 0L / 0D`)** |

*(For full benchmark details across all experiments, see [`docs/training-book/09-experiment-reference.md`](./training-book/09-experiment-reference.md).)*
