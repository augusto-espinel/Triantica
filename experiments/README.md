# Experiments Directory (`experiments/`)

This directory contains historical baseline datasets (`experiments/data/baseline-random-100.json`) and early feedforward network checkpoints (`experiments/backups/`).

---

## Where Latest Experiment Telemetry Lives (`dashboard/`)

Starting with the TensorFlow.js migration (`TF-B1` through `TF-B15`), all training telemetry, per-cycle evaluation metrics, and trained neural network checkpoints (`*_network.json` and `*_best_network.json`) are stored in **`dashboard/data/`** and indexed in **`dashboard/experiments.json`** so they are automatically rendered by the live Telemetry Dashboard:

- **Live Telemetry Dashboard:** [https://augusto-espinel.github.io/Triantica/dashboard/](https://augusto-espinel.github.io/Triantica/dashboard/)
- **Canonical Experiment Reference Table:** [`docs/training-book/09-experiment-reference.md`](../docs/training-book/09-experiment-reference.md)
- **Production Champion Weights:** [`trainedAI_network.json`](../trainedAI_network.json) (promoted from `dashboard/data/TF-B15_best_network.json`)

For instructions on running new experiments and publishing results to the dashboard, see **[`README_QUICKSTART.md`](../README_QUICKSTART.md)** and **[`CONTEXT.md`](../CONTEXT.md)**.
