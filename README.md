# RL Supply Chain Optimizer

Deep reinforcement learning decision-support for stochastic inventory management.

## Roadmap Gates

| Gate | Environment | Pass criteria |
|------|-------------|---------------|
| **G0** | Single-echelon, stationary demand, fixed lead time | **Mechanics pass:** ≥95% fill rate, stable policy, end-to-end pipeline |
| **G1** | + Stochastic lead times (2–6 days), supplier capacity (200/day) | **Profit pass:** ≥5% profit vs tuned (s,S), non-overlapping 95% CIs, ≥95% fill |
| G2 | Multi-echelon (future) | TBD |
| G3 | GNN + exogenous features (future) | TBD |

G0 does **not** require beating the (s,S) baseline on profit — in stationary single-echelon settings, tuned (s,S) is near the analytical optimum.

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt torch

# --- G0 (Phase 1 — complete) ---
python -m supply_chain.cli --phase g0 tune
python -m supply_chain.cli --phase g0 train
python -m supply_chain.cli --phase g0 evaluate   # mechanics pass
python -m supply_chain.cli --phase g0 status

# --- G1 (current) ---
python -m supply_chain.cli --phase g1 tune
python -m supply_chain.cli --phase g1 train
python -m supply_chain.cli --phase g1 evaluate

python -m supply_chain.cli dashboard
```

## G0 Results (Mechanics Pass)

| Metric | PPO Agent | Tuned (s, S) |
|--------|-----------|--------------|
| Mean profit | ~$8,870 | ~$16,948 |
| Fill rate | **99.9%** | 99.99% |
| Gate | **MECHANICS PASS** | — |

The tuned (s,S) policy (s=95, S=96) matches the Newsvendor optimum — outperforming it on profit is not expected in G0.

## G1 Environment

- **Stochastic lead time:** Uniform on {2, 3, 4, 5, 6} days (order crossover supported)
- **Supplier capacity:** 200 units/review period
- **Observation:** on-hand, backlog, pipeline arrival buckets (7-day horizon), last demand, time
- **Economics:** Same as G0 (p=$20, r=$10, h=$0.50, k=$10)

## Project Layout

```
config/phase1_single_echelon.yaml   # G0 gym-invmgmt topology
supply_chain/
  config.py                         # G0 constants
  g1_config.py                      # G1 constants
  g1_env.py                         # Stochastic lead time + capacity env
  phase.py                          # Phase routing (g0 / g1)
  env_factory.py                    # G0 wrappers
  baselines.py                      # (s, S) for both phases
  train.py / evaluate.py / cli.py
models/                             # G0 artifacts
models/g1/                          # G1 artifacts
results/                            # G0 evaluation
results/g1/                         # G1 evaluation
```
