# RL Supply Chain Optimizer

Deep reinforcement learning decision-support for stochastic inventory management, plus a **bread tiny-network ops demo** with shared dashboards and a tuned **(s,S)** replenishment baseline.

## Checkpoint — Bread network (SUCCESS — 2026-07-21)

**Status: SUCCESS / locked.** New chats should treat this as the current project state.

Live default policy = **tuned (s,S)** from [`config/network_ss_baseline.json`](config/network_ss_baseline.json). Cursor rule: `.cursor/rules/bread-network-checkpoint.mdc` (always apply).

| Item | Value |
|------|--------|
| Product | Bread (loaves) |
| Network | **2 stores** (A Quito, B Santo Domingo) → 1 warehouse → 1 supplier |
| Demand | Per-store Favorita BREAD/BAKERY shapes (`store_a` / `store_b`), base≈12 each |
| Perishability | Age vectors, shelf life 7d, FIFO sell, waste in profit |
| Baseline | Store **(s=25, S=35)**, warehouse **(s=25, S=45)** |
| Order limit | **None** (supplier qty uncapped) |
| Costs | Price $20, buy $10, hold $0.50/day, stockout $10, waste $10/loaf, delivery WH→store $5+$0.25/loaf, supplier→WH $15+$0.50/loaf |
| Bar to beat | ~**$5,040** profit/episode, fill ~**95.2%** (100×90, seed 42) |

**Bench (100 episodes × 90 days):** retuned perishable (s,S) profit ≈ **$5,040** (fill ≈ **95.2%**) beat prior frozen params ≈ **$3,559**. Re-run:

```bash
# Challenge the frozen baseline (default challenger = rules agent)
python -m supply_chain.cli network-bench

# Optional: retune a new (s,S) as challenger; only writes baseline if it beats
python -m supply_chain.cli network-bench --retune
python -m supply_chain.cli network-bench --retune --update-baseline
```

**Beat criteria:** challenger mean profit **higher** than frozen (s,S), **non-overlapping 95% profit CIs**, and fill **≥ 95%**. Opponent is always `config/network_ss_baseline.json` (not re-tuned each run).

Logging: dashboard event log + `[Agent]` / `[(s,S)]` actions; bench writes `results/network/benchmark.json` (gitignored). Baseline JSON is versioned and only updates with `--retune --update-baseline` after a PASS.

### Future goals (logged)

1. **Next (preferred):** Multi-SKU or second store on the same dashboards  
2. Master approve/override for large POs  
3. Cost-aware batching refinements if fixed delivery dominates  
4. Fit additional store POS CSVs if you expand beyond Favorita A/B  
5. RL / learned policy **only if** it beats this (s,S) on profit with non-overlapping CIs  
6. Auth / roles for real multi-user ops  

**Do not** restart one-SKU RL vs no-agent. Grow the network or add human override first.

## Roadmap Gates (RL single-echelon)

| Gate | Environment | Pass criteria |
|------|-------------|---------------|
| **G0** | Single-echelon, stationary demand, fixed lead time | **Mechanics pass:** ≥95% fill rate, stable policy, end-to-end pipeline |
| **G1** | + Stochastic lead times (2–6 days), supplier capacity (200/day) | **Profit pass:** ≥3% profit vs tuned (s,S), non-overlapping 95% CIs, ≥95% fill |
| G2 | Multi-echelon (future) | TBD |
| G3 | GNN + exogenous features (future) | TBD |

G0 does **not** require beating the (s,S) baseline on profit — in stationary single-echelon settings, tuned (s,S) is near the analytical optimum.

**Economics (G0 & G1):** unit price $20, procurement $10, holding $0.50, backlog penalty $10, **fixed order cost K=$10** per review period with a non-zero order.

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt torch

# --- Bread network (checkpoint) ---
python -m supply_chain.cli dashboard          # http://127.0.0.1:8000
python -m supply_chain.cli network-bench      # rules vs tuned (s,S)

# --- G0 ---
python -m supply_chain.cli --phase g0 tune
python -m supply_chain.cli --phase g0 train
python -m supply_chain.cli --phase g0 evaluate
python -m supply_chain.cli --phase g0 status

# --- G1 ---
python -m supply_chain.cli --phase g1 tune
python -m supply_chain.cli --phase g1 train --bc-only
python -m supply_chain.cli --phase g1 evaluate
```

## Tiny Network Demo (Bread)

Shared live state so Master / Store / Warehouse / Suppliers stay on the same page.

| URL | Role |
|-----|------|
| `/` | Master (HQ, demand, agent/(s,S), advance day) |
| `/store` | Store (sales, transfer requests) |
| `/warehouse` | Warehouse (fulfill, PO, advance day) |
| `/suppliers` | Suppliers (card, place PO) |
| `/planner` | RL order recommendation (G0-oriented) |

State file: `data/network_state.json` (auto-created; gitignored). Prefer **Reset demo** after pulls so baseline (s,S) loads cleanly.

## G0 Results (Mechanics Pass)

| Metric | PPO Agent | Tuned (s, S) |
|--------|-----------|--------------|
| Mean profit | ~$8,870 | ~$16,948 |
| Fill rate | **99.9%** | 99.99% |
| Gate | **MECHANICS PASS** | — |

## G1 Environment

- **Stochastic lead time:** Uniform on {2, 3, 4, 5, 6} days (order crossover supported)
- **Supplier capacity:** 200 units/review period (G1 env only; network demo has no PO cap)
- **Observation:** on-hand, backlog, pipeline arrival buckets (7-day horizon), last demand, time
- **Economics:** p=$20, r=$10, h=$0.50, b=$10, **K=$10**

## Project Layout

```
config/phase1_single_echelon.yaml   # G0 gym-invmgmt topology
config/network_ss_baseline.json     # Bread network tuned (s,S) baseline + future goals
supply_chain/
  network/                          # Tiny network state, agent, (s,S), baseline
  network_bench.py                  # Rules vs tuned (s,S) Monte Carlo bench
  dashboard/                        # Master/Store/Warehouse/Suppliers/Planner
  baselines.py / train.py / evaluate.py / cli.py
data/network_state.json             # Live demo state (gitignored)
results/network/                    # Bench JSON + plots (gitignored)
```
