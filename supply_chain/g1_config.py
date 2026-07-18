"""G1 configuration — stochastic lead times and supplier capacity constraints."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models" / "g1"
RESULTS_DIR = PROJECT_ROOT / "results" / "g1"

# Economics (inherited from Phase 1)
SELLING_PRICE = 20.0
PROCUREMENT_COST = 10.0
HOLDING_COST = 0.50
BACKLOG_PENALTY = 10.0
FIXED_ORDER_COST = 10.0  # flat fee per review period with a non-zero order (K)
MAX_ORDER_QTY = 500.0

# Dynamics
DEMAND_MEAN = 20
INITIAL_INVENTORY = 60
EPISODE_LENGTH = 90

# G1 complexity
LEAD_TIME_MIN = 2
LEAD_TIME_MAX = 6
SUPPLIER_CAPACITY = 200.0
MAX_PIPELINE_HORIZON = LEAD_TIME_MAX + 1

# Training / evaluation
TOTAL_TIMESTEPS = 500_000
N_EVAL_EPISODES = 1_000
MIN_FILL_RATE = 0.95
MIN_COST_IMPROVEMENT = 0.03  # G1 gate: beat tuned (s,S) profit by >= 3%
RANDOM_SEED = 42

# Baseline grid search (uses expected lead time for planning, tuned on G1 env)
SS_S_MIN = 40
SS_S_MAX = 220
SS_S_STEP = 5
SS_CAPITAL_S_MIN = 80
SS_CAPITAL_S_MAX = 450
SS_CAPITAL_S_STEP = 10
