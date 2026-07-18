"""Phase 1 MVP constants — locked specification."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "phase1_single_echelon.yaml"
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

# Economics
SELLING_PRICE = 20.0
PROCUREMENT_COST = 10.0
HOLDING_COST = 0.50
BACKLOG_PENALTY = 10.0
FIXED_ORDER_COST = 10.0  # flat fee per review period with a non-zero order (K)
MAX_ORDER_QTY = 500.0

# Dynamics
DEMAND_MEAN = 20
LEAD_TIME = 3
INITIAL_INVENTORY = 60
EPISODE_LENGTH = 90

# Training
TOTAL_TIMESTEPS = 500_000
N_EVAL_EPISODES = 1_000
MIN_COST_IMPROVEMENT = 0.05
MIN_FILL_RATE = 0.95
RANDOM_SEED = 42

# Baseline grid search ranges (inventory position targets)
SS_S_MIN = 40
SS_S_MAX = 200
SS_S_STEP = 5
SS_CAPITAL_S_MIN = 80
SS_CAPITAL_S_MAX = 400
SS_CAPITAL_S_STEP = 10

ENV_KWARGS = {
    "scenario": "custom",
    "config_path": str(CONFIG_PATH),
    "num_periods": EPISODE_LENGTH,
    "backlog": True,
    "demand_config": {
        "type": "stationary",
        "base_mu": DEMAND_MEAN,
        "use_goodwill": False,
    },
}
