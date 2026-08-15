"""Smoke demo: 30-day Surge and Intermittent demand samples.

Run::

    python -m supply_chain.demand.demo
"""

from __future__ import annotations

import numpy as np

from supply_chain.demand import DemandScenarioEngine, Supplier, SupplierConfig


def _summarize(name: str, path: np.ndarray, rates: np.ndarray) -> None:
    zeros = int(np.sum(path == 0))
    print(f"\n=== {name} (n={len(path)}) ===")
    print(f"  demand : {path.tolist()}")
    print(f"  lambda : {[round(float(x), 2) for x in rates]}")
    print(
        f"  stats  : mean={path.mean():.2f}  "
        f"var={path.var():.2f}  "
        f"min={int(path.min())}  max={int(path.max())}  "
        f"zeros={zeros}/{len(path)}"
    )


def main() -> None:
    rng = np.random.default_rng(42)

    surge = DemandScenarioEngine("surge", seed=7)
    intermittent = DemandScenarioEngine("intermittent", seed=7)

    surge_path = surge.generate(30, rng)
    # Fresh stream so intermittent isn't coupled to surge draws
    rng2 = np.random.default_rng(42)
    int_path = intermittent.generate(30, rng2)

    _summarize("Surge", surge_path, surge.rate_path(30))
    _summarize("Intermittent", int_path, intermittent.rate_path(30))

    # Prove promo multipliers actually fire on the surge calendar
    promo_days = [t for t in range(30) if surge.multipliers(t)[2] > 1.0]
    print(f"\nSurge promo days in [0,30): {promo_days}")
    if promo_days:
        t0 = promo_days[0]
        _, _, m = surge.multipliers(t0)
        print(f"  example t={t0}: M_promo={m:.2f}, lambda={surge.lambda_t(t0):.2f}")

    # Quick supplier uncertainty sample
    supplier = Supplier(
        SupplierConfig(p_late=0.3, p_partial=0.4, standard_lead_time=3)
    )
    print("\n=== Supplier fulfill samples (order_qty=100) ===")
    for i in range(5):
        r = supplier.fulfill(100, rng)
        print(
            f"  #{i}: delivered={r.delivered_qty}  "
            f"lead={r.lead_time}  late={r.was_late}  partial={r.was_partial}"
        )


if __name__ == "__main__":
    main()
