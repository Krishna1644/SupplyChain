"""Lightweight supplier uncertainty: late delivery and partial fulfillment.

Deterministic network POs use a fixed lead time today. This helper samples
realized (delivered_qty, lead_time) from an order quantity without touching
P&L or the network service.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SupplierConfig:
    """Stochastic delivery parameters."""

    standard_lead_time: int = 3
    # Extra days added when a late event fires (discrete support).
    late_extra_days: tuple[int, ...] = (1, 2, 3)
    p_late: float = 0.10
    p_partial: float = 0.15
    # Uniform fraction of ordered qty when partial fulfillment fires.
    partial_min_frac: float = 0.50
    partial_max_frac: float = 0.90
    # Optional noise around the (possibly late) lead time, floored at 1.
    lead_time_jitter: tuple[int, ...] = (0,)


@dataclass(frozen=True)
class DeliveryResult:
    ordered_qty: int
    delivered_qty: int
    lead_time: int
    was_late: bool
    was_partial: bool


class Supplier:
    """Sample realized delivery quantity and lead time for a PO."""

    def __init__(self, config: SupplierConfig | None = None) -> None:
        self.config = config or SupplierConfig()
        self._validate()

    def _validate(self) -> None:
        c = self.config
        if c.standard_lead_time < 1:
            raise ValueError("standard_lead_time must be ≥ 1")
        if not 0.0 <= c.p_late <= 1.0:
            raise ValueError("p_late must be in [0, 1]")
        if not 0.0 <= c.p_partial <= 1.0:
            raise ValueError("p_partial must be in [0, 1]")
        if not 0.0 < c.partial_min_frac <= c.partial_max_frac <= 1.0:
            raise ValueError("partial fracs must satisfy 0 < min ≤ max ≤ 1")
        if not c.late_extra_days or any(d < 0 for d in c.late_extra_days):
            raise ValueError("late_extra_days must be non-empty non-negative ints")

    def fulfill(self, order_qty: int, rng: np.random.Generator) -> DeliveryResult:
        """Return delivered quantity and realized lead time for ``order_qty``."""
        qty = int(order_qty)
        if qty < 0:
            raise ValueError("order_qty must be ≥ 0")
        if qty == 0:
            return DeliveryResult(
                ordered_qty=0,
                delivered_qty=0,
                lead_time=self.config.standard_lead_time,
                was_late=False,
                was_partial=False,
            )

        was_partial = bool(rng.random() < self.config.p_partial)
        if was_partial:
            frac = float(
                rng.uniform(self.config.partial_min_frac, self.config.partial_max_frac)
            )
            delivered = max(0, int(np.floor(qty * frac)))
            # Never deliver more than ordered; keep at least 1 if order ≥ 1
            # unless frac floors to 0 (allowed for very small orders).
            delivered = min(delivered, qty)
        else:
            delivered = qty

        was_late = bool(rng.random() < self.config.p_late)
        lead = int(self.config.standard_lead_time)
        if was_late:
            lead += int(rng.choice(self.config.late_extra_days))
        if self.config.lead_time_jitter and self.config.lead_time_jitter != (0,):
            lead += int(rng.choice(self.config.lead_time_jitter))
        lead = max(1, lead)

        return DeliveryResult(
            ordered_qty=qty,
            delivered_qty=delivered,
            lead_time=lead,
            was_late=was_late,
            was_partial=was_partial,
        )


__all__ = [
    "DeliveryResult",
    "Supplier",
    "SupplierConfig",
]
