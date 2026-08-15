"""Fit DOW / monthly / promo multipliers from daily bread sales CSV.

Expected columns (case-insensitive):

- ``date,qty`` — ISO dates (YYYY-MM-DD), or
- ``day,qty`` — integer day index (used only for residual spikes; DOW/month
  need ``date``)

Multipliers scale the rate (never additive)::

    base = mean(qty)
    M_DOW[d] = mean(qty | dow=d) / base
    M_month[m] = mean(qty | month=m) / base

Residual spike days (qty > spike_z * predicted) become short promo windows.

Usage::

    python -m supply_chain.demand.fit path/to/sales.csv
    python -m supply_chain.demand.fit path/to/sales.csv --write
    python -m supply_chain.demand.fit path/to/sales.csv --write -o config/bread_demand.json
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np

from supply_chain.demand.scenarios import (
    HORIZON_DAYS,
    ScenarioConfig,
    default_fitted_scenario_path,
    save_scenario_json,
    scenario_to_dict,
)


@dataclass(frozen=True)
class SalesRow:
    day_index: int | None
    dt: date | None
    qty: float


def _norm_header(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def _parse_date(value: str) -> date:
    text = value.strip()
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Unrecognized date: {value!r}")


def load_sales_csv(path: Path | str) -> list[SalesRow]:
    """Load daily sales rows from CSV."""
    target = Path(path)
    with target.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {target}")
        fields = {_norm_header(h): h for h in reader.fieldnames}
        qty_key = fields.get("qty") or fields.get("quantity") or fields.get("units")
        date_key = fields.get("date")
        day_key = fields.get("day") or fields.get("t") or fields.get("day_index")
        if qty_key is None:
            raise ValueError("CSV must include a qty (or quantity/units) column")
        if date_key is None and day_key is None:
            raise ValueError("CSV must include a date or day column")

        rows: list[SalesRow] = []
        for i, raw in enumerate(reader):
            qty = float(raw[qty_key])
            if qty < 0:
                raise ValueError(f"Negative qty on row {i + 2}")
            dt = _parse_date(raw[date_key]) if date_key else None
            day_index: int | None
            if day_key and raw.get(day_key) not in (None, ""):
                day_index = int(raw[day_key])
            elif dt is not None:
                day_index = dt.timetuple().tm_yday - 1  # 0-based within year
            else:
                day_index = None
            rows.append(SalesRow(day_index=day_index, dt=dt, qty=qty))
    if not rows:
        raise ValueError(f"CSV has no data rows: {target}")
    return rows


def fit_scenario_from_sales(
    rows: list[SalesRow],
    *,
    name: str = "from_csv",
    spike_z: float = 2.5,
    promo_duration_days: int = 3,
    promo_mult_cap: float = 3.0,
) -> ScenarioConfig:
    """Estimate ScenarioConfig multipliers from daily sales."""
    qtys = np.asarray([r.qty for r in rows], dtype=np.float64)
    base = float(qtys.mean())
    if base <= 0:
        raise ValueError("Mean demand must be > 0 to fit multipliers")

    # DOW: prefer calendar dates; else day_index % 7
    dow_sums = np.zeros(7, dtype=np.float64)
    dow_counts = np.zeros(7, dtype=np.float64)
    month_sums = np.zeros(12, dtype=np.float64)
    month_counts = np.zeros(12, dtype=np.float64)

    dated = [r for r in rows if r.dt is not None]
    if dated:
        for r in dated:
            assert r.dt is not None
            dow = r.dt.weekday()  # Mon=0
            dow_sums[dow] += r.qty
            dow_counts[dow] += 1.0
            month_sums[r.dt.month - 1] += r.qty
            month_counts[r.dt.month - 1] += 1.0
    else:
        for r in rows:
            if r.day_index is None:
                continue
            dow = int(r.day_index) % 7
            dow_sums[dow] += r.qty
            dow_counts[dow] += 1.0

    dow_mults: list[float] = []
    for d in range(7):
        if dow_counts[d] > 0:
            dow_mults.append(float(dow_sums[d] / dow_counts[d] / base))
        else:
            dow_mults.append(1.0)

    if month_counts.sum() > 0:
        monthly: list[float] = []
        for m in range(12):
            if month_counts[m] > 0:
                monthly.append(float(month_sums[m] / month_counts[m] / base))
            else:
                monthly.append(1.0)
        monthly_steps: tuple[float, ...] | None = tuple(monthly)
    else:
        monthly_steps = None

    # Residual spikes → promo windows (need day_index)
    windows: list[tuple[int, int, float]] = []
    if any(r.day_index is not None for r in rows):
        # Build predicted from DOW (+ month if available) for residual ratio
        for r in rows:
            if r.day_index is None:
                continue
            if r.dt is not None:
                m_dow = dow_mults[r.dt.weekday()]
                m_seas = (
                    monthly_steps[r.dt.month - 1] if monthly_steps is not None else 1.0
                )
            else:
                m_dow = dow_mults[int(r.day_index) % 7]
                m_seas = 1.0
            pred = base * m_dow * m_seas
            if pred <= 0:
                continue
            ratio = float(r.qty / pred)
            if ratio >= spike_z:
                start = int(r.day_index) % HORIZON_DAYS
                end = min(HORIZON_DAYS, start + max(1, promo_duration_days))
                mult = min(promo_mult_cap, max(1.8, ratio))
                windows.append((start, end, round(mult, 3)))

        # Merge overlapping windows keeping max mult
        if windows:
            windows.sort(key=lambda w: w[0])
            merged: list[tuple[int, int, float]] = [windows[0]]
            for start, end, mult in windows[1:]:
                ps, pe, pm = merged[-1]
                if start <= pe:
                    merged[-1] = (ps, max(pe, end), max(pm, mult))
                else:
                    merged.append((start, end, mult))
            windows = merged

    return ScenarioConfig(
        name=name,
        dist="poisson",
        base=round(base, 4),
        dow_multipliers=tuple(round(x, 4) for x in dow_mults),
        monthly_steps=(
            tuple(round(x, 4) for x in monthly_steps) if monthly_steps is not None else None
        ),
        promo_windows=tuple(windows),
        surge_prob_per_day=0.0,
        description=(
            f"Fitted from {len(rows)} daily sales rows "
            f"(spike_z={spike_z}, {len(windows)} promo window(s))."
        ),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit bread demand multipliers from a daily sales CSV."
    )
    parser.add_argument("csv", type=Path, help="Path to sales CSV (date,qty or day,qty)")
    parser.add_argument(
        "--write",
        action="store_true",
        help="Write fitted scenario JSON (default path: config/bread_demand.json)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (implies --write)",
    )
    parser.add_argument(
        "--spike-z",
        type=float,
        default=2.5,
        help="Residual ratio threshold for promo windows (default 2.5)",
    )
    parser.add_argument(
        "--name",
        default="from_csv",
        help="Scenario name stored in JSON (default from_csv)",
    )
    args = parser.parse_args(argv)

    rows = load_sales_csv(args.csv)
    cfg = fit_scenario_from_sales(rows, name=args.name, spike_z=args.spike_z)
    payload = scenario_to_dict(cfg)

    print(f"Fitted scenario '{cfg.name}' from {args.csv}")
    print(f"  n_days={len(rows)}  base={cfg.base}")
    print(f"  dow={list(cfg.dow_multipliers)}")
    if cfg.monthly_steps is not None:
        print(f"  monthly={list(cfg.monthly_steps)}")
    else:
        print("  monthly=(none — provide date column for monthly factors)")
    print(f"  promo_windows={list(cfg.promo_windows)}")

    out_path = args.output
    if args.write or out_path is not None:
        target = out_path if out_path is not None else default_fitted_scenario_path()
        save_scenario_json(cfg, target)
        print(f"  wrote {target}")
        print("  activate with scenario name: from_csv")

    # Avoid unused warning if caller only prints
    _ = payload
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
