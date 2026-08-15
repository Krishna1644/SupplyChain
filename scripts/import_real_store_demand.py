"""Import public bakery sales into fitted store scenarios.

Sources:
- Corporacion Favorita (Kaggle store-sales) BREAD/BAKERY family, two stores
- Optional: French bakery baguette aggregates (single shop)

Writes:
- data/real_stores/*.csv (raw + scaled)
- config/bread_demand_store_a.json / store_b.json
"""

from __future__ import annotations

import zipfile
from dataclasses import replace
from pathlib import Path

import pandas as pd

from supply_chain.config import PROJECT_ROOT
from supply_chain.demand.fit import fit_scenario_from_sales, load_sales_csv
from supply_chain.demand.scenarios import save_scenario_json

DATA = PROJECT_ROOT / "data"
REAL = DATA / "real_stores"
CONFIG = PROJECT_ROOT / "config"
FAVORITA_ZIP = DATA / "favorita_probe.zip"
FAVORITA_DIR = DATA / "_favorita"
FRENCH_PROBE = DATA / "_probe_bakery.csv"


def _ensure_favorita_train() -> Path:
    train = FAVORITA_DIR / "train.csv"
    stores = FAVORITA_DIR / "stores.csv"
    if train.is_file() and stores.is_file():
        return train
    if not FAVORITA_ZIP.is_file():
        raise FileNotFoundError(
            f"Missing {FAVORITA_ZIP}. Download Favorita store-sales zip first."
        )
    FAVORITA_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(FAVORITA_ZIP) as zf:
        zf.extract("train.csv", FAVORITA_DIR)
        zf.extract("stores.csv", FAVORITA_DIR)
    return train


def _load_bread_bakery() -> pd.DataFrame:
    _ensure_favorita_train()
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        FAVORITA_DIR / "train.csv",
        chunksize=500_000,
        usecols=["date", "store_nbr", "family", "sales"],
    ):
        part = chunk[chunk["family"] == "BREAD/BAKERY"]
        if len(part):
            chunks.append(part)
    out = pd.concat(chunks, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    return out


def _daily_series(df: pd.DataFrame, store_nbr: int) -> pd.DataFrame:
    s = df[df["store_nbr"] == store_nbr].groupby("date", as_index=False)["sales"].sum()
    s = s.rename(columns={"sales": "qty"})
    s["qty"] = s["qty"].clip(lower=0).round().astype(int)
    full = pd.date_range(s["date"].min(), s["date"].max(), freq="D")
    s = s.set_index("date").reindex(full, fill_value=0).rename_axis("date").reset_index()
    s["qty"] = s["qty"].astype(int)
    return s


def _fit_scaled(raw: pd.DataFrame, name: str, description: str) -> Path:
    REAL.mkdir(parents=True, exist_ok=True)
    mean = float(raw["qty"].mean())
    if mean <= 0:
        raise ValueError(f"Non-positive mean for {name}")
    scaled = raw.copy()
    scaled["qty"] = (raw["qty"] * (12.0 / mean)).round().clip(lower=0).astype(int)
    scaled_path = REAL / f"{name}_scaled_mean12.csv"
    scaled.to_csv(scaled_path, index=False)

    rows = load_sales_csv(scaled_path)
    cfg = fit_scenario_from_sales(rows, name=name, spike_z=2.5)
    d0 = pd.to_datetime(raw["date"]).min().date()
    d1 = pd.to_datetime(raw["date"]).max().date()
    cfg = replace(
        cfg,
        base=12.0,
        description=(
            f"{description} Fitted from {len(rows)} days ({d0} to {d1}); "
            f"raw mean={mean:.1f} scaled to base=12."
        ),
    )
    out = CONFIG / f"bread_demand_{name}.json"
    save_scenario_json(cfg, out)
    print(f"{name}: days={len(rows)} raw_mean={mean:.1f} -> {out}")
    print(f"  dow={list(cfg.dow_multipliers)}")
    print(f"  monthly={list(cfg.monthly_steps) if cfg.monthly_steps else None}")
    print(f"  promo_windows={len(cfg.promo_windows)}")
    return out


def main() -> int:
    bakery = _load_bread_bakery()
    stores = pd.read_csv(FAVORITA_DIR / "stores.csv")
    g = bakery.groupby("store_nbr").agg(
        days=("date", "nunique"),
        mean=("sales", "mean"),
    )
    g = g[(g["days"] >= 365) & (g["mean"] > 50)].sort_values("mean", ascending=False)
    store_a = int(g.index[0])
    store_b = int(g.index[len(g) // 2]) if len(g) > 2 else int(g.index[-1])

    REAL.mkdir(parents=True, exist_ok=True)
    for sid, label in ((store_a, "store_a"), (store_b, "store_b")):
        daily = _daily_series(bakery, sid)
        raw_path = REAL / f"favorita_{label}_bread_bakery.csv"
        daily.to_csv(raw_path, index=False)
        meta = stores.loc[stores["store_nbr"] == sid].iloc[0]
        desc = (
            f"Favorita store {sid} ({meta['city']}, type {meta['type']}) "
            "BREAD/BAKERY daily sales (public Kaggle store-sales dataset)."
        )
        _fit_scaled(daily, label, desc)

    # Bonus: French bakery bread SKUs (single shop, not a second Favorita store)
    if FRENCH_PROBE.is_file():
        fr = pd.read_csv(FRENCH_PROBE)
        fr["date"] = pd.to_datetime(fr["date"])
        fr["Quantity"] = pd.to_numeric(fr["Quantity"], errors="coerce").fillna(0)
        mask = fr["article"].str.contains(
            "BAGUETTE|BANETTE|SPECIAL BREAD|BOULE|COMPLET", case=False, na=False
        )
        bread = (
            fr.loc[mask]
            .groupby("date", as_index=False)["Quantity"]
            .sum()
            .rename(columns={"Quantity": "qty"})
        )
        bread["qty"] = bread["qty"].clip(lower=0).round().astype(int)
        full = pd.date_range(bread["date"].min(), bread["date"].max(), freq="D")
        bread = (
            bread.set_index("date")
            .reindex(full, fill_value=0)
            .rename_axis("date")
            .reset_index()
        )
        bread["qty"] = bread["qty"].astype(int)
        bread.to_csv(REAL / "french_bakery_bread_loaves.csv", index=False)
        print(
            f"french bakery bread series: {len(bread)} days "
            f"mean={bread['qty'].mean():.1f} (bonus single-shop series)"
        )

    readme = REAL / "README.md"
    readme.write_text(
        "\n".join(
            [
                "# Real store bread demand extracts",
                "",
                "## Favorita (two grocery stores)",
                "",
                "Source: [Store Sales - Time Series Forecasting]",
                "(https://www.kaggle.com/competitions/store-sales-time-series-forecasting)",
                "(Corporacion Favorita). Family filter: `BREAD/BAKERY`.",
                "",
                "- `favorita_store_a_bread_bakery.csv` / `favorita_store_b_...` — raw daily units",
                "- `store_a_scaled_mean12.csv` / `store_b_scaled_mean12.csv` — same shape, mean≈12",
                "- Fitted scenarios: `config/bread_demand_store_a.json`, `..._store_b.json`",
                "",
                "Activate in the network:",
                "",
                "```python",
                'NetworkService(...).set_demand_scenario("store_a")',
                'NetworkService(...).set_demand_scenario("store_b")',
                "```",
                "",
                "## French bakery (bonus, one shop)",
                "",
                "Source: [French bakery daily sales](https://www.kaggle.com/datasets/matthieugimbert/french-bakery-daily-sales)",
                "(GitHub mirror). Bread-like articles aggregated to daily qty.",
                "",
                "One year+ is enough to estimate DOW and monthly multipliers; these series",
                "have ~4.6 years (Favorita) and ~1.75 years (French bakery).",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"wrote {readme}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
