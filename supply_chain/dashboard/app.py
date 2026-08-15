"""Web dashboards: bread tiny network + RL planner."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

from supply_chain.config import LEAD_TIME, MAX_ORDER_QTY, RESULTS_DIR
from supply_chain.network.models import NetworkError
from supply_chain.network.service import NetworkService

app = FastAPI(title="Bread Supply Network", version="0.2.0")

DASHBOARD_DIR = Path(__file__).resolve().parent
PAGES_DIR = DASHBOARD_DIR / "pages"
STATIC_DIR = DASHBOARD_DIR / "static"

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_network = NetworkService()


class QtyBody(BaseModel):
    qty: int = Field(..., gt=0)
    store_id: str = "store_a"


class OrderIdBody(BaseModel):
    order_id: str


class AgentEnabledBody(BaseModel):
    enabled: bool


def _page(name: str) -> HTMLResponse:
    path = PAGES_DIR / name
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Page not found: {name}")
    # utf-8-sig strips a BOM left by some Windows editors (breaks inline JS in browsers)
    html = path.read_text(encoding="utf-8-sig")
    if name == "planner.html":
        html = html.replace("__MAX_ORDER__", str(int(MAX_ORDER_QTY)))
    return HTMLResponse(html)


def _network_call(fn):
    try:
        return fn()
    except NetworkError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/", response_class=HTMLResponse)
async def master_page():
    return _page("master.html")


@app.get("/store", response_class=HTMLResponse)
async def store_page_redirect():
    from fastapi.responses import RedirectResponse

    return RedirectResponse(url="/store/a", status_code=302)


@app.get("/store/{store_key}", response_class=HTMLResponse)
async def store_page(store_key: str):
    key = store_key.strip().lower()
    if key in ("a", "store_a"):
        sid = "store_a"
    elif key in ("b", "store_b"):
        sid = "store_b"
    else:
        raise HTTPException(status_code=404, detail="Unknown store")
    html = (PAGES_DIR / "store.html").read_text(encoding="utf-8-sig")
    html = html.replace("__STORE_ID__", sid)
    label = "Store A (Quito)" if sid == "store_a" else "Store B (Santo Domingo)"
    html = html.replace("__STORE_LABEL__", label)
    return HTMLResponse(html)


@app.get("/warehouse", response_class=HTMLResponse)
async def warehouse_page():
    return _page("warehouse.html")


@app.get("/suppliers", response_class=HTMLResponse)
async def suppliers_page():
    return _page("suppliers.html")


@app.get("/planner", response_class=HTMLResponse)
async def planner_page():
    return _page("planner.html")


@app.get("/api/network")
async def api_network():
    return _network.snapshot()


@app.post("/api/network/advance-day")
async def api_advance_day():
    return _network_call(_network.advance_day)


@app.post("/api/network/reset")
async def api_reset():
    return _network_call(_network.reset)


@app.post("/api/network/agent/enabled")
async def api_agent_enabled(body: AgentEnabledBody):
    return _network_call(lambda: _network.set_agent_enabled(body.enabled))


@app.post("/api/network/agent/run")
async def api_agent_run():
    return _network_call(lambda: _network.run_agent(force=True))


@app.post("/api/store/sell")
async def api_store_sell(body: QtyBody):
    return _network_call(lambda: _network.sell(body.qty, store_id=body.store_id))


@app.post("/api/store/request-transfer")
async def api_request_transfer(body: QtyBody):
    return _network_call(
        lambda: _network.request_transfer(body.qty, store_id=body.store_id)
    )


@app.post("/api/warehouse/fulfill-transfer")
async def api_fulfill_transfer(body: OrderIdBody):
    return _network_call(lambda: _network.fulfill_transfer(body.order_id))


@app.post("/api/warehouse/order-supplier")
async def api_order_supplier(body: QtyBody):
    return _network_call(lambda: _network.order_supplier(body.qty))


@app.post("/api/warehouse/receive")
async def api_receive(body: OrderIdBody):
    return _network_call(lambda: _network.receive(body.order_id))


@app.get("/api/recommend")
async def api_recommend(
    on_hand: float,
    backlog: float = 0.0,
    pipeline: str = "0,0,0",
    period: int = 0,
    seed: int = 42,
):
    try:
        from supply_chain.recommend import recommend_order
    except Exception as exc:  # noqa: BLE001 — surface import/env issues to the planner UI
        raise HTTPException(
            status_code=503,
            detail=f"Planner dependencies unavailable: {exc}",
        ) from exc
    pipe = [float(x) for x in pipeline.split(",")]
    while len(pipe) < LEAD_TIME:
        pipe.append(0.0)
    return recommend_order(
        on_hand=on_hand,
        pipeline=pipe[:LEAD_TIME],
        backlog=backlog,
        period=period,
        seed=seed,
    )


@app.get("/api/evaluation")
async def api_evaluation():
    path = RESULTS_DIR / "evaluation_results.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Run evaluation first")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/results/{filename}")
async def serve_plot(filename: str):
    path = RESULTS_DIR / filename
    if path.exists():
        return FileResponse(path)
    raise HTTPException(status_code=404)


def run_dashboard(host: str = "127.0.0.1", port: int = 8000) -> None:
    print(f"Bread network dashboard -> http://{host}:{port}")
    print("  Master / Store A / Store B / Warehouse / Suppliers / Planner")
    uvicorn.run(app, host=host, port=port)
