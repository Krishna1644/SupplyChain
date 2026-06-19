"""Web dashboard for Phase 1 planner decision support."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from supply_chain.config import LEAD_TIME, MAX_ORDER_QTY, RESULTS_DIR
from supply_chain.recommend import recommend_order

app = FastAPI(title="RL Supply Chain Optimizer", version="0.1.0")

DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>RL Supply Chain Optimizer — Phase 1</title>
  <style>
    :root { --bg: #0f1419; --card: #1a2332; --text: #e6edf3; --accent: #58a6ff; --green: #3fb950; --red: #f85149; }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: 'Segoe UI', system-ui, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }
    header { padding: 1.5rem 2rem; border-bottom: 1px solid #30363d; }
    header h1 { font-size: 1.4rem; font-weight: 600; }
    header p { color: #8b949e; font-size: 0.9rem; margin-top: 0.25rem; }
    main { max-width: 1100px; margin: 0 auto; padding: 2rem; display: grid; gap: 1.5rem; }
    .card { background: var(--card); border: 1px solid #30363d; border-radius: 8px; padding: 1.25rem 1.5rem; }
    .card h2 { font-size: 1rem; margin-bottom: 1rem; color: var(--accent); }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 1rem; }
    label { display: block; font-size: 0.8rem; color: #8b949e; margin-bottom: 0.3rem; }
    input { width: 100%; padding: 0.5rem; border: 1px solid #30363d; border-radius: 4px; background: #0d1117; color: var(--text); }
    button { margin-top: 1rem; padding: 0.6rem 1.2rem; background: var(--accent); color: #0d1117; border: none; border-radius: 4px; font-weight: 600; cursor: pointer; }
    button:hover { opacity: 0.9; }
    .result { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-top: 1rem; }
    .metric { background: #0d1117; padding: 1rem; border-radius: 6px; text-align: center; }
    .metric .value { font-size: 2rem; font-weight: 700; }
    .metric .label { font-size: 0.8rem; color: #8b949e; }
    .ppo .value { color: var(--accent); }
    .ss .value { color: var(--green); }
    .gate-pass { color: var(--green); }
    .gate-fail { color: var(--red); }
    .plots { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
    .plots img { width: 100%; border-radius: 6px; border: 1px solid #30363d; }
    @media (max-width: 700px) { .result, .plots { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <header>
    <h1>RL Supply Chain Optimizer</h1>
    <p>Phase 1 MVP — Single-echelon replenishment decision support (human-in-the-loop)</p>
  </header>
  <main>
    <section class="card">
      <h2>Order Recommendation</h2>
      <div class="grid">
        <div><label>On-hand inventory (units)</label><input id="on_hand" type="number" value="60" step="1"></div>
        <div><label>Backlog (units)</label><input id="backlog" type="number" value="0" step="1"></div>
        <div><label>Pipeline day 1 (arriving today)</label><input id="p0" type="number" value="0" step="1"></div>
        <div><label>Pipeline day 2</label><input id="p1" type="number" value="0" step="1"></div>
        <div><label>Pipeline day 3</label><input id="p2" type="number" value="0" step="1"></div>
        <div><label>Review period (day)</label><input id="period" type="number" value="0" step="1"></div>
      </div>
      <button onclick="getRecommendation()">Get Recommendation</button>
      <div class="result" id="results" style="display:none">
        <div class="metric ppo"><div class="value" id="ppo_order">—</div><div class="label">PPO Recommended Order</div></div>
        <div class="metric ss"><div class="value" id="ss_order">—</div><div class="label">(s, S) Baseline Order</div></div>
      </div>
      <p id="inv_pos" style="margin-top:0.75rem;color:#8b949e;font-size:0.85rem"></p>
    </section>

    <section class="card" id="gate-card" style="display:none">
      <h2>Evaluation Gate</h2>
      <p id="gate-message"></p>
    </section>

    <section class="card" id="plots-card" style="display:none">
      <h2>Evaluation Plots</h2>
      <div class="plots">
        <img id="plot-cost" alt="Cost boxplot">
        <img id="plot-scatter" alt="Service level scatter">
        <img id="plot-inv" alt="Inventory tracking" style="grid-column: 1 / -1">
      </div>
    </section>
  </main>
  <script>
    async function getRecommendation() {
      const params = new URLSearchParams({
        on_hand: document.getElementById('on_hand').value,
        backlog: document.getElementById('backlog').value,
        pipeline: [document.getElementById('p0').value, document.getElementById('p1').value, document.getElementById('p2').value].join(','),
        period: document.getElementById('period').value,
      });
      const res = await fetch('/api/recommend?' + params);
      const data = await res.json();
      document.getElementById('results').style.display = 'grid';
      document.getElementById('ppo_order').textContent = data.recommendations.ppo_units != null
        ? data.recommendations.ppo_units.toFixed(1) + ' units' : 'N/A (train first)';
      document.getElementById('ss_order').textContent = data.recommendations.ss_units.toFixed(1) + ' units';
      document.getElementById('inv_pos').textContent =
        'Inventory position: ' + data.state.inventory_position.toFixed(1) + ' units | Max order: __MAX_ORDER__';
    }

    async function loadEvaluation() {
      try {
        const res = await fetch('/api/evaluation');
        if (!res.ok) return;
        const data = await res.json();
        document.getElementById('gate-card').style.display = 'block';
        const el = document.getElementById('gate-message');
        el.textContent = data.gate.message;
        el.className = data.gate.passed ? 'gate-pass' : 'gate-fail';

        document.getElementById('plots-card').style.display = 'block';
        document.getElementById('plot-cost').src = '/results/cost_boxplot.png?t=' + Date.now();
        document.getElementById('plot-scatter').src = '/results/service_level_scatter.png?t=' + Date.now();
        document.getElementById('plot-inv').src = '/results/inventory_tracking.png?t=' + Date.now();
      } catch (e) {}
    }
    loadEvaluation();
  </script>
</body>
</html>
""".replace("__MAX_ORDER__", str(int(MAX_ORDER_QTY)))


@app.get("/", response_class=HTMLResponse)
async def index():
    return DASHBOARD_HTML


@app.get("/api/recommend")
async def api_recommend(
    on_hand: float,
    backlog: float = 0.0,
    pipeline: str = "0,0,0",
    period: int = 0,
    seed: int = 42,
):
    pipe = [float(x) for x in pipeline.split(",")]
    while len(pipe) < LEAD_TIME:
        pipe.append(0.0)
    return recommend_order(on_hand=on_hand, pipeline=pipe[:LEAD_TIME], backlog=backlog, period=period, seed=seed)


@app.get("/api/evaluation")
async def api_evaluation():
    path = RESULTS_DIR / "evaluation_results.json"
    if not path.exists():
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Run evaluation first")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/results/{filename}")
async def serve_plot(filename: str):
    path = RESULTS_DIR / filename
    if path.exists():
        return FileResponse(path)
    from fastapi import HTTPException
    raise HTTPException(status_code=404)


def run_dashboard(host: str = "127.0.0.1", port: int = 8000) -> None:
    print(f"Dashboard → http://{host}:{port}")
    uvicorn.run(app, host=host, port=port)
