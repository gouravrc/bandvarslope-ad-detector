"""FastAPI wrapper around StreamingDetector.

Endpoints:
  POST /ingest   {timestamp?: str, value: float}  -> {accepted, alert|null}
  GET  /alerts                                     -> {total, alerts}
  GET  /status                                     -> warm-up progress + fitted flag
"""
from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from simulator.streaming import StreamingDetector

app = FastAPI(title="Anomaly Detector API", version="1.0")
detector = StreamingDetector()


class MetricPoint(BaseModel):
    timestamp: str | None = None
    value: float


@app.post("/ingest")
def ingest(point: MetricPoint):
    ts = point.timestamp or datetime.now(timezone.utc).isoformat()
    alert = detector.ingest(ts, point.value)
    return {"accepted": True, "alert": alert}


@app.get("/alerts")
def get_alerts():
    return {"total": len(detector.alerts), "alerts": detector.alerts}


@app.get("/status")
def get_status():
    return detector.status


@app.get("/metrics")
def get_metrics():
    return detector.metrics


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Anomaly Detector — Live Dashboard</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
  <style>
    body { font-family: sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }
    h1   { font-size: 1.25rem; font-weight: 600; margin-bottom: 4px; }
    #status-bar { display: flex; gap: 24px; font-size: 0.85rem; color: #94a3b8; margin-bottom: 20px; }
    .badge { padding: 2px 10px; border-radius: 999px; font-weight: 600; font-size: 0.75rem; }
    .badge-ok   { background: #166534; color: #bbf7d0; }
    .badge-wait { background: #713f12; color: #fef08a; }
    .badge-alert{ background: #7f1d1d; color: #fecaca; }
    #chart-wrap { background: #1e293b; border-radius: 12px; padding: 20px; }
    canvas { max-height: 380px; }
    #alert-log { margin-top: 20px; background: #1e293b; border-radius: 12px; padding: 16px; }
    #alert-log h2 { font-size: 0.9rem; color: #94a3b8; margin: 0 0 10px; }
    .alert-row { font-size: 0.8rem; padding: 6px 0; border-bottom: 1px solid #334155; }
    .alert-row:last-child { border-bottom: none; }
    .no-alerts { color: #475569; font-size: 0.8rem; }
  </style>
</head>
<body>
  <h1>Anomaly Detector — Live CPU Monitor</h1>
  <div id="status-bar">
    <span>Rows collected: <strong id="rows">0</strong></span>
    <span>Warm-up: <strong id="warmup">0%</strong></span>
    <span id="fitted-badge"><span class="badge badge-wait">Warming up</span></span>
    <span>Alerts fired: <strong id="alert-count">0</strong></span>
  </div>
  <div id="chart-wrap">
    <canvas id="cpuChart"></canvas>
  </div>
  <div id="alert-log">
    <h2>Fired Alerts</h2>
    <div id="alert-list"><span class="no-alerts">None yet — waiting for warm-up and spike.</span></div>
  </div>

  <script>
    const ctx = document.getElementById('cpuChart').getContext('2d');
    const chart = new Chart(ctx, {
      type: 'line',
      data: {
        labels: [],
        datasets: [
          {
            label: 'CPU %',
            data: [],
            borderColor: '#3b82f6',
            backgroundColor: 'rgba(59,130,246,0.08)',
            fill: true,
            tension: 0.3,
            pointRadius: 0,
            borderWidth: 2,
          },
          {
            label: 'Alert',
            data: [],
            borderColor: '#ef4444',
            backgroundColor: '#ef4444',
            pointRadius: 7,
            pointHoverRadius: 9,
            pointStyle: 'circle',
            showLine: false,
          }
        ]
      },
      options: {
        animation: false,
        responsive: true,
        interaction: { mode: 'index', intersect: false },
        plugins: {
          legend: { labels: { color: '#94a3b8' } },
          tooltip: {
            callbacks: {
              label: ctx => ctx.dataset.label + ': ' + (ctx.parsed.y !== null ? ctx.parsed.y.toFixed(1) + '%' : 'alert')
            }
          }
        },
        scales: {
          x: {
            ticks: { color: '#64748b', maxTicksLimit: 10, maxRotation: 0 },
            grid:  { color: '#1e293b' }
          },
          y: {
            min: 0,
            suggestedMax: 100,
            title: { display: true, text: 'CPU %', color: '#94a3b8' },
            ticks: { color: '#64748b', callback: v => v + '%' },
            grid:  { color: '#334155' }
          }
        }
      }
    });

    let knownAlerts = 0;

    async function refresh() {
      try {
        const [mRes, sRes, aRes] = await Promise.all([
          fetch('/metrics'), fetch('/status'), fetch('/alerts')
        ]);
        const metrics = await mRes.json();
        const status  = await sRes.json();
        const aData   = await aRes.json();

        // --- update status bar ---
        document.getElementById('rows').textContent    = status.total_rows_seen;
        document.getElementById('warmup').textContent  = status.warmup_pct + '%';
        document.getElementById('alert-count').textContent = status.total_alerts;

        const badge = document.getElementById('fitted-badge');
        if (status.fitted) {
          badge.innerHTML = '<span class="badge badge-ok">Fitted ✓</span>';
        }
        if (status.total_alerts > 0) {
          badge.innerHTML = '<span class="badge badge-alert">ALERT FIRED</span>';
        }

        // --- update chart ---
        const labels   = metrics.map(m => m.timestamp.substring(11, 19));
        const values   = metrics.map(m => m.value);
        const alertTs  = new Set(aData.alerts.map(a => a.timestamp.substring(11, 19)));
        const alertPts = metrics.map(m =>
          alertTs.has(m.timestamp.substring(11, 19)) ? m.value : null
        );

        chart.data.labels              = labels;
        chart.data.datasets[0].data    = values;
        chart.data.datasets[1].data    = alertPts;
        chart.update('none');

        // --- update alert log ---
        if (aData.alerts.length > knownAlerts) {
          knownAlerts = aData.alerts.length;
          const log = document.getElementById('alert-list');
          log.innerHTML = aData.alerts.slice().reverse().map(a => {
            const rca = a.rca || {};
            return '<div class="alert-row">' +
              '<strong style="color:#f87171">' + (rca.type || 'ALERT') + '</strong> ' +
              a.timestamp.substring(11, 19) + ' — ' +
              'CPU ' + a.value + '% — ' +
              'score ' + a.causal_score + '<br>' +
              '<span style="color:#94a3b8">' + (rca.explanation || '') + '</span>' +
            '</div>';
          }).join('');
        }

      } catch (e) {
        console.warn('refresh error', e);
      }
    }

    refresh();
    setInterval(refresh, 5000);
  </script>
</body>
</html>"""
