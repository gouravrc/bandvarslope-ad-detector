"""Real CPU metric generator.

Polls psutil.cpu_percent every 5 seconds and POSTs to the detector API.
Prints alert details when the detector fires.

Run:
    python3 -m simulator.generator

Then trigger a spike test manually in a separate terminal:
    python3 -m simulator.breaking_point   <- band channel (level shift)
    python3 -m simulator.strobe_load      <- var channel  (volatility burst)
    python3 -m simulator.ramp_load        <- slope channel (gradual ramp)
"""
import time
from datetime import datetime, timezone

import psutil
import requests

API_URL          = "http://localhost:8000"
POLL_INTERVAL_S  = 5


# ── Alert poller ──────────────────────────────────────────────────────

def poll_and_print_new_alerts(seen_count: int) -> int:
    try:
        data = requests.get(f"{API_URL}/alerts", timeout=5).json()
        alerts = data.get("alerts", [])
        for alert in alerts[seen_count:]:
            print(f"\n{'='*60}")
            print(f"[ALERT] ts={alert['timestamp']}  cpu={alert['value']}%  score={alert['causal_score']}")
            rca = alert.get("rca", {})
            if rca:
                print(f"  Type      : {rca.get('type', 'N/A')}")
                print(f"  Severity  : {rca.get('severity_ratio', 'N/A')}")
                print(f"  Explanation: {rca.get('explanation', 'N/A')}")
            print("="*60)
        return len(alerts)
    except Exception:
        return seen_count


# ── Main loop ─────────────────────────────────────────────────────────

def run() -> None:
    print("Anomaly Detector — CPU Monitor")
    print(f"  API: {API_URL}")
    print(f"  Poll interval: {POLL_INTERVAL_S}s")
    print(f"  Run spike tests manually in a separate terminal when fitted=True\n")

    alert_count = 0

    while True:
        # 1. Collect real CPU metric
        cpu = psutil.cpu_percent(interval=1)
        ts = datetime.now(timezone.utc).isoformat()

        # 2. POST to detector
        try:
            resp = requests.post(
                f"{API_URL}/ingest",
                json={"timestamp": ts, "value": cpu},
                timeout=5,
            )
            body = resp.json()
            if body.get("alert"):
                alert_count = poll_and_print_new_alerts(alert_count)
        except Exception as e:
            print(f"[WARN] ingest failed: {e}")

        # 3. Print status
        try:
            status = requests.get(f"{API_URL}/status", timeout=2).json()
            pct    = status.get("warmup_pct", 0)
            fitted = status.get("fitted", False)
            total  = status.get("total_rows_seen", 0)
            print(f"\r  rows={total:>4}  warm-up={pct:>5.1f}%  fitted={fitted}  alerts={alert_count}",
                  end="", flush=True)
            if fitted:
                print(f"\r  rows={total:>4}  warm-up=100.0%  fitted=True   alerts={alert_count}  "
                      f"[ready — run spike test in Terminal 4]",
                      end="", flush=True)
        except Exception:
            pass

        # 4. Poll for new alerts
        alert_count = poll_and_print_new_alerts(alert_count)

        # 5. Wait remainder of interval (psutil already blocked 1s)
        time.sleep(POLL_INTERVAL_S - 1)


if __name__ == "__main__":
    run()
