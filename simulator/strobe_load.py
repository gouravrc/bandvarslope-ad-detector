"""
strobe_load.py — VAR channel simulation test

Alternates between heavy HTTP load and idle in short cycles to generate
high CPU variance (rolling volatility). Designed to trigger the var channel
of the anomaly detector.

Run AFTER the detector is fitted (Terminal 3 shows fitted=True):
    python3 -m simulator.strobe_load

Target app must be running on port 8001:
    uvicorn simulator.app:app --port 8001
"""

import asyncio
import time
from datetime import datetime, timezone

import httpx
from rich.console import Console

TARGET_URL      = "http://localhost:8001"
BURST_USERS     = 200       # concurrent users during load burst
BURST_DURATION  = 20        # seconds of heavy load per cycle
IDLE_DURATION   = 15        # seconds of complete idle per cycle
CYCLES          = 5         # number of on/off cycles (~3 minutes total)
REQUESTS_PER_BURST = 10000   # requests to fire per burst phase

console = Console()


async def fire_burst(concurrency: int, n_requests: int) -> dict:
    """Fire n_requests with given concurrency against the target app."""
    semaphore = asyncio.Semaphore(concurrency)
    errors = 0
    latencies = []

    async def one(client):
        nonlocal errors
        async with semaphore:
            try:
                t0 = time.perf_counter()
                await client.get(f"{TARGET_URL}/items", timeout=5.0)
                latencies.append((time.perf_counter() - t0) * 1000)
            except Exception:
                errors += 1

    limits = httpx.Limits(max_connections=concurrency + 50,
                           max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(limits=limits) as client:
        await asyncio.gather(*[one(client) for _ in range(n_requests)])

    return {
        "requests": n_requests,
        "errors": errors,
        "avg_ms": round(sum(latencies) / max(len(latencies), 1), 1),
    }


async def main():
    console.rule("[bold cyan]VAR Channel Test — Strobe Load[/bold cyan]")
    console.print(f"  Target  : [cyan]{TARGET_URL}[/cyan]")
    console.print(f"  Pattern : {BURST_DURATION}s burst ({BURST_USERS} users) -> "
                  f"{IDLE_DURATION}s idle x {CYCLES} cycles")
    console.print(f"  Purpose : Trigger [bold]var[/bold] channel via rolling variance spike\n")
    console.print("  [yellow]Make sure detector is fitted before running.[/yellow]\n")

    for cycle in range(1, CYCLES + 1):
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        console.print(f"  Cycle {cycle}/{CYCLES} [{ts}] - [red]BURST[/red] "
                      f"({BURST_USERS} users, {BURST_DURATION}s)...", end=" ")
        result = await fire_burst(BURST_USERS, REQUESTS_PER_BURST)
        console.print(f"done. errors={result['errors']} avg={result['avg_ms']}ms")

        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        console.print(f"  Cycle {cycle}/{CYCLES} [{ts}] - [green]IDLE[/green] "
                      f"({IDLE_DURATION}s)...", end=" ")
        time.sleep(IDLE_DURATION)
        console.print("done.")

    console.print("\n[bold green]Strobe complete.[/bold green] "
                  "Check Terminal 3 for [ALERT] with type VOLATILITY_BURST.")


if __name__ == "__main__":
    asyncio.run(main())
