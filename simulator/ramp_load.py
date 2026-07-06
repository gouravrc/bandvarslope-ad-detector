"""
ramp_load.py — SLOPE channel simulation test

Linearly ramps concurrent HTTP users from 5 to 300 over ~4 minutes,
creating a smooth and sustained CPU climb. Designed to trigger the slope
channel of the anomaly detector (sustained rate of change above normal).

Run AFTER the detector is fitted (Terminal 3 shows fitted=True):
    python3 -m simulator.ramp_load

Target app must be running on port 8001:
    uvicorn simulator.app:app --port 8001
"""

import asyncio
import time
from datetime import datetime, timezone

import httpx
from rich.console import Console
from rich.progress import Progress, BarColumn, TextColumn, TimeElapsedColumn

TARGET_URL       = "http://localhost:8001"
START_USERS      = 5        # starting concurrency
END_USERS        = 300      # ending concurrency
STEP_SIZE        = 5        # users added per step
STEP_INTERVAL    = 10       # seconds between each step
REQUESTS_PER_STEP = 500     # requests per concurrency step

console = Console()


async def fire_step(concurrency: int, n_requests: int) -> dict:
    """Fire n_requests at given concurrency."""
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

    avg = round(sum(latencies) / max(len(latencies), 1), 1)
    return {"errors": errors, "avg_ms": avg}


async def main():
    steps = list(range(START_USERS, END_USERS + 1, STEP_SIZE))
    total_duration = len(steps) * STEP_INTERVAL

    console.rule("[bold cyan]SLOPE Channel Test - Gradual Ramp[/bold cyan]")
    console.print(f"  Target   : [cyan]{TARGET_URL}[/cyan]")
    console.print(f"  Ramp     : {START_USERS} -> {END_USERS} users "
                  f"(+{STEP_SIZE} every {STEP_INTERVAL}s)")
    console.print(f"  Steps    : {len(steps)}  |  "
                  f"Duration : ~{total_duration // 60}m {total_duration % 60}s")
    console.print(f"  Purpose  : Trigger [bold]slope[/bold] channel via sustained CPU climb\n")
    console.print("  [yellow]Make sure detector is fitted before running.[/yellow]\n")

    for i, users in enumerate(steps, 1):
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        bar = "#" * int(users / END_USERS * 30)
        pad = "." * (30 - len(bar))
        console.print(
            f"  [{ts}] users={users:>3}  [{bar}{pad}]  "
            f"step {i}/{len(steps)}",
            end=" "
        )
        result = await fire_step(users, REQUESTS_PER_STEP)
        console.print(f"errors={result['errors']} avg={result['avg_ms']}ms")

        if i < len(steps):
            time.sleep(STEP_INTERVAL)

    console.print("\n[bold green]Ramp complete.[/bold green] "
                  "Check Terminal 3 for [ALERT] with type RAMP_UP or RAMP.")


if __name__ == "__main__":
    asyncio.run(main())
