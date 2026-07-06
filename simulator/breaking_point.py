"""
breaking_point.py — Automated breaking-point finder
────────────────────────────────────────────────────
Ramps concurrency in steps, records RPS / error rate / latency at each level,
prints a table, then tells you exactly where your API started to buckle.

Run:
    pip install locust httpx rich
    uvicorn app:app --host 0.0.0.0 --port 8001 &
    python breaking_point.py
"""

import asyncio
import time
import statistics
from dataclasses import dataclass, field
from typing import List
import httpx
from rich.console import Console
from rich.table import Table
from rich import box

# ── Config ────────────────────────────────────────────────────────────────────

BASE_URL         = "http://localhost:8001"
STEP_USERS       = [10, 25, 50, 100, 200, 350, 500, 750, 1000]
REQUESTS_PER_RUN = 5000
TIMEOUT_S        = 5.0
ERROR_THRESHOLD  = 0.05     # 5% errors = breaking point
LATENCY_SPIKE    = 2.0      # 2x baseline median = breaking point

ENDPOINTS = [
    ("GET",  "/items"),
    ("GET",  "/items/1"),
    ("GET",  "/users/1"),
    ("POST", "/items",  {"name": "Stress Item", "price": 9.99}),
    ("POST", "/orders", {"item_id": 1, "user_id": 1, "quantity": 2}),
]

console = Console()


@dataclass
class StepResult:
    users:       int
    rps:         float
    errors:      int
    total:       int
    error_rate:  float
    median_ms:   float
    p95_ms:      float
    p99_ms:      float
    latencies:   List[float] = field(default_factory=list, repr=False)


async def fire_request(client: httpx.AsyncClient, latencies: list, errors: list):
    method, path, *body = ENDPOINTS[hash(time.time()) % len(ENDPOINTS)]
    payload = body[0] if body else None
    try:
        t0 = time.perf_counter()
        if method == "GET":
            r = await client.get(BASE_URL + path, timeout=TIMEOUT_S)
        else:
            r = await client.post(BASE_URL + path, json=payload, timeout=TIMEOUT_S)
        latencies.append((time.perf_counter() - t0) * 1000)
        if r.status_code >= 500:
            errors.append(1)
    except Exception:
        errors.append(1)
        latencies.append(TIMEOUT_S * 1000)


async def run_step(concurrency: int) -> StepResult:
    latencies: list = []
    errors: list    = []
    semaphore        = asyncio.Semaphore(concurrency)

    async def bounded(client):
        async with semaphore:
            await fire_request(client, latencies, errors)

    limits = httpx.Limits(max_connections=concurrency + 50,
                           max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(limits=limits) as client:
        t0 = time.perf_counter()
        await asyncio.gather(*[bounded(client) for _ in range(REQUESTS_PER_RUN)])
        elapsed = time.perf_counter() - t0

    total      = len(latencies)
    err_count  = len(errors)
    rps        = total / elapsed if elapsed > 0 else 0
    err_rate   = err_count / max(total, 1)
    sorted_lat = sorted(latencies)
    median     = statistics.median(sorted_lat) if sorted_lat else 0
    p95        = sorted_lat[int(0.95 * len(sorted_lat))] if sorted_lat else 0
    p99        = sorted_lat[int(0.99 * len(sorted_lat))] if sorted_lat else 0

    return StepResult(concurrency, round(rps, 1), err_count, total,
                      round(err_rate * 100, 1), round(median, 1),
                      round(p95, 1), round(p99, 1), sorted_lat)


async def main():
    console.rule("[bold]Breaking Point Finder[/bold]")
    console.print(f"Target: [cyan]{BASE_URL}[/cyan]   "
                  f"Requests/step: [cyan]{REQUESTS_PER_RUN}[/cyan]\n")

    results: List[StepResult] = []
    baseline_median = None
    broke_at        = None

    for users in STEP_USERS:
        console.print(f"  -> Running with [bold]{users}[/bold] concurrent users...", end="")
        result = await run_step(users)
        results.append(result)

        if baseline_median is None:
            baseline_median = result.median_ms or 1

        is_broken = (result.error_rate > ERROR_THRESHOLD * 100 or
                     result.median_ms > baseline_median * LATENCY_SPIKE)

        status = "[red]! BROKE[/red]" if is_broken else "[green]v OK[/green]"
        console.print(f"  {status}  "
                      f"RPS={result.rps}  "
                      f"Errors={result.error_rate}%  "
                      f"p50={result.median_ms}ms")

        if is_broken and broke_at is None:
            broke_at = users
            console.print(f"\n[bold red]  !! Breaking point detected at {users} concurrent users — continuing to sustain load...[/bold red]\n")

    table = Table(box=box.ROUNDED, title="Load Test Summary", show_lines=True)
    table.add_column("Users",    justify="right", style="bold")
    table.add_column("RPS",      justify="right")
    table.add_column("Errors",   justify="right")
    table.add_column("Error %",  justify="right")
    table.add_column("p50 (ms)", justify="right")
    table.add_column("p95 (ms)", justify="right")
    table.add_column("p99 (ms)", justify="right")
    table.add_column("Status",   justify="center")

    for r in results:
        broken = (r.error_rate > ERROR_THRESHOLD * 100 or
                  (baseline_median and r.median_ms > baseline_median * LATENCY_SPIKE))
        row_style = "red" if broken else ""
        status    = "! BROKE" if broken else "v OK"
        table.add_row(
            str(r.users), str(r.rps),
            str(r.errors), f"{r.error_rate}%",
            str(r.median_ms), str(r.p95_ms), str(r.p99_ms),
            status, style=row_style
        )

    console.print(table)

    if broke_at:
        safe = STEP_USERS[STEP_USERS.index(broke_at) - 1] if STEP_USERS.index(broke_at) > 0 else 0
        console.print(f"\n[bold]Conclusion:[/bold]")
        console.print(f"  . Safe zone:      [green]{safe} concurrent users[/green]")
        console.print(f"  . Breaking point: [red]{broke_at} concurrent users[/red]")
        console.print(f"  . Consider: rate limiting, connection pooling, caching, or horizontal scaling.\n")
    else:
        console.print(f"\n[bold green]API held strong through all {STEP_USERS[-1]} users![/bold green]")
        console.print("Try increasing STEP_USERS or REQUESTS_PER_RUN for a more aggressive test.\n")


if __name__ == "__main__":
    asyncio.run(main())
