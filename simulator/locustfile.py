"""
locustfile.py — DDoS / breaking-point load test for FastAPI
─────────────────────────────────────────────────────────────
Run (web UI):   locust -f locustfile.py --host=http://localhost:8000
Run (headless): locust -f locustfile.py --host=http://localhost:8000 \
                    --headless -u 500 -r 50 -t 60s \
                    --csv=results/run1
"""

import random
from locust import HttpUser, TaskSet, task, between, events
from locust.runners import MasterRunner, LocalRunner
import logging

log = logging.getLogger("locust.test")


# ── Payload factories ─────────────────────────────────────────────────────────

def random_item():
    names = ["Widget", "Gadget", "Doohickey", "Thingamajig", "Gizmo"]
    return {
        "name": f"{random.choice(names)}-{random.randint(1, 999)}",
        "price": round(random.uniform(0.99, 999.99), 2),
        "in_stock": random.choice([True, False]),
    }

def random_user():
    uid = random.randint(1, 99999)
    return {"username": f"user_{uid}", "email": f"user_{uid}@test.com"}

def random_order():
    return {
        "item_id": random.randint(1, 1000),
        "user_id": random.randint(1, 500),
        "quantity": random.randint(1, 10),
    }


# ── Task sets ──────────────────────────────────────────────────────────────────

class ReadHeavyTasks(TaskSet):
    """Simulates a read-heavy user (70% of traffic)."""

    @task(5)
    def list_items(self):
        self.client.get("/items", name="GET /items")

    @task(4)
    def get_item(self):
        item_id = random.randint(1, 1000)
        self.client.get(f"/items/{item_id}", name="GET /items/{id}")

    @task(3)
    def get_user(self):
        user_id = random.randint(1, 500)
        self.client.get(f"/users/{user_id}", name="GET /users/{id}")

    @task(1)
    def health_check(self):
        self.client.get("/health", name="GET /health")

    @task(1)
    def get_missing_item(self):
        """Intentionally hit a 404 to measure error path cost."""
        with self.client.get("/items/99999", name="GET /items/404", catch_response=True) as r:
            if r.status_code == 404:
                r.success()


class WriteHeavyTasks(TaskSet):
    """Simulates a write-heavy user (30% of traffic)."""

    @task(4)
    def create_item(self):
        self.client.post("/items", json=random_item(), name="POST /items")

    @task(3)
    def create_order(self):
        self.client.post("/orders", json=random_order(), name="POST /orders")

    @task(2)
    def create_user(self):
        self.client.post("/users", json=random_user(), name="POST /users")

    @task(1)
    def invalid_user(self):
        """Bad payload — measure validation overhead under load."""
        with self.client.post(
            "/users",
            json={"username": "bad", "email": "not-an-email"},
            name="POST /users (422)",
            catch_response=True,
        ) as r:
            if r.status_code == 422:
                r.success()


# ── User classes ───────────────────────────────────────────────────────────────

class ReadUser(HttpUser):
    """Represents read-heavy traffic (browsers, search bots, etc.)."""
    tasks = [ReadHeavyTasks]
    weight = 7                          # 70% of spawned users
    wait_time = between(0.05, 0.3)


class WriteUser(HttpUser):
    """Represents write-heavy traffic (mobile apps, webhooks, etc.)."""
    tasks = [WriteHeavyTasks]
    weight = 3                          # 30% of spawned users
    wait_time = between(0.1, 0.5)


# ── Event hooks ────────────────────────────────────────────────────────────────

@events.test_start.add_listener
def on_test_start(environment, **kwargs):
    log.info("═══ Load test started — hunting for the breaking point ═══")
    if isinstance(environment.runner, (MasterRunner, LocalRunner)):
        log.info("Tip: watch /health RPS and error rate together. Breaking point = "
                 "the concurrency level where error rate climbs above ~5% or "
                 "median latency doubles.")

@events.test_stop.add_listener
def on_test_stop(environment, **kwargs):
    stats = environment.stats.total
    log.info(
        f"\n{'═'*55}\n"
        f"  Total requests  : {stats.num_requests}\n"
        f"  Failures        : {stats.num_failures} "
        f"({100*stats.fail_ratio:.1f}%)\n"
        f"  Median latency  : {stats.median_response_time} ms\n"
        f"  95th pct        : {stats.get_response_time_percentile(0.95)} ms\n"
        f"  Peak RPS        : {stats.current_rps:.1f}\n"
        f"{'═'*55}"
    )
