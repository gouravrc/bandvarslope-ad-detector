"""
Sample FastAPI app — the target for load testing.
Run with: uvicorn app:app --host 0.0.0.0 --port 8001
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import time
import random

app = FastAPI(title="Load Test Target API")


# ── Models ────────────────────────────────────────────────────────────────────

class ItemRequest(BaseModel):
    name: str
    price: float
    in_stock: Optional[bool] = True

class UserRequest(BaseModel):
    username: str
    email: str


# ── GET endpoints ─────────────────────────────────────────────────────────────

@app.get("/health")
def health_check():
    return {"status": "ok", "timestamp": time.time()}


@app.get("/items")
def list_items():
    """Lightweight list endpoint."""
    items = [{"id": i, "name": f"Item {i}", "price": round(random.uniform(1, 500), 2)}
             for i in range(1, 11)]
    return {"items": items, "total": len(items)}


@app.get("/items/{item_id}")
def get_item(item_id: int):
    """Single item lookup — simulates a DB read."""
    if item_id < 1 or item_id > 1000:
        raise HTTPException(status_code=404, detail="Item not found")
    time.sleep(random.uniform(0.001, 0.005))   # tiny simulated DB latency
    return {"id": item_id, "name": f"Item {item_id}", "price": round(random.uniform(1, 500), 2)}


@app.get("/users/{user_id}")
def get_user(user_id: int):
    """User profile lookup."""
    if user_id < 1:
        raise HTTPException(status_code=404, detail="User not found")
    return {"id": user_id, "username": f"user_{user_id}", "active": True}


# ── POST endpoints ────────────────────────────────────────────────────────────

@app.post("/items", status_code=201)
def create_item(item: ItemRequest):
    """Create an item — simulates a DB write."""
    time.sleep(random.uniform(0.002, 0.010))   # writes are slower
    return {"id": random.randint(1001, 9999), **item.model_dump()}


@app.post("/users", status_code=201)
def create_user(user: UserRequest):
    """Register a user."""
    if not user.email or "@" not in user.email:
        raise HTTPException(status_code=422, detail="Invalid email")
    return {"id": random.randint(1, 9999), **user.model_dump(), "created": True}


@app.post("/orders")
def create_order(payload: dict):
    """Heavier endpoint — multiple simulated operations."""
    time.sleep(random.uniform(0.005, 0.020))
    return {"order_id": random.randint(10000, 99999), "status": "confirmed"}
