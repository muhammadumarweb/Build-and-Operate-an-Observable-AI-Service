"""Simulate production traffic against the service (150 requests in 3 phases).

    python -m monitoring.simulate                           # in-process (no server needed)
    python -m monitoring.simulate --base-url http://127.0.0.1:8000   # against a running server

Phases
  1. normal    (60 req): realistic traffic incl. ~10% invalid requests -> healthy
  2. incident  (30 req): fault injection (+250 ms latency, 20% 500 errors) -> latency/error alerts
  3. drift     (60 req): Roman-Urdu, new-product and long multi-issue messages -> input drift alert

Chaos (phase 2) can only be injected in-process. Against a live server, start it with
CHAOS_LATENCY_MS / CHAOS_ERROR_RATE env vars instead.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

from app.settings import ROOT
from pipeline.common import write_json
from pipeline.evaluate import load_golden
from pipeline.generate_data import generate

LOG_PATH = ROOT / "logs" / "simulation.jsonl"
SEED = 2026

INVALID_PAYLOADS: list[Any] = [
    {"text": ""},
    {"text": "   "},
    {"text": "12345 !!!"},
    {"text": "x" * 2500},
    {"message": "wrong field name"},
    {"text": 42},
    {"text": "valid text", "extra": "not allowed"},
]

ROMAN_URDU = [
    "mera order abhi tak nahi aya", "mujhe apna password yaad nahi aa raha", "app bar bar band ho jati hai",
    "mere card se do dafa paise kat gaye hain", "mujhe subscription khatam karwani hai", "parcel ghalat pate par chala gaya",
    "login nahi ho raha bhai kya masla hai", "bill zyada aya hai is mahine", "delivery kab tak hogi lahore mein",
    "account band karna hai mujhe",
]
NEW_DOMAIN = [
    "can I pay with bitcoin or another crypto wallet", "does your API support webhooks for my shopify integration",
    "your chatbot gave me the wrong answer about loyalty points", "how do I export my data to a CSV for GDPR",
    "is there a student discount voucher for the summer sale", "the smart watch companion pairing via bluetooth fails",
    "I want to become a reseller partner in my region", "where can I download the tax certificate for my company",
]
LONG_PREFIX = [
    "Dear support team, I have been a loyal customer for many years and I am writing because over the past few weeks",
    "Hello, this is my third email about this issue and honestly nobody has replied yet, so let me explain again that",
    "To whom it may concern, following our telephone conversation yesterday with your colleague, I would like to confirm that",
]


def normal_texts(rng: random.Random, n: int) -> list[str]:
    pool = [t for t, _ in generate(seed=SEED, per_class=40)] + [c["text"] for c in load_golden()]
    return [rng.choice(pool) for _ in range(n)]


def drifted_texts(rng: random.Random, n: int) -> list[str]:
    out = []
    for _ in range(n):
        kind = rng.random()
        if kind < 0.4:
            out.append(rng.choice(ROMAN_URDU))
        elif kind < 0.7:
            out.append(rng.choice(NEW_DOMAIN))
        else:
            out.append(f"{rng.choice(LONG_PREFIX)} {rng.choice(NEW_DOMAIN + ROMAN_URDU)} and additionally {rng.choice(NEW_DOMAIN)}. Kind regards.")
    return out


def build_plan(seed: int = SEED) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    normal: list[Any] = [{"text": t} for t in normal_texts(rng, 54)] + INVALID_PAYLOADS[:6]
    rng.shuffle(normal)
    incident: list[Any] = [{"text": t} for t in normal_texts(rng, 30)]
    drift: list[Any] = [{"text": t} for t in drifted_texts(rng, 58)] + [INVALID_PAYLOADS[6], INVALID_PAYLOADS[0]]
    rng.shuffle(drift)
    return [
        {"phase": "normal", "chaos": None, "payloads": normal},
        {"phase": "incident", "chaos": {"latency_ms": 250, "error_rate": 0.2}, "payloads": incident},
        {"phase": "drift", "chaos": None, "payloads": drift},
    ]


def run(base_url: str | None = None, log_path: Path = LOG_PATH) -> dict[str, Any]:
    plan = build_plan()
    manifest: dict[str, Any] = {"log_path": log_path.name if base_url is None else "server-side log", "phases": []}

    if base_url is None:
        from fastapi.testclient import TestClient

        from app.main import create_app
        from app.observability import Chaos

        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("", encoding="utf-8")  # fresh log for a reproducible run
        app = create_app(log_path=log_path)
        client_ctx = TestClient(app)
    else:
        import httpx

        app, Chaos = None, None
        client_ctx = httpx.Client(base_url=base_url, timeout=10)

    with client_ctx as client:
        for phase in plan:
            if app is not None:
                chaos = phase["chaos"] or {}
                app.state.chaos = Chaos(latency_ms=chaos.get("latency_ms", 0), error_rate=chaos.get("error_rate", 0))
            ids, statuses = [], []
            for i, payload in enumerate(phase["payloads"]):
                rid = f"sim-{phase['phase']}-{i:03d}"
                r = client.post("/predict", json=payload, headers={"X-Request-ID": rid})
                ids.append(rid)
                statuses.append(r.status_code)
            counts = {str(s): statuses.count(s) for s in sorted(set(statuses))}
            manifest["phases"].append({"phase": phase["phase"], "chaos": phase["chaos"], "n_requests": len(ids), "status_counts": counts,
                                       "first_request_id": ids[0], "last_request_id": ids[-1]})
            print(f"phase {phase['phase']:<9} sent {len(ids):>3} requests  status counts: {counts}")
    write_json(log_path.with_name("simulation_manifest.json"), manifest)
    total = sum(p["n_requests"] for p in manifest["phases"])
    print(f"simulated {total} requests -> {manifest['log_path']}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default=None)
    args = parser.parse_args()
    run(args.base_url)


if __name__ == "__main__":
    main()
