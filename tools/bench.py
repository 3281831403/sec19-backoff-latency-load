"""Benchmark the current backoff schedules at two sizes.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from backoffgrid import deserialize, fit, score, serialize  # noqa: E402

QUALITY_MIN = 0.88
SIZE_MAX = 128
CLASSES = ("timeout", "throttle", "5xx", "dns", "conn", "quota")
ATTEMPTS = 5
CAP_MS = 30000


def make_workload(scale):
    classes = CLASSES[:3] if scale == "small" else CLASSES
    rng = random.Random(20261119)
    params = {}
    samples = []
    for index, name in enumerate(classes):
        if scale == "small":
            base, multiplier = 120, 2.0
        else:
            base = 40 + (index * 37) % 360
            multiplier = 1.3 + ((index * 7) % 17) / 10.0
        params[name] = (base, multiplier)
        for attempt in range(1, ATTEMPTS + 1):
            exact = base * (multiplier ** (attempt - 1))
            for _ in range(8):
                jitter = 1.0 + rng.uniform(-0.03, 0.03)
                samples.append({"cls": name, "attempt": attempt, "delay": min(CAP_MS, int(round(exact * jitter)))})
    queries = []
    truth = []
    for name in classes:
        base, multiplier = params[name]
        for attempt in range(1, ATTEMPTS + 1):
            queries.append({"cls": name, "attempt": attempt})
            truth.append(min(CAP_MS, int(round(base * (multiplier ** (attempt - 1))))))
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    errors = []
    for pred, real in zip(preds, truth):
        if real <= 0:
            continue
        pred = int(pred)
        if pred < real:
            error = (real - pred) / float(real)
        else:
            error = 0.5 * (pred - real) / float(real)
        errors.append(min(1.0, error))
    return max(0.0, 1.0 - sum(errors) / len(errors))


def main(argv=None):
    parser = argparse.ArgumentParser(description="backoff schedule benchmark")
    parser.add_argument("--scale", choices=("small", "large"), default="small")
    args = parser.parse_args(argv)
    workload = make_workload(args.scale)
    model = fit(workload["samples"])
    data = serialize(model)
    preds = score(deserialize(data), workload["queries"])
    quality = quality_of(preds, workload["truth"])
    verdict = "PASS" if quality >= QUALITY_MIN and len(data) <= SIZE_MAX else "FAIL"
    print(
        "scale=%s classes=%d queries=%d quality=%.4f (min %.2f) size=%d (max %d) result=%s"
        % (
            args.scale,
            len({row["cls"] for row in workload["samples"]}),
            len(workload["queries"]),
            quality,
            QUALITY_MIN,
            len(data),
            SIZE_MAX,
            verdict,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())