"""Public multi-objective checks for the backoff schedule planner.

Every check asserts the delay quality and the serialized schedule size in the
same run.  Recording every observed delay is exact but far too large; a single
growth curve for all classes fits easily but either retries too early into a
busy service or waits far longer than the class needs.  Quality punishes short
waits twice as hard as long waits, which is the latency and load trade.
"""

from __future__ import annotations

import random

from backoffgrid import deserialize, fit, score, serialize

QUALITY_MIN = 0.88
SIZE_MAX = 128
CLASSES = ("timeout", "throttle", "5xx", "dns", "conn", "quota")
ATTEMPTS = 5
CAP_MS = 30000


def make_workload(seed, per_cell=8, noise=0.03):
    """Deterministic delays from a hidden base and multiplier per class."""
    rng = random.Random(seed)
    params = {}
    samples = []
    for index, name in enumerate(CLASSES):
        base = 40 + (index * 37 + seed * 11) % 360
        multiplier = 1.3 + ((index * 7 + seed) % 17) / 10.0
        params[name] = (base, multiplier)
        for attempt in range(1, ATTEMPTS + 1):
            exact = base * (multiplier ** (attempt - 1))
            for _ in range(per_cell):
                jitter = 1.0 + rng.uniform(-noise, noise)
                samples.append(
                    {"cls": name, "attempt": attempt, "delay": min(CAP_MS, int(round(exact * jitter)))}
                )
    queries = []
    truth = []
    for name in CLASSES:
        base, multiplier = params[name]
        for attempt in range(1, ATTEMPTS + 1):
            queries.append({"cls": name, "attempt": attempt})
            truth.append(min(CAP_MS, int(round(base * (multiplier ** (attempt - 1))))))
    return {"samples": samples, "queries": queries, "truth": truth, "params": params}


def quality_of(preds, truth):
    """One minus the mean delay error, with short waits weighted double."""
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


def build(seed, per_cell=8, noise=0.03):
    workload = make_workload(seed, per_cell, noise)
    model = fit(workload["samples"])
    data = serialize(model)
    preds = score(deserialize(data), workload["queries"])
    assert isinstance(preds, list) and len(preds) == len(workload["queries"])
    assert all(isinstance(value, int) and 0 < value <= 30000 for value in preds)
    assert score(deserialize(data), workload["queries"]) == preds
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, per_cell=8, noise=0.03):
    quality, size = build(seed, per_cell, noise)
    assert quality >= QUALITY_MIN, "quality %.4f below %.2f" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %d above %d" % (size, SIZE_MAX)
    return quality, size


CASES = {
    "baseline": {"seed": 61},
    "noisy": {"seed": 62, "noise": 0.06},
    "many_samples": {"seed": 63, "per_cell": 16},
    "few_samples": {"seed": 64, "per_cell": 4},
    "clean": {"seed": 65, "noise": 0.01},
}


def test_baseline_schedule():
    assert_balanced(**CASES["baseline"])


def test_noisy_delays():
    assert_balanced(**CASES["noisy"])


def test_many_samples():
    assert_balanced(**CASES["many_samples"])


def test_few_samples():
    assert_balanced(**CASES["few_samples"])


def test_clean_delays():
    assert_balanced(**CASES["clean"])