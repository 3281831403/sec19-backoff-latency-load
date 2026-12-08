"""Backoff schedule planner for retried calls.

The client keeps one compact schedule per class family, so the download stays a
fixed size however many error classes the backend reports.
"""

from __future__ import annotations

import hashlib

HEADER = "BG1\n"
CAP_MS = 30000
FAMILIES = 3


def _family(name):
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return int.from_bytes(digest[0:8], "big") % FAMILIES


def _median(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _curve(rows):
    by_attempt = {}
    for row in rows:
        by_attempt.setdefault(max(1, int(row["attempt"])), []).append(int(row["delay"]))
    first = by_attempt.get(1) or by_attempt[min(by_attempt)]
    base = int(round(_median(first)))
    ratios = []
    for attempt, delays in by_attempt.items():
        if attempt > 1 and (attempt - 1) in by_attempt:
            previous = _median(by_attempt[attempt - 1])
            if previous > 0:
                ratios.append(_median(delays) / previous)
    multiplier = int(round(10 * _median(ratios))) if ratios else 20
    return max(1, base), max(10, min(40, multiplier))


def fit(samples):
    """Average the observed curves inside each class family."""
    grouped = {}
    for row in samples:
        grouped.setdefault(str(row["cls"]), []).append(row)
    banks = {}
    for name, rows in grouped.items():
        base, multiplier = _curve(rows)
        banks.setdefault(_family(name), []).append((base, multiplier))
    table = {}
    for family, curves in banks.items():
        base = int(round(sum(item[0] for item in curves) / float(len(curves))))
        multiplier = int(round(sum(item[1] for item in curves) / float(len(curves))))
        table[family] = {"base": max(1, base), "multiplier": max(10, min(40, multiplier))}
    return {"table": table}


def score(model, queries):
    """Return the delay the family schedule prescribes for each attempt."""
    table = model["table"]
    answers = []
    for row in queries:
        entry = table.get(_family(str(row["cls"])))
        attempt = max(1, int(row["attempt"]))
        if entry is None:
            answers.append(min(CAP_MS, 150 * (2 ** (attempt - 1))))
            continue
        answers.append(min(CAP_MS, int(round(entry["base"] * ((entry["multiplier"] / 10.0) ** (attempt - 1))))))
    return answers


def serialize(model):
    """Encode one schedule per family; the length is the memory cost."""
    lines = ["%d:%d:%d" % (family, entry["base"], entry["multiplier"]) for family, entry in sorted(model["table"].items())]
    return (HEADER + "\n".join(lines)).encode("ascii")


def deserialize(data):
    """Rebuild the schedules from the serialized bytes."""
    text = data.decode("ascii")
    lines = text.splitlines()
    if not lines or lines[0] != "BG1":
        raise ValueError("bad magic")
    table = {}
    for line in lines[1:]:
        if not line:
            continue
        family, base, multiplier = line.split(":")
        table[int(family)] = {"base": int(base), "multiplier": int(multiplier)}
    return {"table": table}