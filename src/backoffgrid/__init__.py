"""Backoff schedule planner for retried calls.

Each observed error class keeps its own compact growth curve, so classes whose
retry delays differ by several times no longer share one averaged schedule:
short classes are not dragged out and long classes are not hurried along.

Every class curve has the same geometric shape (a base delay and a per-attempt
multiplier); only the starting point and the multiplier change.  The serialized
table stores one fixed-width record per class, so the download and resident
footprint stay bounded as the backend adds error classes.
"""

from __future__ import annotations

import hashlib

MAGIC = b"BG2"
CAP_MS = 30000
# Record layout: 3-byte class fingerprint, 2-byte base (u16), 1-byte multiplier
# in tenths (10 == 1.0x, 40 == 4.0x).  (128 - len(MAGIC)) // 6 == 20 classes.
RECORD = 6
FP_BYTES = 3
MULT_UNIT = 10
MULT_MIN = 10
MULT_MAX = 40
BASE_MAX = 0xFFFF


def _fingerprint(name):
    """Stable, fixed-width identity for a class name (any unicode is fine)."""
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return int.from_bytes(digest[:FP_BYTES], "big")


def _median(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _curve(rows):
    """Fit one geometric curve: median first-attempt delay and median step ratio."""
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
    multiplier = int(round(MULT_UNIT * _median(ratios))) if ratios else 2 * MULT_UNIT
    return max(1, base), max(MULT_MIN, min(MULT_MAX, multiplier))


def fit(samples):
    """Fit one base/multiplier curve per observed error class."""
    grouped = {}
    for row in samples:
        grouped.setdefault(str(row["cls"]), []).append(row)
    table = {}
    for name in sorted(grouped):
        fingerprint = _fingerprint(name)
        if fingerprint in table:
            # Deterministic sha256 makes this reachable only at table sizes far
            # beyond the 128-byte capacity; fail loudly instead of silently
            # merging two class curves.
            raise ValueError("class fingerprint collision")
        base, multiplier = _curve(grouped[name])
        table[fingerprint] = {"base": base, "multiplier": multiplier}
    return {"table": table}


def score(model, queries):
    """Return the delay the class schedule prescribes for each attempt."""
    table = model["table"]
    answers = []
    for row in queries:
        entry = table.get(_fingerprint(str(row["cls"])))
        attempt = max(1, int(row["attempt"]))
        if entry is None:
            answers.append(min(CAP_MS, 150 * (2 ** (attempt - 1))))
            continue
        answers.append(
            min(
                CAP_MS,
                int(round(entry["base"] * ((entry["multiplier"] / float(MULT_UNIT)) ** (attempt - 1)))),
            )
        )
    return answers


def serialize(model):
    """Encode one fixed-width record per class; the length is the memory cost."""
    buf = bytearray(MAGIC)
    for fingerprint in sorted(model["table"]):
        entry = model["table"][fingerprint]
        base = max(1, min(BASE_MAX, int(entry["base"])))
        multiplier = max(MULT_MIN, min(MULT_MAX, int(entry["multiplier"])))
        buf += fingerprint.to_bytes(FP_BYTES, "big")
        buf += base.to_bytes(2, "big")
        buf += bytes((multiplier,))
    return bytes(buf)


def deserialize(data):
    """Rebuild the schedules from the serialized bytes."""
    if not data.startswith(MAGIC):
        raise ValueError("bad magic")
    body = data[len(MAGIC):]
    if len(body) % RECORD:
        raise ValueError("truncated record")
    table = {}
    for offset in range(0, len(body), RECORD):
        record = body[offset:offset + RECORD]
        fingerprint = int.from_bytes(record[0:FP_BYTES], "big")
        base = int.from_bytes(record[FP_BYTES:FP_BYTES + 2], "big")
        multiplier = record[FP_BYTES + 2]
        if fingerprint in table:
            raise ValueError("duplicate class record")
        table[fingerprint] = {"base": max(1, base), "multiplier": multiplier}
    return {"table": table}
