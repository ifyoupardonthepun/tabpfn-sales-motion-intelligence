"""One in-memory synthetic CSV per scoped conversation, single Uvicorn process."""
from dataclasses import dataclass, field
import math
import re
import secrets
from threading import Lock, Timer
import time
from fastapi import HTTPException

TTL = 1800
CAPACITY = 32


@dataclass
class Entry:
    ref: str
    data: bytes
    expires: float
    wall_expires: float
    timer: Timer
    forecasts: dict = field(default_factory=dict)
    finance_v6: dict = field(default_factory=dict)
    assumptions: dict = field(default_factory=dict)


class Sessions:
    def __init__(self, ttl=TTL, capacity=CAPACITY):
        self.ttl, self.capacity = ttl, capacity
        self.entries = {}
        self.lock = Lock()

    def _remove(self, scope):
        item = self.entries.pop(scope, None)
        if item:
            item.timer.cancel()

    def _expire(self, scope, ref):
        with self.lock:
            current = self.entries.get(scope)
            if current and current.ref == ref:
                self._remove(scope)

    def _purge(self):
        for scope, item in list(self.entries.items()):
            if time.monotonic() >= item.expires or time.time() >= item.wall_expires:
                self._remove(scope)

    def store(self, scope, data):
        with self.lock:
            self._purge()
            if scope not in self.entries and len(self.entries) >= self.capacity:
                raise HTTPException(429, "Dataset cache full. Try later.")
            ref = secrets.token_hex(16)
            timer = Timer(self.ttl, self._expire, args=(scope, ref))
            timer.daemon = True
            self._remove(scope)
            self.entries[scope] = Entry(
                ref, data, time.monotonic() + self.ttl, time.time() + self.ttl, timer
            )
            timer.start()
            return ref

    def active(self, scope):
        with self.lock:
            self._purge()
            item = self.entries.get(scope)
            if item is None:
                raise HTTPException(404, "No current dataset.")
            return item.ref

    def compare(self, scope, ref, body, amounts):
        import json
        from sales_report import financial

        if body.lstrip().startswith(b"{") and len(body) <= 8192:
            try:
                packet = json.loads(body)
            except (ValueError, RecursionError):
                raise HTTPException(422, "Invalid scenario request.") from None
            if isinstance(packet, dict) and "v6" in packet:
                from finance_v6 import calculate

                with self.lock:
                    self._purge()
                    item = self.entries.get(scope)
                    if not item or not secrets.compare_digest(item.ref, ref):
                        raise HTTPException(404, "Dataset replaced or expired.")
                    state, reply = calculate(
                        item.forecasts, amounts, item.finance_v6, packet
                    )
                    item.finance_v6 = state
                    return reply
        if len(body) > 1100:
            raise HTTPException(422, "Scenario too large.")
        try:
            change = json.loads(body)
        except (ValueError, RecursionError):
            raise HTTPException(422, "Invalid scenario request.") from None
        if (
            not isinstance(change, dict)
            or set(change) != {"reset", "use_csv", "inputs"}
            or type(change["reset"]) is not bool
            or type(change["use_csv"]) is not bool
            or not isinstance(change["inputs"], dict)
            or (change["use_csv"] and "deal_value_usd" in change["inputs"])
        ):
            raise HTTPException(422, "Please clarify scenario inputs.")
        with self.lock:
            self._purge()
            item = self.entries.get(scope)
            if not item or not secrets.compare_digest(item.ref, ref):
                raise HTTPException(404, "Dataset replaced or expired.")
            assumptions = {} if change["reset"] else item.assumptions.copy()
            if change["use_csv"]:
                assumptions.pop("deal_value_usd", None)
            # Replace each explicitly supplied field. Effects never accumulate.
            assumptions.update(change["inputs"])
            reply = financial(json.dumps(assumptions).encode(), item.forecasts, amounts)
            item.assumptions = reply["assumptions"].copy()
            return reply

    def results(self, scope, ref, result=None):
        with self.lock:
            self._purge()
            item = self.entries.get(scope)
            if item is None or not secrets.compare_digest(item.ref, ref):
                raise HTTPException(404, "Dataset expired or replaced.")
            if result is not None:
                item.forecasts[result["target"]] = result["predictions"]
            return dict(item.forecasts)

    def access(self, scope, ref, clear=False):
        with self.lock:
            self._purge()
            item = self.entries.get(scope)
            if item is None or not secrets.compare_digest(item.ref, ref):
                raise HTTPException(
                    404, "No matching active dataset in this conversation."
                )
            if clear:
                self._remove(scope)
                return None, 0
            return item.data, max(
                0,
                math.ceil(
                    min(
                        item.expires - time.monotonic(), item.wall_expires - time.time()
                    )
                ),
            )


cache = Sessions()


def process(body, mode, target, run):
    # One private control record precedes the CSV. Neither scope nor reference is in URLs.
    line, sep, payload = body.partition(b"\n")
    managed = line.startswith(b"ADVISOR2V2,")
    if managed:
        line = line.replace(b"ADVISOR2V2,", b"ADVISOR2V1,", 1)
    m = re.fullmatch(rb"ADVISOR2V1,([a-f0-9]{64}),([a-f0-9]{32}|-)", line)
    if not m or not sep:
        raise HTTPException(400, "Invalid session request.")
    scope, ref = (s.decode("ascii") for s in m.groups())
    if managed:
        if ref != "-":
            raise HTTPException(400, "Unexpected reference.")
        scope = "managed:" + scope
        if mode != "store":
            ref = cache.active(scope)
    if mode == "store":
        if ref != "-" or target or not 0 < len(payload) <= 130944:
            raise HTTPException(422, "Choose one CSV up to 130944 bytes.")
        result = run(payload, "inspect", "")
        ref = cache.store(scope, payload)
        if managed:
            return dict(result, session_managed=True, expires_in_seconds=cache.ttl)
        return dict(result, dataset_id=ref, expires_in_seconds=cache.ttl)
    if (
        (payload and mode != "finance")
        or ref == "-"
        or mode not in ("status", "reuse", "clear", "finance")
        or (mode != "reuse" and target)
    ):
        raise HTTPException(422, "Invalid dataset operation.")
    data, remaining = cache.access(scope, ref, mode == "clear")
    if mode == "clear":
        return {"cleared": True, "inference": False}
    if mode == "reuse" and not target:
        raise HTTPException(422, "Select an outcome.")
    from sales_report import financial, merge

    if mode == "finance":
        import csv, io

        saved = cache.results(scope, ref)
        reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""))
        columns = [c.strip() for c in next(reader)]
        amounts = {}
        if "amount_usd" in columns:
            idx = columns.index("amount_usd")
            amounts = {i: row[idx].strip() for i, row in enumerate(reader, 1)}
        if managed:
            return cache.compare(scope, ref, payload, amounts)
        return financial(payload, saved, amounts)
    result = run(data, "predict" if mode == "reuse" else "inspect", target)
    saved = cache.results(scope, ref, result if mode == "reuse" else None)
    if managed:
        return dict(
            result,
            session_managed=True,
            remaining_at_start_seconds=remaining,
            saved_forecasts=merge(saved),
            allocation_supported=False,
        )
    return dict(
        result,
        dataset_id=ref,
        remaining_at_start_seconds=remaining,
        saved_forecasts=merge(saved),
        allocation_supported=False,
    )
