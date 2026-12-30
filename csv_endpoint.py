"""Small, synthetic sales CSVs only. No lookup against the benchmark tables."""
import csv
import hashlib
import io
import math
from collections import Counter
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool
from inference import MODEL_LOCK

router = APIRouter()
LIMIT = 131072
FIELDS = {
    "amount_usd": (1000, 50000000),
    "complexity": (1, 5),
    "buyer_readiness": (0, 1),
    "days_open": (0, 3650),
    "prior_activity_count": (0, 1000),
}
TARGETS = {
    "won_within_90d": "classification",
    "resolved_within_90d": "classification",
    "days_to_resolution_capped_90": "regression",
}


def require(condition, message):
    if not condition:
        raise HTTPException(422, message)


def number(s, col, bounds):
    try:
        n = float(s)
    except ValueError:
        raise HTTPException(422, f"Missing or nonnumeric value in {col}") from None
    require(math.isfinite(n) and bounds[0] <= n <= bounds[1], f"Out of range in {col}")
    if col not in ("amount_usd", "buyer_readiness"):
        require(n.is_integer(), f"Use whole numbers in {col}")
    return n


def run_csv(raw, mode, target, model_factory=None):
    try:
        rows = list(
            csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        )
    except (UnicodeError, csv.Error):
        raise HTTPException(422, "Use a UTF-8 comma-separated CSV.") from None
    require(2 <= len(rows) <= 1021, "Use 1 to 1020 data rows.")
    header = [c.strip() for c in rows[0]]
    require(len(set(header)) == len(header), "Duplicate header.")
    require(
        set(header) <= FIELDS.keys() | TARGETS.keys(),
        "Unsupported columns. Use the sample schema and omit IDs.",
    )
    features = [c for c in header if c in FIELDS]
    targets = [c for c in header if c in TARGETS]
    require(
        len(features) >= 2 and len(targets) >= 1,
        "Use at least two predictors and one outcome.",
    )
    values = []
    for row in rows[1:]:
        require(len(row) == len(header), "Column count mismatch.")
        item = dict(zip(header, (c.strip() for c in row)))
        values.append(
            {
                c: number(item[c], c, FIELDS[c])
                if c in FIELDS
                else (
                    None
                    if item[c] == ""
                    else number(
                        item[c], c, (0, 90 if TARGETS[c] == "regression" else 1)
                    )
                )
                for c in header
            }
        )
    from sales_report import metadata, BOUNDARY

    report = dict(
        source="uploaded_csv",
        sha256=hashlib.sha256(raw).hexdigest(),
        rows=len(values),
        features=features,
        targets=metadata(values, targets, TARGETS),
        limitations=BOUNDARY,
        mode=mode,
        inference=False,
    )
    report.update(
        data_rows=len(values),
        header_included_in_row_count=False,
        first_data_row=1,
        row_count_summary=f"{len(values)} data rows, excluding the header.",
        outcome_summary=[
            f"{name} — {details['labelled_rows']} labelled, {details['missing_rows']} missing."
            for name, details in report["targets"].items()
        ],
    )
    if mode == "inspect":
        return report
    require(target in targets, "Choose an available target.")
    train = [r for r in values if r[target] is not None]
    test = [i for i, r in enumerate(values) if r[target] is None]
    require(
        20 <= len(train) <= 1000 and 1 <= len(test) <= 20,
        "Need 20 to 1000 labelled rows and 1 to 20 blank targets.",
    )
    kind = TARGETS[target]
    y = np.array([r[target] for r in train])
    counts = Counter(y)
    require(len(counts) > 1, "Target must vary.")
    if kind == "classification":
        require(
            min(counts.values()) >= 3, "Need at least three examples of each class."
        )
        y = y.astype(int)
    X = pd.DataFrame(train)[features]
    query = pd.DataFrame([values[i] for i in test])[features]
    try:
        with MODEL_LOCK:
            if model_factory is None:
                from tabpfn_client import TabPFNClassifier, TabPFNRegressor

                cls = TabPFNClassifier if kind == "classification" else TabPFNRegressor
                model = cls.create_default_for_version("v4")
            else:
                model = model_factory(kind)
            model.fit(X, y)
            if kind == "classification":
                scores = np.asarray(model.predict_proba(query))[
                    :, list(model.classes_).index(1)
                ]
                key = "probability_class_1_pct"
                scores = scores * 100
            else:
                scores = np.asarray(model.predict(query)).reshape(-1)
                key = "estimated_days"
            if len(scores) != len(test) or not np.isfinite(scores).all():
                raise ValueError
    except Exception:
        raise HTTPException(
            502, "TabPFN inference failed. Check hosted access and model support."
        ) from None
    upper = 90 if kind == "regression" else 100
    if np.any((scores < 0) | (scores > upper)):
        raise HTTPException(502, "Out of range model prediction.")
    report.update(
        inference=True,
        model="TabPFN v4",
        task=kind,
        target=target,
        training_rows=len(train),
        predictions=[
            {"data_row": i + 1, key: round(float(v), 2)} for i, v in zip(test, scores)
        ],
    )
    return report


@router.post("/csv", include_in_schema=False)
async def csv_tool(
    request: Request,
    mode: Literal["inspect", "predict", "store", "status", "reuse", "clear", "finance"],
    target: str = "",
):
    if (
        request.headers.get("content-type", "").split(";")[0].strip().lower()
        != "text/csv"
    ):
        raise HTTPException(415, "Send text/csv.")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > LIMIT:
            raise HTTPException(413, "CSV exceeds 128 KiB.")
        data.extend(chunk)
    if mode in ("store", "status", "reuse", "clear", "finance"):
        from csv_sessions import process

        return await run_in_threadpool(process, bytes(data), mode, target, run_csv)
    return await run_in_threadpool(run_csv, bytes(data), mode, target)
