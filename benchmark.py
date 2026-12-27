"""Time-based benchmark and six-action ranking. No proprietary data required."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
)
from generate_data import ACTIONS

CATEGORICAL = [
    "product_family",
    "industry",
    "region",
    "customer_size",
    "deal_range",
    "stage_at_decision",
    "last_activity",
    "action",
]
NUMERIC = [
    "amount_usd",
    "complexity",
    "buyer_readiness",
    "days_open",
    "quarter",
    "days_since_last_activity",
    "prior_activity_count",
    "prior_workshop_count",
    "prior_architecture_count",
    "prior_mvp_count",
    "prior_custom_demo_count",
    "prior_proof_of_value_count",
]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "won_within_90d"


def prepare(data, train_rows, test_rows, seed):
    s = pd.read_csv(data / "decision_snapshots.csv", parse_dates=["decision_date"])
    cutoff = pd.Timestamp("2025-01-01")
    train = s.loc[s.decision_date + np.timedelta64(90, "D") < cutoff]
    test = s.loc[s.decision_date >= cutoff]
    if len(train) < train_rows or len(test) < test_rows:
        raise ValueError(
            f"Requested rows exceed available mature train ({len(train)}) or test ({len(test)}). Lower sizes or regenerate more data."
        )
    train = (
        train.sample(train_rows, random_state=seed)
        .sort_values("decision_date")
        .reset_index(drop=True)
    )
    test = (
        test.sample(test_rows, random_state=seed)
        .sort_values("decision_date")
        .reset_index(drop=True)
    )
    assert not set(train.opportunity_id) & set(test.opportunity_id)
    # Score every candidate in one batch, including the logged action. No duplicated prediction call.
    candidates = (
        test.loc[test.index.repeat(len(ACTIONS)), FEATURES]
        .copy()
        .reset_index(drop=True)
    )
    candidates["action"] = np.tile(ACTIONS, len(test))
    return train, test, candidates


def make_model(name):
    if name == "logistic":
        return make_pipeline(
            ColumnTransformer(
                [
                    ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
                    ("num", StandardScaler(), NUMERIC),
                ]
            ),
            LogisticRegression(max_iter=1000),
        )
    if name == "catboost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(
            iterations=300,
            depth=5,
            learning_rate=0.05,
            random_seed=42,
            verbose=False,
            cat_features=CATEGORICAL,
            thread_count=4,
            allow_writing_files=False,
        )
    if name == "tabpfn":
        from tabpfn_client import TabPFNClassifier

        return TabPFNClassifier.create_default_for_version("v4")
    raise ValueError(name)


def run(name, train, test, candidates, oracle):
    model = make_model(name)
    t = time.perf_counter()
    model.fit(train[FEATURES], train[TARGET])
    pred = np.asarray(model.predict_proba(candidates))[
        :, list(model.classes_).index(1)
    ].reshape(len(test), len(ACTIONS))
    elapsed = time.perf_counter() - t
    ix = np.arange(len(test))
    observed = np.array([ACTIONS.index(a) for a in test.action])
    observed_pred = pred[ix, observed]
    y = test[TARGET]
    chosen = pred.argmax(axis=1)
    # Oracle is for simulation evaluation only. Never provide it to model.fit or predict.
    p = oracle.loc[test.opportunity_id, ACTIONS].to_numpy()
    result = {
        "model": name,
        "train_rows": len(train),
        "test_deals": len(test),
        "candidate_predictions": len(candidates),
        "roc_auc": float(roc_auc_score(y, observed_pred)),
        "pr_auc": float(average_precision_score(y, observed_pred)),
        "log_loss": float(log_loss(y, observed_pred, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y, observed_pred)),
        "synthetic_policy_expected_win_rate": float(p[ix, chosen].mean()),
        "synthetic_random_action_expected_win_rate": float(p.mean()),
        "synthetic_oracle_expected_win_rate": float(p.max(axis=1).mean()),
        "synthetic_policy_regret": float((p.max(axis=1) - p[ix, chosen]).mean()),
        "fit_predict_seconds": round(elapsed, 3),
    }
    example = pd.DataFrame(
        {
            "action": ACTIONS,
            "predicted_win_probability": pred[0],
            "simulated_true_probability": p[0],
        }
    ).sort_values("predicted_win_probability", ascending=False)
    return result, example


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--models",
        nargs="+",
        choices=["logistic", "catboost", "tabpfn"],
        default=["logistic", "catboost"],
    )
    ap.add_argument("--train-rows", type=int, default=1000)
    ap.add_argument("--test-rows", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    ap.add_argument(
        "--output", type=Path, default=Path(__file__).parent / "results.json"
    )
    ap.add_argument(
        "--quote-only",
        action="store_true",
        help="Request authenticated TabPFN cost estimate without sending data values.",
    )
    a = ap.parse_args()
    train, test, candidates = prepare(a.data, a.train_rows, a.test_rows, a.seed)
    if a.quote_only:
        from tabpfn_client import estimate_cost

        quote = estimate_cost(train[FEATURES], candidates, model_version="v4")
        print(
            "Estimated cost:",
            quote.estimated_cost,
            "Pricing version:",
            quote.pricing_version,
        )
        raise SystemExit(0)
    oracle = pd.read_csv(a.data / "simulation_oracle.csv").pivot(
        index="opportunity_id", columns="action", values="true_win_probability"
    )
    results = []
    for name in a.models:
        result, example = run(name, train, test, candidates, oracle)
        results.append(result)
        print(json.dumps(result, indent=2))
        print(
            f"Example: {test.opportunity_id.iloc[0]} (probabilities are synthetic)\n{example.to_string(index=False)}\n"
        )
    a.output.write_text(json.dumps(results, indent=2) + "\n")
