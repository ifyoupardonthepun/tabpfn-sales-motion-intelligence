import os
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd
from dotenv import load_dotenv

# Load credentials
ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(ENV_PATH)

# Import existing benchmark functionality
from benchmark import FEATURES, TARGET, make_model, prepare
from generate_data import ACTIONS

# Project configuration
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

TRAIN_ROWS = int(os.getenv("TRAIN_ROWS", "500"))
TEST_ROWS = int(os.getenv("TEST_ROWS", "2000"))

MODEL_LOCK = Lock()

MODEL_NAMES = {
    "tabpfn": "TabPFN v4",
    "catboost": "CatBoost",
    "logistic": "Logistic Regression",
}


# Load existing synthetic datasets
@lru_cache(maxsize=1)
def load_data():
    train, test, _ = prepare(DATA_DIR, TRAIN_ROWS, TEST_ROWS, 42)

    return train, test


# Initialize and cache predictive models
@lru_cache(maxsize=3)
def get_model(model_name):

    if model_name not in MODEL_NAMES:
        raise ValueError("Unsupported model")

    train, _ = load_data()

    model = make_model(model_name)

    model.fit(train[FEATURES], train[TARGET])

    return model


# Retrieve an existing opportunity
def get_opportunity(opportunity_id):

    _, test = load_data()

    opportunity = test.loc[test["opportunity_id"] == opportunity_id]

    if opportunity.empty:
        raise KeyError("Opportunity not found in test set")

    row = opportunity.iloc[0]

    return {
        "opportunity_id": opportunity_id,
        **{
            feature: (
                row[feature].item()
                if isinstance(row[feature], np.generic)
                else row[feature]
            )
            for feature in FEATURES
            if feature != "action"
        },
    }


# Calculate deal classification
def calculate_deal_range(amount):

    thresholds = [
        (100000, "Under 100k"),
        (250000, "100k-250k"),
        (1000000, "250k-1m"),
        (5000000, "1m-5m"),
        (10000000, "5m-10m"),
        (25000000, "10m-25m"),
        (50000000, "25m-50m"),
    ]

    for threshold, label in thresholds:
        if amount < threshold:
            return label

    return "50m+"


# Generate next-best-action recommendations
@lru_cache(maxsize=256)
def recommend(
    opportunity_id,
    model_name="tabpfn",
    amount_usd=None,
    stage=None,
    buyer_readiness=None,
    complexity=None,
):

    opportunity = get_opportunity(opportunity_id)

    # Apply hypothetical scenario changes
    if amount_usd is not None:
        opportunity["amount_usd"] = amount_usd
        opportunity["deal_range"] = calculate_deal_range(amount_usd)

    if stage is not None:
        opportunity["stage_at_decision"] = stage

    if buyer_readiness is not None:
        opportunity["buyer_readiness"] = buyer_readiness

    if complexity is not None:
        opportunity["complexity"] = complexity

    # Generate six candidate actions
    candidates = pd.DataFrame([{**opportunity, "action": action} for action in ACTIONS])

    # Execute model inference
    with MODEL_LOCK:
        model = get_model(model_name)

        predictions = np.asarray(model.predict_proba(candidates[FEATURES]))

        positive_class = list(model.classes_).index(1)

        probabilities = predictions[:, positive_class]

    # Rank predicted outcomes
    ranking = sorted(
        [
            {
                "action": action,
                "predicted_win_probability_pct": round(float(probability) * 100, 2),
            }
            for action, probability in zip(ACTIONS, probabilities)
        ],
        key=lambda item: item["predicted_win_probability_pct"],
        reverse=True,
    )

    wait_probability = next(
        item["predicted_win_probability_pct"]
        for item in ranking
        if item["action"] == "Wait"
    )

    return {
        "opportunity_id": opportunity_id,
        "model": MODEL_NAMES[model_name],
        "training_rows": TRAIN_ROWS,
        "recommended_action": ranking[0]["action"],
        "predicted_win_probability_pct": ranking[0]["predicted_win_probability_pct"],
        "predicted_difference_vs_wait_pp": round(
            ranking[0]["predicted_win_probability_pct"] - wait_probability, 2
        ),
        "ranked_actions": ranking,
        "scenario": opportunity,
        "disclaimer": (
            "Synthetic model predictions. " "Differences are not proven causal uplift."
        ),
    }


# Compare predictive models
def compare_models(opportunity_id):

    return {model: recommend(opportunity_id, model) for model in MODEL_NAMES}


# Retrieve existing benchmark results
def get_benchmark(training_rows):

    results = pd.read_csv(RESULTS_DIR / "learning_curve_summary.csv")

    selected = results.loc[results["train_rows"] == training_rows]

    if selected.empty:
        raise ValueError("Training size unavailable")

    columns = [
        "model",
        "train_rows",
        "test_deals",
        "roc_auc",
        "pr_auc",
        "log_loss",
        "brier_score",
        "expected_win_rate_pct",
        "policy_regret_pp",
        "fit_predict_seconds",
    ]

    return selected[columns].round(4).to_dict(orient="records")
