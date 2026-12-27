"""Generate a fully fictional B2B sales simulation, with one decision per deal."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ACTIONS = ["Workshop", "Architecture", "MVP", "Custom Demo", "Proof of Value", "Wait"]
PRODUCTS = [
    "Data Platform",
    "AI Applications",
    "Security",
    "Cloud Infrastructure",
    "Automation",
]
STAGES = ["Discovery", "Technical Evaluation", "Commercial Review"]
REGIONS = ["Northeast", "Southeast", "Central", "West", "Canada", "Latin America"]
INDUSTRIES = [
    "Financial Services",
    "Healthcare",
    "Manufacturing",
    "Retail",
    "Technology",
    "Public Sector",
]


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def generate(n, seed, output, logging):
    rng = np.random.default_rng(seed)
    output.mkdir(parents=True, exist_ok=True)
    # All distributions and coefficients below are invented for this exercise.
    ids = np.array([f"SYN-{i:08d}" for i in range(1, n + 1)])
    product = rng.choice(PRODUCTS, n)
    industry = rng.choice(INDUSTRIES, n)
    region = rng.choice(REGIONS, n)
    stage_i = rng.choice(3, n, p=[0.40, 0.40, 0.20])
    stage = np.array(STAGES)[stage_i]
    complexity = rng.integers(1, 6, n)
    intent = rng.beta(2.6, 2.2, n)
    readiness = np.clip(intent + rng.normal(0, 0.10, n), 0, 1)
    size = rng.choice(["SMB", "Mid-market", "Enterprise"], n, p=[0.20, 0.35, 0.45])
    amount = np.round(
        np.exp(
            rng.normal(
                11.8 + 0.22 * (complexity - 3) + 0.48 * (size == "Enterprise"), 1.12, n
            )
        ),
        2,
    ).clip(1000, 50_000_000)
    date = pd.DatetimeIndex(
        pd.Timestamp("2022-01-01") + pd.to_timedelta(rng.integers(0, 1461, n), unit="D")
    )
    age = rng.integers(14, 100, n) + stage_i * 17
    created = date - pd.to_timedelta(age, unit="D")
    bands = pd.cut(
        amount,
        bins=[
            0,
            100000,
            250000,
            1000000,
            5000000,
            10000000,
            25000000,
            50000000,
            np.inf,
        ],
        right=False,
        labels=[
            "Under 100k",
            "100k-250k",
            "250k-1m",
            "1m-5m",
            "5m-10m",
            "10m-25m",
            "25m-50m",
            "50m+",
        ],
    ).astype(str)
    hist_counts = np.zeros((n, 5), dtype=int)
    last_action = np.full(n, "No prior activity", dtype=object)
    last_gap = age.copy()
    previous_count = rng.poisson(
        0.5 + stage_i * 1.1 + 0.35 * complexity + 1.2 * readiness
    )
    activities = []
    act_id = 0
    for i in range(n):
        k = min(int(previous_count[i]), int(age[i] - 1), 12)
        if not k:
            continue
        days = np.sort(rng.choice(np.arange(1, age[i]), k, replace=False))
        for day in days:
            frac = day / age[i]
            # Earlier activities are generally discovery-oriented, later ones validation-oriented.
            probs = (
                [0.42, 0.25, 0.06, 0.24, 0.03]
                if frac < 0.4
                else [0.13, 0.24, 0.21, 0.17, 0.25]
            )
            j = int(rng.choice(5, p=probs))
            hist_counts[i, j] += 1
            act_id += 1
            activities.append(
                (
                    f"ACT-{act_id:09d}",
                    ids[i],
                    (created[i] + pd.to_timedelta(int(day), unit="D")).strftime(
                        "%Y-%m-%d"
                    ),
                    ACTIONS[j],
                    "History",
                )
            )
            last_action[i] = ACTIONS[j]
            last_gap[i] = age[i] - day

    # Explicit heterogeneous treatment effects; no single activity is universally best.
    early, middle, late = stage_i == 0, stage_i == 1, stage_i == 2
    log_amount = np.log(amount / 100000)
    base = (
        -1.05
        + 2.8 * (intent - 0.5)
        + 0.46 * stage_i
        - 0.14 * (complexity - 3)
        - 0.15 * log_amount
        + 0.04 * hist_counts.sum(1)
        - 0.012 * (last_gap - 10)
    )
    base += (
        0.18 * (product == "AI Applications")
        - 0.12 * (industry == "Public Sector")
        + 0.12 * (date.year >= 2025)
    )
    effects = np.column_stack(
        [
            0.12 + 0.92 * early - 0.28 * late - 0.19 * (hist_counts[:, 0] >= 2),
            0.20
            + 0.55 * middle
            + 0.30 * (complexity >= 4)
            + 0.30 * np.isin(product, ["Security", "Cloud Infrastructure"])
            - 0.22 * late,
            -0.15
            + 0.75 * middle
            + 0.48 * (complexity >= 4)
            + 0.32 * (product == "AI Applications")
            - 0.30 * early,
            0.14
            + 0.50 * early
            + 0.35 * (complexity <= 2)
            + 0.20 * (product == "Automation")
            - 0.10 * late,
            -0.05
            + 0.45 * middle
            + 0.85 * late
            + 0.30 * (amount >= 250000)
            - 0.30 * early,
            0.05 + 0.40 * (readiness < 0.30) + 0.35 * (last_gap <= 3) - 0.20 * late,
        ]
    )
    p = sigmoid(base[:, None] + effects)
    if logging == "randomised":
        prop = np.full((n, len(ACTIONS)), 1 / len(ACTIONS))
    else:
        # A deliberately confounded regime: unobserved intent also drives selection.
        preferences = np.column_stack(
            [
                0.9 * early,
                1.0 * middle,
                1.5 * middle + 1.4 * intent,
                0.7 * early,
                1.5 * late + 1.1 * intent,
                1.5 * (1 - intent),
            ]
        )
        soft = np.exp(preferences)
        prop = 0.82 * soft / soft.sum(axis=1, keepdims=True) + 0.18 / len(ACTIONS)
    chosen = (
        (rng.random(n)[:, None] > np.cumsum(prop, axis=1))
        .sum(axis=1)
        .clip(0, len(ACTIONS) - 1)
    )
    chosen_label = np.array(ACTIONS)[chosen]
    row = np.arange(n)
    win = rng.random(n) < p[row, chosen]
    lost = (~win) & (
        rng.random(n) < sigmoid(0.3 + 0.25 * (complexity - 3) - 1.1 * (intent - 0.5))
    )
    # Days from decision until resolution; no closure is observed for unresolved deals.
    time = (
        np.round(
            28
            + 5 * complexity
            - 7 * stage_i
            + 3 * (chosen == 2)
            + 2 * (chosen == 4)
            - 8 * intent
            + rng.normal(0, 14, n)
        )
        .astype(int)
        .clip(1, 90)
    )
    resolved = win | lost
    close_date = (date + pd.to_timedelta(time, unit="D")).where(resolved, pd.NaT)
    final_stage = np.where(
        win, "Closed Won", np.where(lost, "Closed Lost", "Open at day 90")
    )
    for i, j in enumerate(chosen):
        if j == 5:
            continue
        act_id += 1
        activities.append(
            (
                f"ACT-{act_id:09d}",
                ids[i],
                date[i].strftime("%Y-%m-%d"),
                ACTIONS[j],
                "Decision",
            )
        )
    opportunities = pd.DataFrame(
        {
            "opportunity_id": ids,
            "product_family": product,
            "industry": industry,
            "region": region,
            "customer_size": size,
            "amount_usd": amount,
            "deal_range": bands,
            "created_date": created,
            "decision_date": date,
            "close_date": close_date,
            "final_stage": final_stage,
            "time_to_close_days": np.where(resolved, age + time, np.nan),
            "observation_end": date + pd.to_timedelta(90, unit="D"),
        }
    )
    snapshots = pd.DataFrame(
        {
            "opportunity_id": ids,
            "decision_date": date,
            "product_family": product,
            "industry": industry,
            "region": region,
            "customer_size": size,
            "amount_usd": amount,
            "deal_range": bands,
            "stage_at_decision": stage,
            "complexity": complexity,
            "buyer_readiness": np.round(readiness, 4),
            "days_open": age,
            "quarter": date.quarter,
            "days_since_last_activity": last_gap,
            "last_activity": last_action,
            "prior_activity_count": hist_counts.sum(1),
            **{
                f"prior_{a.lower().replace(' ', '_')}_count": hist_counts[:, j]
                for j, a in enumerate(ACTIONS[:5])
            },
            "action": chosen_label,
            "logged_action_probability": prop[row, chosen],
            "won_within_90d": win.astype(int),
            "resolved_within_90d": resolved.astype(int),
            "days_to_resolution_capped_90": np.where(resolved, time, 90),
        }
    )
    oracle = pd.DataFrame(
        {
            "opportunity_id": np.repeat(ids, len(ACTIONS)),
            "action": np.tile(ACTIONS, n),
            "true_win_probability": p.reshape(-1),
        }
    )
    activity = pd.DataFrame(
        activities,
        columns=[
            "activity_id",
            "opportunity_id",
            "activity_date",
            "activity_type",
            "event_phase",
        ],
    )
    # Never feed oracle probabilities, action propensities or future outcomes to a model as features.
    opportunities.to_csv(
        output / "opportunities.csv", index=False, date_format="%Y-%m-%d"
    )
    activity.sort_values(["opportunity_id", "activity_date"]).to_csv(
        output / "activities.csv", index=False
    )
    snapshots.to_csv(
        output / "decision_snapshots.csv", index=False, date_format="%Y-%m-%d"
    )
    oracle.to_csv(output / "simulation_oracle.csv", index=False)
    assert (
        opportunities.opportunity_id.is_unique
        and snapshots.opportunity_id.is_unique
        and activity.activity_id.is_unique
    )
    assert (
        len(oracle) == n * len(ACTIONS) and snapshots.won_within_90d.isin([0, 1]).all()
    )
    assert (snapshots.prior_activity_count == hist_counts.sum(axis=1)).all()
    print(
        f"{n:,} opportunities, {len(activity):,} activity events, {len(snapshots):,} snapshots, {len(oracle):,} oracle rows"
    )
    print(
        f"Observed 90-day win rate: {win.mean():.1%}; unresolved at horizon: {(~resolved).mean():.1%}; logging: {logging}; seed: {seed}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", type=Path, default=Path(__file__).parent / "data")
    ap.add_argument(
        "--logging", choices=["randomised", "confounded"], default="randomised"
    )
    args = ap.parse_args()
    if args.n < 1:
        ap.error("--n must be positive")
    generate(args.n, args.seed, args.output, args.logging)
