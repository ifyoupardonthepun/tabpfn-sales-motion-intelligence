"""Repeat the learning curve on generated data. Hosted inference is opt-in."""
import argparse
from pathlib import Path
import pandas as pd
from benchmark import prepare, run

ROOT = Path(__file__).resolve().parent
SIZES = (100, 250, 500, 1000, 2000, 4000, 8000)


def evaluate(data, models, seed):
    oracle = pd.read_csv(data / "simulation_oracle.csv").pivot(
        index="opportunity_id", columns="action", values="true_win_probability"
    )
    reference = None
    previous = set()
    for size in SIZES:
        train, test, candidates = prepare(data, size, 2000, seed)
        ids = set(train.opportunity_id)
        if reference is None:
            reference = test.opportunity_id.tolist()
        if (
            not previous.issubset(ids)
            or reference != test.opportunity_id.tolist()
            or ids.intersection(reference)
        ):
            raise ValueError("Inconsistent temporal split or nested sample")
        previous = ids
        for name in models:
            row, _ = run(name, train, test, candidates, oracle)
            value = row["synthetic_policy_expected_win_rate"]
            random = row["synthetic_random_action_expected_win_rate"]
            best = row["synthetic_oracle_expected_win_rate"]
            row.update(
                expected_win_rate_pct=100 * value,
                policy_regret_pp=100 * (best - value),
                improvement_over_random_pp=100 * (value - random),
                available_improvement_captured_pct=100
                * (value - random)
                / (best - random)
                if best > random
                else None,
            )
            print(size, name, round(row["roc_auc"], 4), flush=True)
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--seed", type=int, default=42, help="Sampling seed for the fixed data"
    )
    parser.add_argument(
        "--hosted",
        action="store_true",
        help="Send synthetic batches to TabPFN. Credits may apply.",
    )
    args = parser.parse_args()
    models = ["logistic", "catboost"]
    if args.hosted:
        models.append("tabpfn")
    folder = ROOT / "runs"
    folder.mkdir(exist_ok=True)
    output = folder / f"curve_{args.seed}_{'hosted' if args.hosted else 'local'}.csv"
    rows = []
    for result in evaluate(args.data, models, args.seed):
        rows.append(result)
        pd.DataFrame(rows).to_csv(output, index=False)
    print(output)
