"""Offline integration checks. Generate the default synthetic dataset first."""
import json
import os
import secrets
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

os.environ.update(
    SALES_API_KEY=secrets.token_urlsafe(32), TRAIN_ROWS="500", TEST_ROWS="2000"
)
import inference as inf
from api import app
from benchmark import prepare, FEATURES, TARGET
from export_openapi import specification
from run_curve import SIZES


class SalesTest(unittest.TestCase):
    client = TestClient(app)
    headers = {"Authorization": "Bearer " + os.environ["SALES_API_KEY"]}
    case = "SYN-00001846"

    def test_splits(self):
        earlier = set()
        fixed = None
        for n in SIZES:
            train, test, candidates = prepare(inf.DATA_DIR, n, 2000, 42)
            self.assertTrue(earlier.issubset(set(train.opportunity_id)))
            earlier = set(train.opportunity_id)
            self.assertTrue(earlier.isdisjoint(test.opportunity_id))
            self.assertLess(
                train.decision_date.max() + np.timedelta64(90, "D"),
                pd.Timestamp("2025-01-01"),
            )
            self.assertGreaterEqual(
                test.decision_date.min(), pd.Timestamp("2025-01-01")
            )
            if fixed is None:
                fixed = test.opportunity_id.tolist()
            self.assertEqual(fixed, test.opportunity_id.tolist())
            self.assertEqual(list(candidates.columns), FEATURES)
            self.assertTrue(
                set(FEATURES).isdisjoint(
                    {
                        TARGET,
                        "opportunity_id",
                        "true_win_probability",
                        "logged_action_probability",
                        "final_stage",
                        "days_to_resolution_capped_90",
                        "resolved_within_90d",
                    }
                )
            )
            self.assertEqual(candidates.action.tolist(), inf.ACTIONS * 2000)

    def test_access(self):
        self.assertEqual(self.client.get("/health").status_code, 200)
        for path in app.openapi()["paths"]:
            self.assertEqual(self.client.get(path).status_code, 401)
        self.assertEqual(
            self.client.get(
                "/benchmark", headers={"Authorization": "Bearer wrong"}
            ).status_code,
            401,
        )

    def test_lookup(self):
        get = lambda name: self.client.get(
            "/opportunity", params={"opportunity_id": name}, headers=self.headers
        )
        self.assertEqual(get("bad").status_code, 422)
        self.assertEqual(get("SYN-99999999").status_code, 404)
        row = get(self.case).json()
        self.assertNotIn(TARGET, row)
        self.assertNotIn("action", row)
        self.assertEqual(row["amount_usd"], 137246.09)

    def test_ranking(self):
        for name in ["logistic", "catboost"]:
            result = inf.recommend(self.case, name)
            rows = result["ranked_actions"]
            self.assertEqual({r["action"] for r in rows}, set(inf.ACTIONS))
            scores = [r["predicted_win_probability_pct"] for r in rows]
            self.assertEqual(scores, sorted(scores, reverse=True))

    def test_scenario_without_hosted_calls(self):
        model = inf.get_model("logistic")
        inf.recommend.cache_clear()
        self.addCleanup(inf.recommend.cache_clear)
        with patch.object(inf, "get_model", return_value=model):
            response = self.client.get(
                "/simulate",
                params={"opportunity_id": self.case, "amount_usd": 750000},
                headers=self.headers,
            )
            self.assertEqual(response.json()["scenario"]["deal_range"], "250k-1m")
            self.assertEqual(inf.get_opportunity(self.case)["deal_range"], "100k-250k")
            self.assertEqual(
                len(
                    self.client.get(
                        "/compare",
                        params={"opportunity_id": self.case},
                        headers=self.headers,
                    ).json()
                ),
                3,
            )

    def test_summary(self):
        df = pd.read_csv(inf.RESULTS_DIR / "learning_curve_summary.csv")
        self.assertEqual(len(df), 21)
        np.testing.assert_allclose(
            df.policy_regret_pp,
            100 * df.synthetic_oracle_expected_win_rate - df.expected_win_rate_pct,
        )
        for size in SIZES:
            self.assertEqual(
                {r["model"] for r in inf.get_benchmark(size)}, set(inf.MODEL_NAMES)
            )

    def test_spec(self):
        sample = json.loads(
            (inf.BASE_DIR / "orchestrate/openapi.example.json").read_text()
        )
        self.assertEqual(specification("https://sales-api.example.com"), sample)
        self.assertEqual(len(sample["paths"]), 5)
        for path in sample["paths"].values():
            self.assertTrue(path["get"]["operationId"].endswith("_hackathon"))
            self.assertTrue(path["get"]["security"])
