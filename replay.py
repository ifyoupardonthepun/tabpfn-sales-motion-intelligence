"""Replay the CSV session with fixed scores, offline. Run from the repository root."""
import json, os, secrets
from pathlib import Path
from unittest.mock import patch

KIT = Path(__file__).resolve().parent / "examples"
os.environ["SALES_API_KEY"] = secrets.token_urlsafe(32)

from api import app
from fastapi.testclient import TestClient
import csv_endpoint as endpoint

fixture = (KIT / "advisor2_sales.csv").read_bytes()
client = TestClient(app)


def call(mode, body=b"", status=200, scope="a"):
    response = client.post(
        "/csv",
        params={"mode": mode, "target": "won_within_90d" if mode == "reuse" else ""},
        headers={
            "Content-Type": "text/csv",
            "Authorization": "Bearer " + os.environ["SALES_API_KEY"],
        },
        content=("ADVISOR2V2," + scope * 64 + ",-\n").encode() + body,
    )
    assert response.status_code == status, response.text
    return response.json()


def ask(op="portfolio", status=200, reset=False, **fields):
    result = call(
        "finance", json.dumps(dict(v6=op, reset=reset, inputs=fields)).encode(), status
    )
    if status == 200:
        assert result["finance_version"] == 6 and result["inference"] is False
        return result["answer_markdown"]


class Fake:
    classes_ = [0, 1]

    def fit(self, x, y):
        pass

    def predict_proba(self, x):
        return [[0.0826, 0.9174], [0.9441, 0.0559]]


call("store", fixture)
call("status", scope="b", status=404)
ask(status=422)
orig = endpoint.run_csv
with patch.object(endpoint, "run_csv", lambda b, m, t: orig(b, m, t, lambda _: Fake())):
    call("reuse")
with patch.object(
    endpoint, "run_csv", side_effect=AssertionError("Unexpected inference")
):
    a = ask(deal_value_usd="500000", margin_pct="60", cost_usd="10000")
    assert "No ranking" in a and "$458,700.00" in a
    assert "Row 101 / Row 102 | $5,000.00" in ask(effects_pp="5")
    assert "Unassigned | $0.00" in ask(effects_pp="-3")
    uniform = ask(deal_value_usd="csv", effects_pp="5")
    assert "Row 101 | $2,300.00 | $5,850.00" in uniform
    rev = ask(effects_pp="101=1,102=15")
    assert "Row 102 | $9,350.00 | $16,890.00" in rev and "−$7,540.00" in rev
    assert "92.74%" in rev and "20.59%" in rev
    sweep = ask("sensitivity")
    for expected in [
        "4.0650",
        "7.7519",
        "$10,319.60",
        "$111,788.90",
        "10 | Row 102 | $2,900.00",
        "−$2,620.00",
        "−$6,130.00",
        "−$3,550.00",
        "$15,800.00",
    ]:
        assert expected in sweep, expected
    assert sweep.count("Infeasible") == 3 and "$14,600.00" not in sweep and ask() == rev
    for invalid in [
        "101=1",
        "101=1,101=2",
        "101=1,999=2",
        "NaN",
        "5%",
        "-101",
        "100.1",
    ]:
        ask(status=422, effects_pp=invalid)
    ask("sensitivity", status=422, grid_pp="1,1")
    ask(status=422, margin_pct="101")
    assert ask() == rev
    changed = ask(cost_usd="101=2000,102=20000")
    assert "Row 101 | $460.00 | $1,110.00" in changed and "−$650.00" in changed
    assert ask() == changed
    bounds = ask("sensitivity")
    assert "0.8130" in bounds and "15.5039" in bounds and ask() == changed
    assert ask(effects_pp="101=20,102=-10").count("Infeasible") == 2
    assert ask(effects_pp="101=8.26,102=-5.59").count("Infeasible") == 0
    assert ask(effects_pp="101=8.2601,102=-5.5901").count("Infeasible") == 2
    assert "Never" in ask("sensitivity", margin_pct="0")
    assert "Unassigned / Row 101 / Row 102" in ask(cost_usd="0", effects_pp="0")
    assert "No ranking" in ask(reset=True)
    legacy = call(
        "finance", b'{"reset":false,"use_csv":true,"inputs":{"margin_pct":"60"}}'
    )
    assert legacy["finance_version"] == 4 and "margin (%)" in ask()
call("store", fixture)
ask(status=422)
call("clear")
call("status", status=404)
print("OFFLINE REPLAY | Fixed demo scores", uniform, rev, changed, sweep, sep="\n\n")
print("PASS — offline replay, fixed scores, no hosted inference")
