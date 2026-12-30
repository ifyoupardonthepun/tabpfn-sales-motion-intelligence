from ibm_watsonx_orchestrate.agent_builder.tools import tool
from ibm_watsonx_orchestrate.agent_builder.connections import (
    ExpectedCredentials,
    ConnectionType,
)
from ibm_watsonx_orchestrate.run import connections
from ibm_watsonx_orchestrate.run.context import AgentRun

APP_ID = "sales_motion_demo"
AUTH = [ExpectedCredentials(app_id=APP_ID, type=ConnectionType.BEARER_TOKEN)]


def _scope(run):
    import hmac, json

    ctx = run.request_context
    keys = ("wxo_tenant_id", "wxo_user_name", "wxo_thread_id")
    values = [ctx.get(k) for k in keys]
    missing = [
        k
        for k, v in zip(keys, values)
        if not isinstance(v, str)
        or not v.strip()
        or v.strip().lower() in ("null", "none", "anonymous", "unknown", "(missing)")
    ]
    if missing:
        return None, {
            "error": "Missing Orchestrate runtime identity. No file sent.",
            "missing_fields": missing,
        }
    try:
        token = connections.bearer_token(APP_ID).token
        blob = json.dumps(
            ["sales-motion-bridge-v1", *values], separators=(",", ":")
        ).encode()
        return (token, hmac.digest(token.encode(), blob, "sha256").hex()), None
    except Exception:
        return None, {"error": "Check the hackathon Bearer connection."}


def _invoke(run, operation, fields, reset):
    import json
    import requests

    auth, error = _scope(run)
    if error:
        return error["error"]
    token, scope = auth
    changes = {k: v.strip() for k, v in fields.items() if v.strip()}
    body = json.dumps(dict(v6=operation, inputs=changes, reset=reset)).encode()
    if len(body) > 8192:
        return "Scenario too large. Reduce the number of inputs."
    packet = ("ADVISOR2V2," + scope + ",-\n").encode("ascii") + body
    try:
        r = requests.post(
            "https://sales-api.example.com/csv",
            params={"mode": "finance", "target": ""},
            data=packet,
            headers={"Authorization": "Bearer " + token, "Content-Type": "text/csv"},
            allow_redirects=False,
            timeout=(6, 50),
        )
        if r.status_code == 404:
            return "Dataset unavailable in this conversation. Please upload again."
        if r.status_code == 422:
            detail = r.json().get("detail")
            if isinstance(detail, str):
                return detail
        if r.status_code == 200:
            obj = r.json()
            if (
                obj.get("finance_version") == 6
                and obj.get("inference") is False
                and isinstance(obj.get("answer_markdown"), str)
                and obj["answer_markdown"].strip()
            ):
                return obj["answer_markdown"]
    except (requests.RequestException, ValueError, AttributeError):
        pass
    return "Unable to verify the v6 financial report. Check the hackathon service. No recommendation available."


@tool(name="advisor2_portfolio_v6", expected_credentials=AUTH)
def advisor2_portfolio_v6(
    run: AgentRun,
    margin_pct: str = "",
    cost_usd: str = "",
    deal_value_usd: str = "",
    effects_pp: str = "",
    reset: bool = False,
) -> str:
    """Compare one optional architect using saved win forecasts. Use for CSV finance including different row effects, forecast revenue and repeats. Send only explicit changes as plain numeric strings. Blank retains saved values. Return verbatim. Never runs inference.

    Args:
        margin_pct: Contribution margin as a percentage, e.g. 60.
        cost_usd: Cost per assignment, e.g. 10000 or complete mapping 101=10000,102=9000.
        deal_value_usd: Common amount e.g. 500000 or csv to restore file values.
        effects_pp: One signed uplift in percentage points, e.g. 5, or complete mapping 101=1,102=15.
        reset: True only for an explicit full financial reset.
    """
    return _invoke(
        run,
        "portfolio",
        dict(
            margin_pct=margin_pct,
            cost_usd=cost_usd,
            deal_value_usd=deal_value_usd,
            effects_pp=effects_pp,
        ),
        reset,
    )
