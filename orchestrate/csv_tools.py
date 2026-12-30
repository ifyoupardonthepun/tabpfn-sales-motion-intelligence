"""Import both tools together. Use only the hackathon Bearer connection."""
from typing import Annotated, List
from ibm_watsonx_orchestrate.agent_builder.tools import (
    tool,
    WXOFile,
    MultiFileConstraints,
)
from ibm_watsonx_orchestrate.agent_builder.connections import (
    ExpectedCredentials,
    ConnectionType,
)
from ibm_watsonx_orchestrate.run import connections
from ibm_watsonx_orchestrate.run.context import AgentRun

APP_ID = "sales_motion_demo"
AUTH = [ExpectedCredentials(app_id=APP_ID, type=ConnectionType.BEARER_TOKEN)]
TARGETS = ("won_within_90d", "resolved_within_90d", "days_to_resolution_capped_90")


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


def _send(auth, mode, ref="-", data=b"", target=""):
    import requests

    token, scope = auth
    packet = ("ADVISOR2V2," + scope + "," + ref + "\n").encode("ascii") + data
    try:
        r = requests.post(
            "https://sales-api.example.com/csv",
            params={"mode": mode, "target": target},
            data=packet,
            headers={"Authorization": "Bearer " + token, "Content-Type": "text/csv"},
            allow_redirects=False,
            timeout=(6, 50),
        )
        if r.status_code == 200:
            out = r.json()
            if mode != "clear" and out.get("session_managed") is not True:
                return {"error": "Managed session required."}
            allowed = {
                "source",
                "features",
                "targets",
                "row_count_summary",
                "data_rows",
                "training_rows",
                "model",
                "inference",
                "target",
                "task",
                "predictions",
                "saved_forecasts",
                "expires_in_seconds",
                "remaining_at_start_seconds",
                "cleared",
                "limitations",
            }
            return {k: v for k, v in out.items() if k in allowed}
        if r.status_code == 404:
            return {
                "error": "Dataset unavailable in this conversation. Ask to upload again."
            }
        if r.status_code == 422:
            detail = r.json().get("detail")
            return {
                "error": detail
                if isinstance(detail, str)
                else "Check that the API supports managed CSV sessions."
            }
        return {"error": "Session API error", "status": r.status_code}
    except Exception:
        return {
            "error": "Request failed. Check hackathon API. Do not automatically retry predictions."
        }


@tool(name="advisor2_upload", expected_credentials=AUTH)
def advisor2_upload(
    run: AgentRun,
    files: Annotated[
        List[WXOFile],
        MultiFileConstraints(
            min_files=1,
            max_files=1,
            max_size_per_file=130944,
            max_total_size=130944,
            accepted_file_extensions=["csv"],
            text="Select one synthetic sales CSV for this chat. It expires after 30 minutes.",
        ),
    ],
) -> dict:
    """Upload and inspect one new synthetic CSV for this conversation. No hosted prediction. Replaces this chat's prior dataset. Never call for follow-up predictions.
    Args:
        files: One new synthetic sales CSV using the tool picker.
    """
    auth, error = _scope(run)
    if error:
        return error
    if len(files) != 1:
        return {"error": "Select exactly one file."}
    try:
        data = WXOFile.get_content(files[0])
    except Exception:
        return {"error": "File unavailable. Use the tool file picker."}
    if not 0 < len(data) <= 130944:
        return {"error": "Invalid CSV size."}
    return _send(auth, "store", data=data)


@tool(name="advisor2_dataset", expected_credentials=AUTH)
def advisor2_dataset(run: AgentRun, action: str, target: str = "") -> dict:
    """Use an uploaded CSV without a file prompt. Check status, predict a selected target after user approval, or clear on explicit request.
    Args:
        action: status, predict or clear.
        target: Only for predict. Choose won_within_90d, resolved_within_90d or days_to_resolution_capped_90.
    """
    auth, error = _scope(run)
    if error:
        return error
    if action not in ("status", "predict", "clear"):
        return {"error": "Choose status, predict or clear."}
    if action == "predict" and target not in TARGETS:
        return {"error": "Select a supported target."}
    if action != "predict" and target:
        return {"error": "Omit target for status or clear."}
    return _send(auth, "reuse" if action == "predict" else action, target=target)
