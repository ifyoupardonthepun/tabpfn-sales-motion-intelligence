from unittest.mock import patch, Mock
from ibm_watsonx_orchestrate.run.context import AgentRun
import advisor2_portfolio_v6 as p
import advisor2_sensitivity_v6 as s
import json

run = AgentRun(
    request_context=dict(
        wxo_tenant_id="test", wxo_user_name="user", wxo_thread_id="thread"
    )
)
for module, name, arg, value in [
    (p, "portfolio", "effects_pp", "101=1,102=15"),
    (s, "sensitivity", "grid_pp", "1,3,5"),
]:
    tool = getattr(module, "advisor2_" + name + "_v6")
    assert tool.get_run_param() == "run"
    assert set(tool.__tool_spec__.input_schema.properties) - {"run"} == {
        "margin_pct",
        "cost_usd",
        "deal_value_usd",
        arg,
        "reset",
    }
    with patch.object(
        module.connections, "bearer_token", return_value=Mock(token="mock")
    ), patch("requests.post") as post:
        assert "Missing" in tool.fn(AgentRun()) and not post.called
        post.return_value.status_code = 200
        post.return_value.json.return_value = dict(
            finance_version=6, inference=False, answer_markdown="OK"
        )
        assert tool.fn(run, **{arg: value}) == "OK"
        kw = post.call_args.kwargs
        assert kw["params"] == dict(mode="finance", target="")
        header, body = kw["data"].split(b"\n", 1)
        assert header.startswith(b"ADVISOR2V2,") and json.loads(body) == dict(
            v6=name, reset=False, inputs={arg: value}
        )
        post.return_value.json.return_value["finance_version"] = 4
        assert "Unable" in tool.fn(run)
        post.return_value.status_code = 404
        assert "unavailable" in tool.fn(run)
    print("PASS", name, "ADK schema, identity, transport, version check, expiry")

import csv_tools as c

with patch.object(
    c.connections, "bearer_token", return_value=Mock(token="mock")
), patch("requests.post") as post:
    post.return_value.status_code = 200
    post.return_value.json.return_value = {
        "session_managed": True,
        "data_rows": 102,
        "sha256": "x",
    }
    with patch.object(c.WXOFile, "get_content", return_value=b"sample"):
        assert c.advisor2_upload.fn(run, [Mock()]) == {"data_rows": 102}
    assert post.call_args.kwargs["params"]["mode"] == "store"
    assert post.call_args.kwargs["data"].split(b"\n", 1)[0] == header
    for action, mode in [
        ("status", "status"),
        ("predict", "reuse"),
        ("clear", "clear"),
    ]:
        target = "won_within_90d" if action == "predict" else ""
        c.advisor2_dataset.fn(run, action, target)
        assert post.call_args.kwargs["params"] == {"mode": mode, "target": target}
print("PASS CSV tool routing and shared session scope")
