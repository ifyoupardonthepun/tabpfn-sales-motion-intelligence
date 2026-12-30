"""Export an Orchestrate V3 tool contract. The output never includes credentials."""
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from api import app


def specification(url):
    target = urlsplit(url)
    if (
        target.scheme != "https"
        or not target.hostname
        or target.username is not None
        or target.password is not None
        or target.query
        or target.fragment
        or target.path not in ("", "/")
    ):
        raise ValueError("Use a bare HTTPS origin without credentials, query or path")
    # These five GET tools take only scalar query parameters.
    schema = json.loads(json.dumps(app.openapi()))
    schema["openapi"] = "3.0.3"
    schema["info"]["version"] = "3.0.0"
    schema["servers"] = [{"url": url.rstrip("/")}]
    for item in schema["paths"].values():
        op = item["get"]
        op["operationId"] += "_hackathon"
        op["summary"] += " (V3)"
        op["responses"].pop("422", None)
        for parameter in op.get("parameters", []):
            p = parameter["schema"]
            if p.get("default") is None:
                p.pop("default", None)
    schema["components"].pop("schemas", None)
    if '"$ref"' in json.dumps(schema):
        raise ValueError("Update the exporter for referenced schemas")
    return schema


if __name__ == "__main__":
    result = specification(os.environ["PUBLIC_API_URL"])
    out = Path(__file__).with_name("openapi_hackathon.json")
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(result['paths'])} tools to {out.name}")
