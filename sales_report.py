"""Deterministic summaries for synthetic data. Never runs inference."""
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import json
from fastapi import HTTPException

WIN = "won_within_90d"
DAYS = "days_to_resolution_capped_90"
BOUNDARY = (
    "Synthetic, unvalidated forecasts. Resolution includes losses. "
    "No stage, revenue timing, feature attribution, causal effect or staffing priority inferred."
)


def metadata(values, targets, types):
    out = {}
    for name in targets:
        ids = [i for i, row in enumerate(values, 1) if row[name] is None]
        out[name] = dict(
            task=types[name],
            labelled_rows=len(values) - len(ids),
            missing_rows=len(ids),
            prediction_rows=ids,
        )
    return out


def fail(message):
    raise HTTPException(422, message)


def decimal(value, low, high, places=2):
    if (
        isinstance(value, bool)
        or not isinstance(value, (str, int, float, Decimal))
        or len(str(value)) > 30
    ):
        fail("Use a numeric value.")
    try:
        n = Decimal(str(value))
    except InvalidOperation:
        fail("Invalid decimal amount.")
    if not n.is_finite() or n < low or n > high or n.as_tuple().exponent < -places:
        fail("Input outside the permitted range or precision.")
    return n


def money(n):
    rounded = n.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return "0.00" if rounded == 0 else format(rounded, "f")


def merge(saved):
    rows = {}
    for target, predictions in saved.items():
        for p in predictions:
            row = rows.setdefault(p["data_row"], dict(data_row=p["data_row"]))
            key = "estimated_days" if target == DAYS else "probability_class_1_pct"
            field = "estimated_days_capped_90" if target == DAYS else target + "_pct"
            row[field] = format(Decimal(str(p[key])), ".2f")
    return [rows[i] for i in sorted(rows)]


def portfolio(rows, missing):
    """One assignment per option. All other opportunities remain unchanged.

    Compare cent-rounded amounts in the displayed table. Forecast levels
    are deliberately excluded from the allocation calculation.
    """
    result = dict(
        scope="one assignment, all deals retained, no spillovers",
        decision="INSUFFICIENT_INPUTS",
        preferred_opportunity=None,
        financially_equivalent=None,
        portfolio_profit_difference_usd=None,
        difference_definition="best minus second-best assignment, rounded to cents",
        top_scenario_rows=[],
        options=[],
        no_assignment_incremental_profit_usd="0.00",
        real_world_assignment_supported=False,
    )
    if missing:
        return result, "Forecast levels alone cannot rank architect assignments."
    options = [
        dict(
            data_row=r["data_row"],
            incremental_revenue_usd=r["hypothetical_incremental_revenue_usd"],
            incremental_profit_usd=r["hypothetical_incremental_profit_usd"],
        )
        for r in rows
    ]
    result["options"] = options
    if len(options) < 2:
        result["decision"] = "NO_COMPARISON"
        return (
            result,
            "A comparison between assignments needs at least two opportunities.",
        )
    profits = {o["data_row"]: Decimal(o["incremental_profit_usd"]) for o in options}
    ordered = sorted(profits.values(), reverse=True)
    best = ordered[0]
    gap = best - ordered[1]
    leaders = sorted(i for i, n in profits.items() if n == best)
    result.update(
        top_scenario_rows=leaders,
        financially_equivalent=best == ordered[-1],
        portfolio_profit_difference_usd=money(gap),
        decision="NO_FINANCIAL_PREFERENCE" if gap == 0 else "UNIQUE_SCENARIO_LEADER",
        preferred_opportunity=leaders[0] if gap > 0 else None,
    )
    if result["financially_equivalent"]:
        text = (
            "All assignments tie. The difference in total portfolio profit is $0.00. "
            "A higher win forecast does not justify prioritising one row."
        )
    elif gap == 0:
        text = (
            "The best assignments tie for rows "
            + ", ".join(map(str, leaders))
            + ". Other rows yield less."
        )
    else:
        text = (
            f"Under these assumptions only, row {leaders[0]} has the greatest incremental "
            f"profit among assignments, ${gap:,.2f} above the next option."
        )
    text += (
        " All deals remain in the portfolio. Assuming no spillovers, the common portfolio "
        "contribution cancels and the architect cost is counted once per option. "
        "Absolute portfolio profit is unknown."
    )
    if best < 0:
        text += " If assignment is optional, leaving the architect unassigned avoids a loss in this scenario."
    elif best == 0:
        text += " The best assignment breaks even versus no assignment."
    return result, text


def financial(payload, saved, amounts):
    if len(payload) > 1024:
        fail("Scenario too large.")
    try:
        inputs = json.loads(payload, parse_float=Decimal)
    except (ValueError, RecursionError):
        fail("Invalid financial inputs.")
    limits = {
        "deal_value_usd": (0, 50000000),
        "cost_usd": (0, 50000000),
        "hypothetical_uplift_pp": (-100, 100),
        "margin_pct": (0, 100),
    }
    if not isinstance(inputs, dict) or inputs.keys() - limits.keys():
        fail("Unsupported financial input.")
    opts = {k: decimal(v, *limits[k]) for k, v in inputs.items()}
    if not saved.get(WIN):
        fail(
            "No saved 90-day win predictions. Portfolio comparison v4 requires a win forecast."
        )
    uplift = opts.get("hypothetical_uplift_pp")
    margin = opts.get("margin_pct")
    cost = opts.get("cost_usd")
    rows = []
    for pred in saved[WIN]:
        i = pred["data_row"]
        value = opts.get("deal_value_usd", amounts.get(i))
        if value is None:
            fail("Provide a common deal value or a CSV with amount_usd.")
        value = decimal(value, 0, 50000000)
        pct = decimal(pred["probability_class_1_pct"], 0, 100)
        row = dict(
            data_row=i,
            deal_value_usd=money(value),
            win_pct=money(pct),
            forecast_revenue_usd=money(value * pct / 100),
            hypothetical_incremental_revenue_usd=None,
            hypothetical_incremental_profit_usd=None,
        )
        if uplift is not None:
            delta = value * uplift / 100
            row["hypothetical_incremental_revenue_usd"] = money(delta)
            if margin is not None and cost is not None:
                row["hypothetical_incremental_profit_usd"] = money(
                    delta * margin / 100 - cost
                )
        rows.append(row)
    # Use presence checks so a zero cost, zero margin or zero effect is valid.
    labels = {
        "hypothetical_uplift_pp": "assumed win-rate difference in percentage points",
        "margin_pct": "contribution margin percentage",
        "cost_usd": "incremental cost per opportunity",
    }
    missing = [key for key in labels if key not in opts]
    revenue_missing = [k for k in missing if k == "hypothetical_uplift_pp"]
    note = (
        "Synthetic, unvalidated forecasts. Forecast revenue is deal value weighted "
        "by the estimated probability of winning within 90 days. "
        "The forecast does not establish a win rate without an architect."
    )
    if uplift is None:
        note += " Incremental revenue is undetermined."
    else:
        note += f" The scenario assumes a {uplift} percentage-point difference between intervention and control."
    if missing:
        note += (
            " Hypothetical incremental profit is undetermined. Missing inputs include "
            + ", ".join(labels[k] for k in missing)
            + "."
        )
    else:
        note += " Hypothetical profit uses incremental revenue times contribution margin less incremental cost."
    note += (
        " Measured incremental profit and an architect assignment cannot be inferred. "
        "No adjusted win probabilities or post-intervention totals are available."
    )
    columns = ["Data row", "Deal value", "Forecast win probability", "Forecast revenue"]
    keys = ["deal_value_usd", "win_pct", "forecast_revenue_usd"]
    if uplift is not None:
        columns.append("Hypothetical incremental revenue")
        keys.append("hypothetical_incremental_revenue_usd")
    if not missing:
        columns.append("Hypothetical incremental profit")
        keys.append("hypothetical_incremental_profit_usd")

    def cell(key, value):
        if key == "win_pct":
            return value + "%"
        n = Decimal(value)
        return ("-$" if n < 0 else "$") + format(abs(n), ",.2f")

    table = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for r in rows:
        table.append(
            "| "
            + " | ".join([str(r["data_row"])] + [cell(k, r[k]) for k in keys])
            + " |"
        )
    source = "user scenario" if "deal_value_usd" in opts else "CSV"
    context = ["Deal values from the " + source + "."]
    if cost is not None:
        context.append("Cost per deal " + cell("cost_usd", money(cost)) + ".")
    if margin is not None:
        context.append(f"Contribution margin {margin}%.")
    if (
        uplift is not None
        and len(rows) > 1
        and len({r["deal_value_usd"] for r in rows}) == 1
    ):
        note += " Equal deal values and identical percentage-point effects give equal incremental revenue."
    comparison, rationale = portfolio(rows, missing)
    comparison["explanation"] = rationale
    return dict(
        inference=False,
        source="saved_win_forecast",
        rows=rows,
        finance_version=4,
        portfolio_comparison=comparison,
        deal_value_source=source,
        assumptions={k: str(v) for k, v in opts.items()},
        calculation_status="insufficient_inputs" if missing else "hypothetical_only",
        missing_inputs=missing,
        missing_inputs_for_incremental_revenue=revenue_missing,
        hypothetical_incremental_revenue_available=not revenue_missing,
        hypothetical_incremental_profit_available=not missing,
        adjusted_win_probability_available=False,
        allocation_supported=False,
        actual_incremental_profit_usd=None,
        limitations=note,
        answer_markdown="**Portfolio comparison**\n\n"
        + rationale
        + "\n\n"
        + "\n".join(table)
        + "\n\n"
        + " ".join(context)
        + "\n\n"
        + note,
    )
