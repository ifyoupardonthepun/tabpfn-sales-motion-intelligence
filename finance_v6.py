"""One optional assignment. No inference, HTTP, or mutable global state."""
from decimal import Decimal as D, ROUND_HALF_UP, localcontext
from fractions import Fraction
import re

from fastapi import HTTPException

WIN = "won_within_90d"
FIELDS = {"margin_pct", "cost_usd", "deal_value_usd", "effects_pp", "grid_pp"}
MAX = 50_000_000


def require(ok, message):
    if not ok:
        raise HTTPException(422, message)


def number(raw, low=0, high=MAX, places=2):
    s = str(raw).strip()
    require(
        len(s) <= 24 and re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?", s),
        "Supply plain decimal numbers without currency symbols or percent signs.",
    )
    n = D(s)
    require(
        low <= n <= high and -n.as_tuple().exponent <= places,
        f"Expected {low} to {high} with at most {places} decimal places.",
    )
    return n if n else D(0)


def pp(x):
    return number(x, -100, 100, 8)


def mapping(s, ids, parse):
    if "=" not in s:
        return dict.fromkeys(ids, parse(s))
    result = {}
    for part in s.split(","):
        row, sep, value = part.strip().partition("=")
        require(
            sep and row.strip() in ids and row.strip() not in result,
            "Use each saved win forecast row once, e.g. 101=1,102=15.",
        )
        result[row.strip()] = parse(value)
    require(result.keys() == set(ids), "Supply values for all saved win forecast rows.")
    return result


def cents(n):
    return n.quantize(D(".01"), rounding=ROUND_HALF_UP)


def usd(n):
    if n is None:
        return "—"
    rounded = cents(n)
    return ("−$" if rounded < 0 else "$") + format(abs(rounded), ",.2f")


def fmt(n):
    return (
        format(n, "f").rstrip("0").rstrip(".") if n.as_tuple().exponent < 0 else str(n)
    )


def table(lines, headers, rows):
    lines.extend(["", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)])
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    lines.append("")


def check(ok):
    if not ok:
        raise HTTPException(500, "Financial validation failed. No ranking available.")


def scenario(value, baseline, effect, margin, cost):
    adjusted = baseline + effect
    if not 0 <= adjusted <= 100:
        return None
    revenue = value * effect / 100
    contribution = revenue * margin / 100
    profit = contribution - cost
    # Independent check using the difference in expected contributions.
    delta = value * adjusted / 100 - value * baseline / 100
    check(delta == revenue and delta * margin == contribution * 100)
    check(
        Fraction(profit)
        == Fraction(value) * Fraction(margin) * Fraction(effect) / 10000
        - Fraction(cost)
    )
    check((profit >= 0) == (effect * value * margin >= 10000 * cost))
    return adjusted, revenue, contribution, profit


def calculate(saved, amounts, previous, request):
    with localcontext() as context:
        context.prec = 50
        return report(saved, amounts, previous, request)


def report(saved, amounts, previous, request):
    require(
        set(request) == {"v6", "inputs", "reset"}
        and type(request["reset"]) is bool
        and request["v6"] in ("portfolio", "sensitivity")
        and isinstance(request["inputs"], dict),
        "Invalid v6 operation.",
    )
    updates = request["inputs"]
    require(
        updates.keys() <= FIELDS
        and all(isinstance(x, str) and x.strip() for x in updates.values()),
        "Invalid assumption fields.",
    )
    sensitivity = request["v6"] == "sensitivity"
    require(
        ("effects_pp" if sensitivity else "grid_pp") not in updates,
        "Separate comparison and sensitivity inputs.",
    )
    state = {} if request["reset"] else previous.copy()
    state.update(updates)
    if state.get("deal_value_usd") == "csv":
        del state["deal_value_usd"]
    predictions = saved.get(WIN)
    require(
        predictions, "A saved 90-day win forecast is required. No inference was run."
    )
    probs = {}
    for p in predictions:
        key = str(p["data_row"])
        check(key.isdigit() and key not in probs)
        probs[key] = number(p["probability_class_1_pct"], 0, 100, 16)
    ids = sorted(probs, key=int)
    require(
        "deal_value_usd" in state or all(int(i) in amounts for i in ids),
        "Provide a common deal value or a CSV with amount_usd.",
    )
    values = {
        i: number(
            state["deal_value_usd"]
            if "deal_value_usd" in state
            else amounts.get(int(i))
        )
        for i in ids
    }
    margin = number(state["margin_pct"], 0, 100, 6) if "margin_pct" in state else None
    costs = mapping(state["cost_usd"], ids, number) if "cost_usd" in state else {}
    effects = mapping(state["effects_pp"], ids, pp) if "effects_pp" in state else {}
    grid = [pp(x) for x in state.get("grid_pp", "1,3,5,10,15,20").split(",")]
    require(
        1 <= len(grid) <= 20 and len(set(grid)) == len(grid),
        "Use 1 to 20 distinct sensitivity levels.",
    )
    require(
        len(ids) * (len(grid) if sensitivity else 1) <= 100,
        "Report too large. Use fewer sensitivity levels or a smaller synthetic file.",
    )
    lines = [
        "**Sensitivity analysis**"
        if sensitivity
        else "**Hypothetical portfolio comparison**",
        "",
        ("Common deal override" if "deal_value_usd" in state else "CSV deal values")
        + " · Saved win forecasts · Margin "
        + (fmt(margin) + "%" if margin is not None else "unspecified"),
    ]
    table(
        lines,
        ["Row", "Deal value", "Win forecast", "Forecast revenue", "Assignment cost"],
        [
            [
                i,
                usd(values[i]),
                fmt(probs[i]) + "%",
                usd(values[i] * probs[i] / 100),
                usd(costs.get(i)),
            ]
            for i in ids
        ],
    )
    missing = [
        name
        for name, absent in [
            ("margin (%)", margin is None),
            ("assignment cost ($)", not costs),
            ("assumed uplift (pp)", not sensitivity and not effects),
        ]
        if absent
    ]
    if missing:
        lines.append("No ranking yet. Please supply " + ", ".join(missing) + ".")
    elif sensitivity:
        limits, thresholds, maxima = [], {}, {}
        for i in ids:
            rate = values[i] * margin / 10000
            cost = costs[i]
            room = 100 - probs[i]
            peak = scenario(values[i], probs[i], room, margin, cost)
            check(peak[0] == 100 and peak[3] == room * rate - cost)
            maxima[i] = peak[3]
            threshold = "Never"
            if rate or not cost:
                exact = Fraction(cost) / Fraction(rate) if rate else Fraction(0)
                thresholds[i] = exact
                threshold = format(
                    (cost / rate if rate else D(0)).quantize(
                        D(".0001"), rounding=ROUND_HALF_UP
                    ),
                    "f",
                )
                check(abs(Fraction(threshold) - exact) <= Fraction(1, 20000))
                check((exact <= Fraction(room)) == (peak[3] >= 0))
            limits.append(
                [
                    i,
                    usd(rate),
                    threshold,
                    fmt(room),
                    usd(peak[2]),
                    usd(peak[3]),
                    "Yes" if peak[3] > 0 else "No",
                ]
            )
        table(
            lines,
            [
                "Row",
                "Contribution/pp",
                "Break-even pp (approx.)",
                "Max pp",
                "Max contribution",
                "Max profit",
                "Profit possible?",
            ],
            limits,
        )

        def leaders(data, best):
            return ", ".join(
                i for i in ids if i in data and data[i] == best(data.values())
            )

        if thresholds:
            lines.append(
                "Lowest break-even threshold (row) — " + leaders(thresholds, min) + "."
            )
        lines.append(
            "Highest theoretical profit ceiling (row) — " + leaders(maxima, max) + "."
        )
        lines.append(
            "Break-even uses cost divided by contribution per pp before rounding. A threshold beyond max pp is unreachable."
        )
        lines.append(
            "The ceiling assumes a 100% win probability. It does not estimate achievable uplift."
        )
    if not missing:
        rows, decisions = [], []
        for level in grid if sensitivity else [None]:
            scores = {"Unassigned": D(0)}
            for i in ids:
                effect = level if sensitivity else effects[i]
                result = scenario(values[i], probs[i], effect, margin, costs[i])
                prefix = [fmt(effect), "Row " + i]
                if result is None:
                    rows.append(prefix + ["Infeasible", "—", "—", "—", "—"])
                    continue
                adjusted, revenue, contribution, profit = result
                scores["Row " + i] = cents(profit)
                rows.append(
                    prefix
                    + [
                        fmt(adjusted) + "%",
                        usd(revenue),
                        usd(contribution),
                        usd(costs[i]),
                        usd(profit),
                    ]
                )
            best = max(scores.values())
            winners = [k for k, v in scores.items() if v == best]
            check(
                best >= 0
                and all(v < best for k, v in scores.items() if k not in winners)
            )
            ranked = sorted(
                (v for k, v in scores.items() if k != "Unassigned"), reverse=True
            )
            gap = usd(ranked[0] - ranked[1]) if len(ranked) > 1 else "—"
            decisions.append(
                [
                    fmt(level) if sensitivity else "Current",
                    " / ".join(winners),
                    usd(best),
                    gap,
                ]
            )
        rows.append(["—", "Unassigned", "Unchanged"] + ["$0.00"] * 4)
        table(
            lines,
            [
                "Effect pp",
                "Option",
                "Adjusted win",
                "Δ revenue",
                "Δ contribution",
                "Cost",
                "Δ profit",
            ],
            rows,
        )
        table(
            lines,
            [
                "Scenario (pp)",
                "Best option(s)",
                "Best Δ profit",
                "Gap between top two assignments",
            ],
            decisions,
        )
        lines.extend(
            [
                "One optional architect. All deals remain, with no spillovers. Unassigned earns $0 incremental profit in every scenario.",
                "Δ revenue = value × effect in pp / 100. Δ contribution = Δ revenue × margin percentage / 100. Δ profit = Δ contribution less cost.",
                "Only adjusted probabilities from 0% through 100% are feasible. Rankings compare profits rounded to cents. Baseline forecasts cannot break a tie.",
            ]
        )
    if not missing and not sensitivity:
        lines.append(
            "A higher win forecast alone does not justify spending. The assumed change in win probability determines added revenue for each deal."
        )
    lines.extend(
        [
            "",
            "Synthetic, unvalidated forecasts. Effects are assumptions. Probability headroom does not establish intervention effectiveness.",
        ]
    )
    return state, {
        "finance_version": 6,
        "inference": False,
        "answer_markdown": "\n".join(lines),
    }
