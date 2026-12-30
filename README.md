# Sales Motion Advisor 2

When I was a data scientist supporting technical sales, one of the things I worked on was figuring out which technical activities made sense for a given opportunity. Should we run a workshop, build a custom demo or move forward with a proof of concept?

I wanted to take that a step further. Say two sellers need the same solution architect this week and we can only support one of them. **Which deal would actually benefit more from having the architect involved?**

I built Sales Motion Advisor 2 to let a seller work through that decision in IBM watsonx Orchestrate. TabPFN v4 estimates the probability of winning each deal within 90 days. The seller can then test how the decision changes depending on how much they think the architect can help and what the engagement will cost.

[Run the demo](docs/demo.md) · [Read the submission](docs/submission.md) · [Inspect the CSV](examples/advisor2_sales.csv) · [Connect watsonx Orchestrate](orchestrate/README.md) · [Explore the benchmark](BENCHMARK.md)

## When would I back the deal with a 5.59% win probability?

In my [synthetic example](examples/advisor2_sales.csv), row 101 is worth $410,000 and has a 91.74% predicted chance of winning. Row 102 is worth $215,000 and comes in at 5.59%.

If I’m looking at the pipeline, row 101 is the deal I’d expect to win. If I’m deciding where to spend $10,000 of technical sales time, I’d want to know whether we’d win that deal anyway.

I kept the contribution margin at 60% and ran three scenarios against the same forecasts. The amounts below are expected incremental profit compared with leaving the architect unassigned ($0).

| Scenario | Row 101 | Row 102 | Best assignment |
|---|---:|---:|---|
| Each assignment costs $10,000 and adds 5 percentage points | **+$2,300** | −$3,550 | Row 101 |
| Effects change to 1 and 15 points, respectively | −$7,540 | **+$9,350** | Row 102 |
| Keep those effects and change costs to $2,000 and $20,000 | **+$460** | −$650 | Row 101 |

The second scenario is the one I find most interesting. Suppose the first customer just needs a final technical review and the second wants to see their use case working before they’ll move forward. I assumed the review would add one percentage point to the first deal’s win probability and the demo would add 15 points to the second.

Under those assumptions, I’d support row 102. That’s **$9,350 in expected incremental profit** versus doing nothing, or **$16,890 more than assigning the architect to row 101**. When I change the cost of delivering the demo to $20,000 and the review to $2,000, I’d go back to row 101.

I supplied those changes in win probability. They’re assumptions you can challenge in the conversation. TabPFN didn’t estimate the effect of assigning an architect.

## Verify the example offline

Use Python 3.11–3.14 with a compatible CatBoost wheel. Run from this directory in a fresh virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python replay.py
```

The replay sends the sample through an in-process FastAPI client. It substitutes the two recorded scores for hosted inference, exercises the session API, and checks the recommendations, threshold calculations, invalid inputs and state retention. Expect a final line beginning with `PASS`. No IBM account, hosted model call or real API key is needed for this path. Run without Python's optimisation flag so assertions stay active.

For the separate synthetic opportunity benchmark and API tests, run

```bash
python generate_data.py
python -m unittest discover -s tests -v
```

## Architecture

![Sales Motion Advisor 2 architecture with watsonx Orchestrate, Cloudflare, FastAPI, hosted TabPFN and the financial engine](docs/architecture.png)

[Editable SVG](docs/architecture.svg) · [Setup and tool mapping](orchestrate/README.md) · [Timed rehearsal guide](docs/demo.html) (download and open locally)

| Component | Responsibility |
|---|---|
| [Orchestrate tools](orchestrate/) | Upload one CSV, select a target, retrieve forecasts, compare assignments and run sensitivity analysis |
| [API](api.py) and [CSV validation](csv_endpoint.py) | Check bearer credentials, validate the schema and call the hosted model for the selected target |
| [Session store](csv_sessions.py) | Keep uploaded data, saved predictions and scenario inputs in memory for 30 minutes per conversation |
| [Financial engine](finance_v6.py) | Apply decimal arithmetic, probability bounds, break-even checks and cent-rounded rankings |
| [Benchmark](BENCHMARK.md) | Compare TabPFN, CatBoost and logistic regression across seven training sizes on a separate simulator |

## How the comparison works

**Incremental profit = deal value × (assumed change in percentage points ÷ 100) × margin fraction − assignment cost.**

- Each option retains every deal and assigns at most one architect. The example assumes no spillovers. A tie stays a tie.
- A forecast constrains the allowed effect. With a 91.74% forecast, an increase above 8.26 points is infeasible. The engine omits its profit and excludes the option from ranking.
- Break-even compares an assignment with spending nothing. Beating another assignment requires exceeding that option’s profit. The grid tests common effects and does not solve exact crossover thresholds.
- The CSV endpoint rounds forecasts to two decimals. The saved forecasts serve as scenario references. Historical data alone cannot establish the untreated outcome.
- One server process holds the sessions. A restart clears them. Hosted prediction can consume credits. Use only synthetic data and review tool traces before relying on the agent's rendering.

## How this relates to the original benchmark

I started with a separate question. If a model is better at predicting wins, does it also do a better job of recommending the next technical activity?

In the [benchmark](BENCHMARK.md), TabPFN had the highest ROC-AUC at all seven training sizes. Its recommendations had the highest simulated expected win rate at four. CatBoost led at the other three. That difference is why I wanted to evaluate the decision separately from the forecast.

The [notebook](notebooks/sales_recommendation_benchmark.ipynb) and [results](results/learning_curve_summary.csv) cover a separate simulation with one random seed. They don’t validate the staffing assumptions in this demo.

I built this independently with synthetic data. No customer records or proprietary employer code were used. [Credits and development notes](BENCHMARK.md#credits)
