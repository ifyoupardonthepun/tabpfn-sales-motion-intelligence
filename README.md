## Project Background

This project was inspired by a predictive sales intelligence solution I developed during my time as a Data Scientist within IBM's Americas Technical Sales organisation. The original solution leveraged historical enterprise sales data, predictive modelling and time-series forecasting to recommend sequences of technical engagements designed to improve sales outcomes.

This independent implementation revisits the same business problem using TabPFN, a tabular foundation model, and IBM watsonx Orchestrate. It extends the investigation through comparative model benchmarking, next-best-action recommendations, interactive scenario simulation and the evaluation of decision quality using known simulated outcomes.

All data is synthetically generated. No proprietary code, customer information or internal datasets have been used. This project is independent of IBM and Prior Labs and does not imply an official partnership or endorsement.

## Sales Motion Intelligence

**Which technical engagement should a seller choose next?** This project compares six actions for a B2B sales opportunity and tests whether the model that best predicts wins also makes the best recommendations.

**TabPFN v4 led on ROC-AUC at all seven training sizes. It led on simulated recommendation quality at four.** CatBoost chose actions with higher average simulated win probabilities at 100, 250 and 8,000 training rows.

[Explore the notebook](notebooks/sales_recommendation_benchmark.ipynb) · [View all 21 results](results/learning_curve_summary.csv) · [Try the API](#try-the-api) · [Connect the agent](orchestrate/README.md)

![Training size versus logged-action ROC-AUC and simulated win rate for each model](results/learning_curve.png)

This independent proof of concept uses fictional opportunities and a simulator with known action probabilities. It contains no customer records or employer data. The results measure performance in the simulation. Real sales impact remains untested.

## A decision where the models disagree

Consider a $137,246 manufacturing opportunity in discovery. The seller has already held an architecture session and worked on an MVP. The model evaluates Workshop, Architecture, MVP, Custom Demo, Proof of Value and Wait for this same deal.

| Action | TabPFN v4 prediction | CatBoost prediction | Simulator probability |
|---|---:|---:|---:|
| Workshop | **64.99%** | 55.53% | **48.00%** |
| Custom Demo | 58.83% | **59.03%** | 38.23% |
| Architecture | 39.47% | 47.65% | 42.07% |
| Wait | 32.03% | 24.17% | 32.74% |
| MVP | 26.74% | 35.76% | 25.16% |
| Proof of Value | 23.75% | 33.56% | 18.69% |

The table shows one recorded inference example for synthetic opportunity `SYN-00001846` at 500 training rows. TabPFN chose the simulator’s best action while overestimating its probability by about 17 percentage points. This distinction matters when a team uses the ranking to schedule a workshop and the probability to forecast revenue.

## Benchmark results

Each row compares the same 2,000 held-out opportunities. Expected win rate is the mean **simulator probability** for the action each model chose. Higher is better. The last column shows the difference between TabPFN and CatBoost in percentage points, calculated before rounding.

| Training rows | Logistic regression | CatBoost | TabPFN v4 | Difference (pp) |
|---:|---:|---:|---:|---:|
| 100 | 47.00% | **48.06%** | 47.22% | −0.84 |
| 250 | 47.00% | **52.93%** | 51.92% | −1.01 |
| 500 | 49.48% | 54.96% | **59.48%** | +4.52 |
| 1,000 | 49.48% | 54.60% | **56.98%** | +2.38 |
| 2,000 | 51.74% | 57.12% | **59.17%** | +2.05 |
| 4,000 | 51.74% | 58.49% | **59.65%** | +1.16 |
| 8,000 | 49.48% | **59.61%** | 59.30% | −0.31 |

A uniform random action scores **46.62%**. A selector that knows the simulator probabilities scores **60.22%**. At 8,000 rows TabPFN scored 0.7065 ROC-AUC versus 0.6955 for CatBoost, even as CatBoost edged ahead on expected win rate.

### How the comparison works

1. **Generate opportunities.** The default simulation uses seed 42, 12,000 deals and 46,901 prior or decision-day events. Each deal has one decision. The logged action is randomised uniformly. Buyer intent is latent and readiness is a noisy proxy.
2. **Split in time.** The full 90-day outcome window must end before January 1, 2025 for training. Test decisions occur on or after that date. Seven nested training samples share a fixed test population. See the [split audit](results/split_audit.csv).
3. **Predict outcomes.** Fit on the logged action and the observed 90-day win label. Evaluate the logged action using ROC-AUC, average precision (stored as `pr_auc`), log loss and Brier score. TabPFN led on all four metrics at every size in this run.
4. **Evaluate decisions.** Score six copies of each deal, varying only the proposed action. Select the highest prediction. Look up the simulator probability for that choice. Regret is the average gap to the best available simulator probability, in percentage points. The simulator table is excluded from model features.

The experiment scores 252,000 candidate rows across 21 model-size combinations. These are repeated evaluations of the same 2,000 test deals.

## Run locally

Use Python 3.11–3.14 with a compatible CatBoost wheel. The local replay was checked on Python 3.14 with NumPy 2.5.5, pandas 2.3.3, scikit-learn 1.9.0 and CatBoost 1.2.10. From the repository root on macOS or Linux, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python generate_data.py
python benchmark.py --train-rows 500 --test-rows 2000
python run_curve.py
python -m unittest discover -s tests -v
```

The default run uses logistic regression and CatBoost locally. It requires no API key. The generator creates four CSVs under `data/`. The single-size command writes `results.json` and the curve writes `runs/curve_42_local.csv`. Both are ignored by Git. The original benchmark stays in `results/`.

To explore the recorded results without generating data, open the notebook on GitHub. To run it interactively, install JupyterLab with `python -m pip install jupyterlab` and start `jupyter lab`. The final replay cells skip fitting if the data is absent.

### Optional hosted TabPFN run

The hosted client sends training features, labels and candidate features to Prior Labs. Use only generated data. Inference may consume credits. The original hosted results are included so readers can inspect them without an account.

```bash
python -m pip install -r requirements-hosted.txt
# Set TABPFN_TOKEN in your shell using your preferred secret manager.
python benchmark.py --train-rows 500 --test-rows 2000 --quote-only
python benchmark.py --train-rows 500 --test-rows 2000 --models logistic catboost tabpfn
# Optional additional run across all seven sizes
python run_curve.py --hosted
```

The quote covers the selected size only. The benchmark CLI reads the shell environment. The FastAPI application also reads a local .env file. Timing includes fitting and batch prediction and can vary with hardware, network and hosted model changes.

## Try the API

After generating the data, set a fresh demo credential and start the local server. Port 8088 avoids conflicts with an existing service on port 8000.

```bash
export SALES_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
python -m uvicorn api:app --host 127.0.0.1 --port 8088 &
SERVER_PID=$!
```

Once Uvicorn reports startup, run these commands in the same shell.

```bash
curl -fsS http://127.0.0.1:8088/health
curl -fsS -H "Authorization: Bearer $SALES_API_KEY" \
  'http://127.0.0.1:8088/recommend?opportunity_id=SYN-00001846&model=catboost'
kill "$SERVER_PID"
```

The CatBoost example ranks Custom Demo first at about 59%. For the full integration, install the hosted dependencies and configure the variables in [.env.example](.env.example). Keep the local .env file private. The live recommendation service defaults to 500 training rows. Benchmark queries read the saved results and never retrain the service.

## How the agent works

```mermaid
flowchart TD
    A["Seller"] --> B["watsonx Orchestrate"]
    B --> C["Five authenticated OpenAPI tools"]
    C --> D["Cloudflare Worker"]
    D --> E["VPC service and named tunnel"]
    E --> F["FastAPI"]
    F --> G["Opportunity snapshots"]
    F --> H["Six-action scoring"]
    F --> I["Saved benchmark results"]
```

The agent extracts the request and presents tool results. Python computes the rankings. The [integration guide](orchestrate/README.md) includes the V3 contract, example agent instructions and an optional Worker template. The [SQL example](feature_history.sql) shows how to count only events preceding a decision.

### Inference, caching and API usage

When a seller requests a new TabPFN recommendation, the service scores all six actions in one `predict_proba` batch. If the seller then asks for a model comparison, `/compare` can reuse that TabPFN result while CatBoost and logistic regression run locally. Opportunity lookups and saved benchmark queries require no model inference.

The [inference service](inference.py) keeps three in-memory caches per FastAPI worker. Each evicts its least recently used entry when full.

| Cache | Capacity per worker | Work saved on a hit |
|---|---:|---|
| `load_data()` | 1 dataset split | Reading and preparing the synthetic data |
| `get_model()` | 3 fitted models | Fitting the requested model again |
| `recommend()` | 256 recommendations | Scoring the six actions again, including any hosted prediction |

The recommendation key includes the opportunity ID, model and supplied scenario overrides. Changing the budget or stage in `/simulate` creates a different key. Repeating the same simulation on the same worker can reuse the result until eviction or restart. Starting a new chat leaves the worker’s caches intact.

**Observed usage.** In one test with 500 training rows, reported TabPFN usage increased by 12,000 credits between checks before and after a scenario simulation. This single observation does not establish a fixed cost per request. To measure usage, compare `get_api_usage()` before and after a new scenario, then repeat the identical request on the same worker. Keep other activity on the account idle during the test.

## Limits and next experiments

- One simulator seed and one test cohort give point estimates. The 0.31-point gap at 8,000 rows may reflect sampling variation. Repeat across independent datasets and estimate paired uncertainty.
- The logistic baseline has additive action effects. Without action-by-context interactions it tends to choose the same action for every deal. An interaction-aware baseline would test how much this matters.
- The simulator defines the action effects. Real sales teams choose engagements strategically, creating selection bias. The generator supports a separate confounded scenario through `--logging confounded`. Keep that experiment in a separate output directory.
- The ranking optimises win probability without accounting for staff time, delivery costs or capacity. Validate a cost-aware policy in a controlled pilot before making revenue claims.

## Credits

This project is independently developed and built using the following technologies:

- **[Prior Labs – TabPFN-4](https://priorlabs.ai/blog-posts/tabpfn-4):** Tabular foundation model used for predictive benchmarking, next-best-action recommendations and scenario simulation. Inference is performed through the Prior Labs hosted API using the [TabPFN Python client](https://github.com/PriorLabs/tabpfn-client), subject to [Prior Labs' Terms of Service](https://priorlabs.ai/general-terms-and-conditions).
- **[IBM watsonx Orchestrate](https://www.ibm.com/products/watsonx-orchestrate):** Agentic AI interface for natural-language opportunity analysis, model comparison and sales recommendations.
- **[CatBoost](https://github.com/catboost/catboost) and [scikit-learn](https://github.com/scikit-learn/scikit-learn):** Comparative machine learning baselines.
- **[FastAPI](https://github.com/fastapi/fastapi):** REST API for model inference, opportunity analysis and scenario simulation.
- **[Cloudflare](https://www.cloudflare.com/):** API connectivity and secure tunnel infrastructure.


All datasets, simulation logic, benchmarking methodology, recommendation workflows and integration architecture were independently developed for this project. No proprietary company or customer data was used.

This project is not affiliated with, sponsored by or endorsed by Prior Labs or IBM.

### AI-Assisted Development

OpenAI GPT-6.2 Sol and Anthropic Claude Sonnet were used as development assistants for debugging, synthetic data generation and README refinement.

The project direction, experimental design, benchmarking methodology, architectural decisions and interpretation of results were guided and reviewed by the author. AI-assisted outputs were reviewed and validated as part of the development process.