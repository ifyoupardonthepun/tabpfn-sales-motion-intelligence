# Connect a sales agent

The [sample specification](openapi.example.json) uses a nonfunctional example hostname. All five operations require HTTP Bearer authentication. Keep the hosted model credential on the API host.

| Operation | Route | Purpose |
|---|---|---|
| `get_opportunity_v3` | GET /opportunity | Retrieve a held-out synthetic deal |
| `recommend_next_action_v3` | GET /recommend | Score the original deal using tabpfn, catboost or logistic |
| `compare_models_v3` | GET /compare | Run all three models on the original deal |
| `simulate_scenario_v3` | GET /simulate | Override amount, stage, readiness or complexity for TabPFN |
| `get_benchmark_results_v3` | GET /benchmark | Read a saved training size |

## Optional deployment

1. Generate the default synthetic data. Install the hosted requirements. Set a strong random SALES_API_KEY of at least 32 ASCII characters and configure TABPFN_TOKEN on the host. Start FastAPI with `python -m uvicorn api:app --host 127.0.0.1 --port 8000` on an unused port.
2. For the optional [Worker](../cloudflare/index.ts), create a dedicated Cloudflare project with `cf init`. Copy the Worker to its src/index.ts and adapt [the config template](../cloudflare/cloudflare.config.example.ts) as cloudflare.config.ts. Bind VPC_SERVICE to a private HTTP service for 127.0.0.1 port 8000 using a named tunnel on the API host. Use an independent Worker name and your own service ID. If using another port, update both the binding target and Worker. The host must stay online.
3. Review access restrictions, usage limits and rate limiting before deployment. The Worker filters paths and checks the header format. FastAPI verifies the actual token. The public /health endpoint checks reachability only. Keep data synthetic, limit who can invoke billable tools and avoid recording authorization headers.
4. Set PUBLIC_API_URL to the HTTPS origin you control. Run `python export_openapi.py` from the repository root with the API key configured. The generated openapi_v3.json is ignored. Import it into a private watsonx Orchestrate draft, choose the five operations and configure the connection with SALES_API_KEY. Use a private credential scope. Never paste a token into agent instructions.
5. Confirm that anonymous opportunity requests return 401. Try an authenticated lookup followed by a local CatBoost recommendation. Enable hosted calls only after checking credits.

## Example agent instructions

Use get_opportunity_v3 for deal summaries. Retain the active opportunity ID until the seller changes deals. Use recommend_next_action_v3 for ranked actions, defaulting to tabpfn. Use compare_models_v3 only on the original deal. Forward all active hypothetical overrides to simulate_scenario_v3 on every turn and clear them on reset. The simulation endpoint is stateless.

Use get_benchmark_results_v3 once per requested size. Present the model, action and 90-day prediction. Distinguish predicted differences from causal uplift. Use the tool percentages as returned. Never invent feature explanations, company details or missing scores. If a tool fails, report the unavailable result. Label each recommendation as a synthetic example.

## Example conversation

- “Summarize SYN-00001846 and rank the six next actions.”
- “Would CatBoost choose the same engagement?”
- “What changes if the budget reaches $750,000 and the seller moves to technical evaluation?”
- “Compare the benchmark at 500 and 8,000 training rows. Did the best predictor choose the best actions?”
