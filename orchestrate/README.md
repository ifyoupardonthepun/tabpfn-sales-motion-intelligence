# Connect Sales Motion Advisor 2

To check the financial calculations without setting up an account, start with the [offline replay](../README.md#verify-the-example-offline).

For the full demo, you’ll need a private watsonx Orchestrate draft, a bearer connection, an HTTPS endpoint and hosted TabPFN access. The draft uses four Python tools and five OpenAPI operations.

## Start the API

From the repository root, activate the environment from the README. Export SALES_API_KEY and TABPFN_TOKEN from your secret manager, plus PUBLIC_API_URL and API_PORT for your deployment. Keep credentials outside version control. Use a separate key for the API and a provider token for hosted predictions.

```bash
python -m pip install -r requirements-hosted.txt
python generate_data.py
: "${SALES_API_KEY:?Set a random bearer key of at least 32 ASCII characters}"
: "${PUBLIC_API_URL:?Set your public HTTPS origin}"
: "${API_PORT:?Choose an unused port for the private service}"
python export_openapi.py
python -m uvicorn api:app --port "$API_PORT" --workers 1
```

Keep this process running. Use the same SALES_API_KEY in your private Orchestrate bearer connection. Preserve the key securely across restarts if you want to retain that connection. The model token stays on the host. The generated openapi_hackathon.json is ignored by Git.

## Route requests

Use a protected HTTPS origin that supports the five GET routes and POST /csv. The [Worker example](../cloudflare/index.ts) expects a VPC_SERVICE binding to the private service. Set API_ORIGIN to the private HTTP or HTTPS origin for the same service and port. Copy the Worker example into `src/index.ts` in your Worker project. Adapt the [configuration template](../cloudflare/cloudflare.config.example.ts) with your Worker name and private service ID, and connect the service through your named tunnel. An existing equivalent proxy can forward the same routes. The sample Worker requires Content-Length and text/csv for POST requests.

Check /health for reachability and confirm unauthenticated data requests fail. The API validates the bearer token. Restrict access to trusted testers, protect logs and set usage controls before making billable inference available. The prototype separates chat sessions. Use independent access controls before deploying it across tenants.

## Import nine tools

1. In the intended watsonx Orchestrate environment create a private bearer connection. The source templates use sales_motion_demo for the application ID. Copy the templates to the ignored directory below. In those copies only, replace the application ID if needed and replace https://sales-api.example.com with your bare HTTPS origin in all three modules. Never put credentials into source.

   ```bash
   mkdir -p .private
   cp orchestrate/csv_tools.py orchestrate/advisor2_*_v6.py .private/
   ```

2. Import openapi_hackathon.json into your draft with that connection. Select get_opportunity_hackathon, recommend_next_action_hackathon, compare_models_hackathon, simulate_scenario_hackathon and get_benchmark_results_hackathon.
3. With the Orchestrate ADK installed and authenticated, check the active environment and run the following from the root using the connection ID you configured.

```bash
orchestrate env list
APP_ID=sales_motion_demo
for module in csv_tools advisor2_portfolio_v6 advisor2_sensitivity_v6; do
  orchestrate tools import -k python -f ".private/$module.py" -r orchestrate/tool-requirements.txt -a "$APP_ID" || break
done
orchestrate tools list
```

4. Attach advisor2_upload and advisor2_dataset from csv_tools plus advisor2_portfolio_v6 and advisor2_sensitivity_v6. Exclude prior finance tools. Paste [the draft instructions](instructions.txt), save and start a new preview.
5. Run the [five demo prompts](../docs/demo.md) in order. Inspect tool inputs and responses. Expect one hosted prediction request and three portfolio comparisons. Status checks don’t run inference. A fresh hosted run may produce different scores.

For mocked tool checks, use the Python interpreter in your Orchestrate ADK environment to run `python orchestrate/check_tools.py`. Status, clear and finance calls do not run inference. Explicit consent is an agent-level rule. API callers with credentials must respect it independently.

## Test the boundaries

- Ask for break-even and sensitivity at 1, 3, 5, 10, 15 and 20 percentage points. Verify that infeasible comparisons show no profit. Repeat the prior portfolio with no changes and confirm effects were retained.
- Clear the dataset, then request a comparison. A new upload should be required. In-memory state expires 30 minutes after upload. Attachments and chat retention are separate.
- CSVs must be UTF-8 with a header, at least two supported features and one target. Use [the fixture](../examples/advisor2_sales.csv) as a template. The picker accepts up to 130,944 bytes. Prediction needs 20–1,000 labelled rows and 1–20 blank outcomes for the chosen target. Classification needs at least three examples of each class. Use amount_usd for CSV deal economics.
