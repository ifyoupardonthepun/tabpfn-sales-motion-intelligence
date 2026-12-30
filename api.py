import os
import secrets

from typing import Literal

from fastapi import FastAPI, Depends, HTTPException, Query

from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from inference import get_opportunity, recommend, compare_models, get_benchmark


# Initialize FastAPI
app = FastAPI(
    title="Sales Motion Intelligence",
    description=(
        "Enterprise sales recommendation engine "
        "powered by TabPFN and conventional ML models."
    ),
    version="1.0.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


# Authentication configuration
API_KEY = os.getenv("SALES_API_KEY", "")

if len(API_KEY) < 32 or not API_KEY.isascii():
    raise RuntimeError("SALES_API_KEY is too short")

security = HTTPBearer(auto_error=False)


def authenticate(credentials: HTTPAuthorizationCredentials = Depends(security)):
    if (
        credentials is None
        or not credentials.credentials.isascii()
        or not secrets.compare_digest(credentials.credentials, API_KEY)
    ):
        raise HTTPException(status_code=401, detail="Unauthorized")


auth = [Depends(authenticate)]


# Centralized error handling
def execute(function, *args, **kwargs):

    try:
        return function(*args, **kwargs)

    except KeyError:
        raise HTTPException(status_code=404, detail="Opportunity unavailable")

    except ValueError:
        raise HTTPException(
            status_code=400, detail="Invalid input or model configuration"
        )

    except Exception:
        raise HTTPException(status_code=502, detail="Prediction service unavailable")


# Health check
@app.get("/health", include_in_schema=False)
def health():

    return {
        "status": "healthy",
        "service": "Sales Motion Intelligence",
        "version": "1.0.0",
    }


# Tool 1: Retrieve opportunity
@app.get(
    "/opportunity",
    operation_id="get_opportunity",
    summary="Retrieve sales opportunity details",
    dependencies=auth,
)
def opportunity(opportunity_id: str = Query(..., pattern=r"^SYN-[0-9]{8}$")):
    """Retrieve synthetic opportunity characteristics
    and historical technical engagement information.
    """

    return execute(get_opportunity, opportunity_id)


# Tool 2: Generate recommendations
@app.get(
    "/recommend",
    operation_id="recommend_next_action",
    summary="Recommend the next technical sales activity",
    dependencies=auth,
)
def recommendation(
    opportunity_id: str = Query(..., pattern=r"^SYN-[0-9]{8}$"),
    model: Literal["tabpfn", "catboost", "logistic"] = "tabpfn",
):
    """Rank six technical engagements by their
    predicted probability of winning within 90 days.
    """

    return execute(recommend, opportunity_id, model)


# Tool 3: Compare predictive models
@app.get(
    "/compare",
    operation_id="compare_models",
    summary="Compare TabPFN, CatBoost and logistic regression",
    dependencies=auth,
)
def comparison(opportunity_id: str = Query(..., pattern=r"^SYN-[0-9]{8}$")):
    """Compare recommendations from three predictive
    models using the same opportunity characteristics.
    """

    return execute(compare_models, opportunity_id)


# Tool 4: Simulate hypothetical scenarios
@app.get(
    "/simulate",
    operation_id="simulate_scenario",
    summary="Evaluate hypothetical changes to a sales opportunity",
    dependencies=auth,
)
def simulation(
    opportunity_id: str = Query(..., pattern=r"^SYN-[0-9]{8}$"),
    amount_usd: float = Query(default=None, ge=1000, le=50000000),
    stage: Literal["Discovery", "Technical Evaluation", "Commercial Review"] = Query(
        default=None
    ),
    buyer_readiness: float = Query(default=None, ge=0, le=1),
    complexity: int = Query(default=None, ge=1, le=5),
):
    """Recalculate TabPFN recommendations after
    hypothetical changes to deal characteristics.

    Include all active hypothetical changes on
    every request.
    """

    return execute(
        recommend,
        opportunity_id,
        "tabpfn",
        amount_usd,
        stage,
        buyer_readiness,
        complexity,
    )


# Tool 5: Retrieve benchmark performance
@app.get(
    "/benchmark",
    operation_id="get_benchmark_results",
    summary="Retrieve historical predictive model benchmarks",
    dependencies=auth,
)
def benchmark_results(
    training_rows: Literal["100", "250", "500", "1000", "2000", "4000", "8000"] = "500"
):
    """Retrieve predictive performance, recommendation
    quality and policy regret for a given training size.
    """

    return {
        "training_rows": int(training_rows),
        "results": execute(get_benchmark, int(training_rows)),
        "disclaimer": ("Synthetic benchmark using a single random seed."),
    }

# Advisor 2 only. Keep separate from the five GET operations.
from csv_endpoint import router as csv_router
app.include_router(csv_router, dependencies=auth)
