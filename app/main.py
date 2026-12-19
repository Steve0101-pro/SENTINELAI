from contextlib import asynccontextmanager

from fastapi import FastAPI, Response, status

from app.api.routes.monitoring import router as monitoring_router
from app.api.routes.prediction import is_ready, router
from app.db.session import init_db


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="SentinelAI ULB Fraud Prediction API",
    version="2.0.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
def readiness(response: Response) -> dict[str, str]:
    if not is_ready():
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"status": "not_ready"}
    return {"status": "ready"}


app.include_router(router)
app.include_router(monitoring_router)
