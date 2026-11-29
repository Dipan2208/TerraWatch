
from fastapi import FastAPI

from backend.app.api.rainfall import router as rainfall_router


app = FastAPI(
    title="TerraWatch API",
    description=(
        "Environmental risk intelligence API "
        "for rainfall-risk analysis across sampled "
        "locations in Andhra Pradesh."
    ),
    version="1.0.0",
)

app.include_router(rainfall_router)


@app.get("/")
def root():
    return {
        "project": "TerraWatch",
        "message": "TerraWatch API is running.",
        "status": "online",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "TerraWatch Backend",
    }
