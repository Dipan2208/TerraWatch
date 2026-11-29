
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.rainfall import router as rainfall_router
from backend.app.core.config import settings
from backend.app.core.logging_config import setup_logging, get_logger


# Initialize application logging
setup_logging()

logger = get_logger(__name__)


app = FastAPI(
    title=settings.PROJECT_NAME,
    description=(
        "Environmental risk intelligence API "
        "for rainfall-risk analysis across sampled "
        "locations in Andhra Pradesh."
    ),
    version=settings.API_VERSION,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.CORS_ORIGINS),
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(rainfall_router)


@app.exception_handler(Exception)
async def global_exception_handler(
    request: Request,
    exception: Exception,
):
    logger.exception(
        "Unhandled application error | Path: %s",
        request.url.path,
        exc_info=exception,
    )

    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "message": "An unexpected internal server error occurred.",
        },
    )


@app.on_event("startup")
def application_startup():
    logger.info("TerraWatch API starting...")


@app.on_event("shutdown")
def application_shutdown():
    logger.info("TerraWatch API shutting down...")


@app.get("/")
def root():
    logger.info("Root endpoint accessed")

    return {
        "project": settings.PROJECT_NAME,
        "message": "TerraWatch API is running.",
        "status": "online",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "TerraWatch Backend",
    }
