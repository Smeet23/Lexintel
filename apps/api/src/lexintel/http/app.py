"""Build the LexIntel HTTP application."""

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from lexintel.chat.routes import router as chat_router
from lexintel.config import get_settings
from lexintel.db import ping
from lexintel.documents.routes import router as documents_router
from lexintel.errors import AppError
from lexintel.http.schemas import Health
from lexintel.matters.routes import router as matters_router
from lexintel.metadata.routes import router as metadata_router


async def _app_error(request: Request, error: AppError) -> JSONResponse:
    return JSONResponse({"detail": error.detail}, status_code=error.status_code)


def create_app() -> FastAPI:
    app = FastAPI(title="LexIntel")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(get_settings().cors_origins),
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        allow_headers=["Content-Type"],
    )
    app.add_exception_handler(AppError, _app_error)

    @app.get("/health", response_model=Health)
    def health():
        ping()
        return {"status": "ok"}

    for router in (matters_router, documents_router, metadata_router, chat_router):
        app.include_router(router)
    return app


app = create_app()
