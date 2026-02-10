from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.config import CORS_ORIGINS
from api.routers import documents, pages, analysis, redactions

app = FastAPI(title="PDF Redaction Analyzer", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(documents.router)
app.include_router(pages.router)
app.include_router(analysis.router)
app.include_router(redactions.router)


@app.get("/api/health")
async def health():
    return {"status": "ok"}
