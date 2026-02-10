from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_DIR = BASE_DIR / "storage" / "uploads"
DEBUG_DIR = BASE_DIR / "storage" / "debug"
RENDER_DIR = BASE_DIR / "storage" / "renders"
MAX_UPLOAD_SIZE_MB = 50
DEFAULT_PAGE_ZOOM = 2.0
ANALYSIS_ZOOM = 16.0
CORS_ORIGINS = ["http://localhost:5173", "http://localhost:5174", "http://localhost:3000"]

# Ensure dirs exist
for d in (UPLOAD_DIR, DEBUG_DIR, RENDER_DIR):
    d.mkdir(parents=True, exist_ok=True)
