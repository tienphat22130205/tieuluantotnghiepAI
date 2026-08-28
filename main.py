import logging
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.routes.generate import router as generate_router
from app.routes.moderate import router as moderate_router
from app.routes.search import router as search_router

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="AI Content Generator",
    description="AI service for generating social media content from images using Google Gemini",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS middleware - allow Node.js backend & frontend to call this service
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routes
app.include_router(generate_router)
app.include_router(moderate_router)
app.include_router(search_router)


@app.get("/health", tags=["Health"])
async def health_check():
    """Health check endpoint for monitoring."""
    return {
        "status": "healthy",
        "service": "ai-content-generator",
        "model": settings.GEMINI_MODEL,
        "version": "1.0.0",
    }


@app.on_event("startup")
async def startup_event():
    """Validate configuration on startup."""
    logger.info("=" * 50)
    logger.info("AI Content Generator Service Starting...")
    logger.info(f"Model: {settings.GEMINI_MODEL}")
    logger.info(f"Backend URL: {settings.BACKEND_URL}")
    logger.info(f"Request Timeout: {settings.REQUEST_TIMEOUT}s")
    logger.info("=" * 50)

    if not settings.GEMINI_API_KEY or settings.GEMINI_API_KEY == "your_gemini_api_key_here":
        logger.warning(
            "⚠️  GEMINI_API_KEY is not configured! "
            "Set it in .env file. Get key at: https://aistudio.google.com/apikey"
        )
    else:
        logger.info("✅ GEMINI_API_KEY is configured")


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", settings.PORT))
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=port,
        reload=True,
        log_level="info",
    )
