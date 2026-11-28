import logging

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import JSONResponse

from app.schemas.generate import (
    GenerateContentRequest,
    GenerateContentResponse,
    ErrorDetail,
)
from app.services.gemini_service import get_gemini_service, GeminiServiceError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["Content Generation"])


def _validate_generation_options(language: str, tone: str, length: str, num_captions: int) -> None:
    if language not in {"vi", "en"}:
        raise GeminiServiceError("INVALID_LANGUAGE", "language must be 'vi' or 'en'")
    if tone not in {"fun", "chill", "professional"}:
        raise GeminiServiceError("INVALID_TONE", "tone must be one of: fun, chill, professional")
    if length not in {"short", "medium", "long"}:
        raise GeminiServiceError("INVALID_LENGTH", "length must be one of: short, medium, long")
    if num_captions < 1 or num_captions > 3:
        raise GeminiServiceError("INVALID_NUM_CAPTIONS", "numCaptions must be between 1 and 3")


@router.post(
    "/generate-content",
    response_model=GenerateContentResponse,
    summary="Generate AI content from image",
    description="Analyze an image and generate social media captions, hashtags, and alt text using Google Gemini AI.",
    responses={
        200: {"description": "Content generated successfully"},
        400: {"description": "Invalid request (bad image URL, etc.)"},
        500: {"description": "AI service error"},
    },
)
async def generate_content(request: GenerateContentRequest):
    """
    Generate social media content from one or more images.

    Flow:
    1. Download image(s) from imageUrl or imageUrls
    2. Build prompt based on language, tone, length params (single vs multi-image)
    3. Send to Gemini API for analysis
    4. Parse and return structured response with imageAnalysis (for multi-image)
    """
    try:
        service = get_gemini_service()

        image_urls = request.get_all_image_urls()

        data = await service.generate_content(
            image_urls=image_urls,
            language=request.language,
            tone=request.tone,
            length=request.length,
            include_hashtags=request.includeHashtags,
            num_captions=request.numCaptions,
        )

        return GenerateContentResponse(success=True, data=data)

    except GeminiServiceError as e:
        logger.warning(f"Gemini service error: [{e.code}] {e.message}")

        # Map error codes to HTTP status codes
        status_map = {
            "INVALID_IMAGE_URL": 400,
            "INVALID_IMAGE_TYPE": 400,
            "INVALID_IMAGE_FORMAT": 400,
            "IMAGE_TOO_LARGE": 400,
            "CONTENT_MODERATION": 422,
            "AI_PARSE_ERROR": 502,
            "AI_SERVICE_ERROR": 502,
            "TIMEOUT": 504,
            "RATE_LIMITED": 429,
        }
        status_code = status_map.get(e.code, 500)

        return JSONResponse(
            status_code=status_code,
            content=GenerateContentResponse(
                success=False,
                error=ErrorDetail(code=e.code, message=e.message),
            ).model_dump(),
        )

    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content=GenerateContentResponse(
                success=False,
                error=ErrorDetail(
                    code="INTERNAL_ERROR",
                    message="An unexpected error occurred",
                ),
            ).model_dump(),
        )


@router.post(
    "/generate-content-upload",
    response_model=GenerateContentResponse,
    summary="Generate AI content from uploaded image files",
    description="Generate social media content from one or more uploaded image files via multipart/form-data.",
    responses={
        200: {"description": "Content generated successfully"},
        400: {"description": "Invalid request (invalid image file, bad params, etc.)"},
        500: {"description": "AI service error"},
    },
)
async def generate_content_upload(
    images: list[UploadFile] = File(..., description="One or more image files (max 10)"),
    language: str = Form(default="vi"),
    tone: str = Form(default="chill"),
    length: str = Form(default="medium"),
    includeHashtags: bool = Form(default=True),
    numCaptions: int = Form(default=3),
):
    """Generate content from uploaded files for BE -> AI direct integration."""
    try:
        if len(images) == 0:
            raise GeminiServiceError("NO_IMAGES", "At least one image file is required")
        if len(images) > 10:
            raise GeminiServiceError("TOO_MANY_IMAGES", "Maximum 10 images are allowed")

        _validate_generation_options(language, tone, length, numCaptions)

        service = get_gemini_service()
        data = await service.generate_content_from_uploads(
            upload_files=images,
            language=language,
            tone=tone,
            length=length,
            include_hashtags=includeHashtags,
            num_captions=numCaptions,
        )

        return GenerateContentResponse(success=True, data=data)

    except GeminiServiceError as e:
        logger.warning(f"Gemini service error: [{e.code}] {e.message}")

        status_map = {
            "NO_IMAGES": 400,
            "TOO_MANY_IMAGES": 400,
            "INVALID_LANGUAGE": 400,
            "INVALID_TONE": 400,
            "INVALID_LENGTH": 400,
            "INVALID_NUM_CAPTIONS": 400,
            "INVALID_IMAGE_TYPE": 400,
            "INVALID_IMAGE_FORMAT": 400,
            "IMAGE_TOO_LARGE": 400,
            "CONTENT_MODERATION": 422,
            "AI_PARSE_ERROR": 502,
            "AI_SERVICE_ERROR": 502,
            "TIMEOUT": 504,
            "RATE_LIMITED": 429,
        }
        status_code = status_map.get(e.code, 500)
        logger.info(f"Upload endpoint mapped error to status: {status_code}")

        return JSONResponse(
            status_code=status_code,
            content=GenerateContentResponse(
                success=False,
                error=ErrorDetail(code=e.code, message=e.message),
            ).model_dump(),
        )

    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content=GenerateContentResponse(
                success=False,
                error=ErrorDetail(
                    code="INTERNAL_ERROR",
                    message="An unexpected error occurred",
                ),
            ).model_dump(),
        )
