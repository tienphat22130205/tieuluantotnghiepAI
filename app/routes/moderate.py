import logging
from typing import List, Optional
from fastapi import APIRouter, Depends, Form, HTTPException, UploadFile, File
from app.schemas.moderation import ModerationResponse
from app.services.gemini_service import GeminiService, GeminiServiceError, get_gemini_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["moderation"])


@router.post(
    "/moderate-content",
    response_model=ModerationResponse,
    summary="Moderate text and optional images for toxic content and safety policy violations",
)
async def moderate_content(
    text: str = Form(default=""),
    images: Optional[List[UploadFile]] = File(default=None),
    gemini_svc: GeminiService = Depends(get_gemini_service),
):
    """
    Check text and optional images against community safety standards.
    Detects TOXIC_LANGUAGE, HARASSMENT, HATE_SPEECH, SPAM_SCAM, SEXUAL, VIOLENCE, and ILLEGAL_GOODS.
    """
    try:
        pil_images = None
        if images:
            # Filter out empty files if any
            valid_files = [f for f in images if f.filename]
            if valid_files:
                pil_images = await gemini_svc.read_uploaded_images(valid_files)

        moderation_result = await gemini_svc.moderate_content(text=text, images=pil_images)

        return ModerationResponse(
            success=True,
            message="Kiểm duyệt nội dung hoàn tất",
            data=moderation_result,
        )

    except GeminiServiceError as e:
        logger.error(f"Gemini service error in moderation: {e.message}")
        raise HTTPException(status_code=400, detail={"code": e.code, "message": e.message})
    except Exception as e:
        logger.error(f"Unexpected error in moderation: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail={"code": "INTERNAL_ERROR", "message": str(e)})
