import logging
from fastapi import APIRouter, HTTPException

from app.schemas.search import AISearchRequest, AISearchResponse
from app.services.gemini_service import get_gemini_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/search", tags=["AI Search"])


@router.post(
    "/ai",
    response_model=AISearchResponse,
    summary="Phân tích tìm kiếm thông minh bằng AI",
    description="Nhận từ khóa tìm kiếm và các bài viết, tạo ra tóm tắt AI Overview, các ý chính và xếp hạng ngữ nghĩa.",
)
async def ai_search(request: AISearchRequest):
    """Handle AI Search & Overview request."""
    try:
        gemini_service = get_gemini_service()
        data = await gemini_service.analyze_and_rank_search(
            query=request.query,
            posts=request.posts,
            lang=request.lang,
        )
        return AISearchResponse(
            success=True,
            data=data,
            message="Phân tích tìm kiếm AI thành công",
        )
    except Exception as e:
        logger.error(f"Error during AI search analysis: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Lỗi phân tích AI Search: {str(e)}",
        )
