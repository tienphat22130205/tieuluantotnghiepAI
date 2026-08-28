from typing import List, Optional
from pydantic import BaseModel, Field


class PostItemInput(BaseModel):
    id: str
    content: Optional[str] = ""
    author_name: Optional[str] = ""
    hashtags: Optional[List[str]] = []
    images: Optional[List[str]] = []
    created_at: Optional[str] = ""


class AISearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Từ khóa hoặc câu hỏi tìm kiếm của người dùng")
    posts: List[PostItemInput] = Field(default=[], description="Danh sách các bài viết ứng viên để phân tích")
    lang: str = Field(default="vi", description="Ngôn ngữ trả về (vi hoặc en)")


class AISearchData(BaseModel):
    overview: str = Field(..., description="Đoạn tóm tắt AI trả lời trực tiếp nhu cầu tìm kiếm của người dùng dựa trên bài viết")
    key_insights: List[str] = Field(default=[], description="Các điểm nổi bật / tóm tắt ý chính từ bài viết")
    suggested_keywords: List[str] = Field(default=[], description="Các từ khóa tìm kiếm liên quan gợi ý cho người dùng")
    ranked_post_ids: List[str] = Field(default=[], description="Danh sách ID bài viết sắp xếp theo mức độ liên quan ngữ nghĩa")


class AISearchResponse(BaseModel):
    success: bool = True
    data: AISearchData
    message: Optional[str] = "Phân tích tìm kiếm AI thành công"
