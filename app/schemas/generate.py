from typing import Optional, Literal
from pydantic import BaseModel, Field, field_validator, model_validator


# ==================== REQUEST ====================

class GenerateContentRequest(BaseModel):
    """Request body for content generation endpoint.

    Supports both single image (imageUrl) and multiple images (imageUrls).
    - If imageUrl is provided: analyze single image
    - If imageUrls is provided: analyze multiple images together
    - At least one of imageUrl or imageUrls must be provided
    """

    imageUrl: Optional[str] = Field(
        default=None,
        description="URL of a single image to analyze",
        examples=["https://example.com/photo.jpg"],
    )
    imageUrls: Optional[list[str]] = Field(
        default=None,
        description="List of image URLs to analyze together (max 10)",
        examples=[["https://example.com/photo1.jpg", "https://example.com/photo2.jpg"]],
    )
    language: Literal["vi", "en"] = Field(
        default="vi",
        description="Language for generated content",
    )
    tone: Literal["fun", "chill", "professional"] = Field(
        default="chill",
        description="Tone/style of the caption",
    )
    length: Literal["short", "medium", "long"] = Field(
        default="medium",
        description="Desired caption length",
    )
    includeHashtags: bool = Field(
        default=True,
        description="Whether to generate hashtags",
    )
    numCaptions: int = Field(
        default=3,
        ge=1,
        le=3,
        description="Number of caption variants (1-3)",
    )

    @model_validator(mode="after")
    def validate_at_least_one_image(self):
        """Ensure at least one of imageUrl or imageUrls is provided."""
        if not self.imageUrl and not self.imageUrls:
            raise ValueError("At least one of 'imageUrl' or 'imageUrls' must be provided")
        return self

    @field_validator("imageUrl")
    @classmethod
    def validate_image_url(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not v.startswith(("http://", "https://")):
            raise ValueError("imageUrl must be a valid HTTP/HTTPS URL")
        return v

    @field_validator("imageUrls")
    @classmethod
    def validate_image_urls(cls, v: Optional[list[str]]) -> Optional[list[str]]:
        if v is not None:
            if len(v) == 0:
                raise ValueError("imageUrls must not be an empty list")
            if len(v) > 10:
                raise ValueError("imageUrls must not exceed 10 images")
            for i, url in enumerate(v):
                if not url.startswith(("http://", "https://")):
                    raise ValueError(f"imageUrls[{i}] must be a valid HTTP/HTTPS URL")
        return v

    def get_all_image_urls(self) -> list[str]:
        """Get all image URLs as a flat list (works for both single and multi)."""
        if self.imageUrls:
            return self.imageUrls
        if self.imageUrl:
            return [self.imageUrl]
        return []


# ==================== RESPONSE ====================

class ImageAnalysis(BaseModel):
    """Analysis metadata for multi-image requests."""

    isCoherent: bool = Field(
        description="Whether all images share a common theme/topic",
    )
    themeDescription: str = Field(
        default="",
        description="Description of the common theme (if coherent) or note about different themes",
    )


class GenerateContentData(BaseModel):
    """Generated content data."""

    captions: list[str] = Field(
        description="List of caption variants",
    )
    hashtags: list[str] = Field(
        default_factory=list,
        description="List of hashtags",
    )
    altText: str = Field(
        default="",
        description="Short alt text for accessibility",
    )
    note: str = Field(
        default="Nội dung được tạo bởi AI dựa trên phân tích hình ảnh",
        description="Note about the generated content",
    )
    imageAnalysis: Optional[ImageAnalysis] = Field(
        default=None,
        description="Multi-image analysis (only present when multiple images are provided)",
    )


class ErrorDetail(BaseModel):
    """Error detail for error responses."""

    code: str = Field(description="Error code")
    message: str = Field(description="Human-readable error message")


class GenerateContentResponse(BaseModel):
    """Unified response wrapper."""

    success: bool
    data: Optional[GenerateContentData] = None
    error: Optional[ErrorDetail] = None
