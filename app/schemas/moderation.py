from typing import List, Optional
from pydantic import BaseModel, Field


class ModerationData(BaseModel):
    """Data payload for content moderation result."""
    isAppropriate: bool = Field(description="Whether the content is safe and appropriate")
    decision: str = Field(description="APPROVED | FLAGGED_FOR_REVIEW | REJECTED")
    safetyScore: float = Field(default=1.0, ge=0.0, le=1.0, description="Safety confidence score (0.0 - 1.0)")
    violationCategories: List[str] = Field(default_factory=list, description="List of detected violation categories")
    toxicKeywordsFound: List[str] = Field(default_factory=list, description="List of specific toxic or offensive keywords found")
    reasons: List[str] = Field(default_factory=list, description="Detailed explanation of violations in Vietnamese")
    suggestedAction: str = Field(default="ALLOW", description="ALLOW | REQUIRE_EDIT | ADMIN_REVIEW | BLOCK")
    userFriendlyMessage: str = Field(default="", description="Friendly guidance message to display to the user")


class ModerationResponse(BaseModel):
    """API Response model for content moderation."""
    success: bool = True
    message: str = "Content moderation completed"
    data: ModerationData
