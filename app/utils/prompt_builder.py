"""
Prompt builder utility backward compatibility alias.
All prompts are centralized in app/prompts.py.
"""

from app.prompts import (
    build_generation_prompt as build_prompt,
    build_generation_prompt,
    build_moderation_prompt,
    build_search_prompt,
)

__all__ = [
    "build_prompt",
    "build_generation_prompt",
    "build_moderation_prompt",
    "build_search_prompt",
]
