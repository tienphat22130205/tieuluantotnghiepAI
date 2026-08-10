import asyncio
import json
import logging
from io import BytesIO

import httpx
from fastapi import UploadFile
from PIL import Image
import google.generativeai as genai

from app.config import settings
from app.utils.prompt_builder import build_prompt
from app.schemas.generate import GenerateContentData, ImageAnalysis

logger = logging.getLogger(__name__)


class GeminiServiceError(Exception):
    """Custom exception for Gemini service errors."""

    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(message)


class GeminiService:
    """Service for interacting with Google Gemini API."""

    def __init__(self):
        if not settings.GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is not configured")

        genai.configure(api_key=settings.GEMINI_API_KEY)
        self.model = genai.GenerativeModel(settings.GEMINI_MODEL)
        self.timeout = settings.REQUEST_TIMEOUT
        self.max_image_size = settings.MAX_IMAGE_SIZE_MB * 1024 * 1024  # Convert to bytes

        logger.info(f"GeminiService initialized with model: {settings.GEMINI_MODEL}")

    async def download_image(self, image_url: str) -> Image.Image:
        """
        Download image from URL and return as PIL Image.

        Args:
            image_url: URL of the image to download

        Returns:
            PIL Image object

        Raises:
            GeminiServiceError: If image cannot be downloaded or is invalid
        """
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(10.0),
                follow_redirects=True,
            ) as client:
                response = await client.get(image_url)
                response.raise_for_status()

                # Check content type
                content_type = response.headers.get("content-type", "")
                if not content_type.startswith("image/"):
                    raise GeminiServiceError(
                        code="INVALID_IMAGE_TYPE",
                        message=f"URL does not point to an image. Content-Type: {content_type}",
                    )

                # Check file size
                if len(response.content) > self.max_image_size:
                    raise GeminiServiceError(
                        code="IMAGE_TOO_LARGE",
                        message=f"Image exceeds maximum size of {settings.MAX_IMAGE_SIZE_MB}MB",
                    )

                # Open and validate image
                image = Image.open(BytesIO(response.content))
                image.verify()

                # Re-open after verify (verify consumes the image)
                image = Image.open(BytesIO(response.content))

                # Convert to RGB if needed (e.g., RGBA, P mode)
                if image.mode not in ("RGB", "L"):
                    image = image.convert("RGB")

                logger.info(
                    f"Image downloaded: {image.size[0]}x{image.size[1]}, mode={image.mode}"
                )
                return image

        except httpx.HTTPStatusError as e:
            raise GeminiServiceError(
                code="INVALID_IMAGE_URL",
                message=f"Cannot download image ({image_url[:80]}): HTTP {e.response.status_code}",
            )
        except httpx.RequestError as e:
            raise GeminiServiceError(
                code="INVALID_IMAGE_URL",
                message=f"Cannot connect to image URL ({image_url[:80]}): {str(e)}",
            )
        except (IOError, SyntaxError):
            raise GeminiServiceError(
                code="INVALID_IMAGE_FORMAT",
                message=f"The file at the URL is not a valid image ({image_url[:80]})",
            )

    async def read_uploaded_image(self, upload_file: UploadFile) -> Image.Image:
        """
        Read uploaded image file and return as PIL Image.

        Args:
            upload_file: Uploaded file from multipart/form-data

        Returns:
            PIL Image object

        Raises:
            GeminiServiceError: If file is invalid or unsupported
        """
        try:
            content_type = upload_file.content_type or ""
            if not content_type.startswith("image/"):
                raise GeminiServiceError(
                    code="INVALID_IMAGE_TYPE",
                    message=f"Uploaded file is not an image. Content-Type: {content_type}",
                )

            file_bytes = await upload_file.read()
            if len(file_bytes) == 0:
                raise GeminiServiceError(
                    code="INVALID_IMAGE_FORMAT",
                    message=f"Uploaded file is empty: {upload_file.filename or 'unknown'}",
                )

            if len(file_bytes) > self.max_image_size:
                raise GeminiServiceError(
                    code="IMAGE_TOO_LARGE",
                    message=f"Image exceeds maximum size of {settings.MAX_IMAGE_SIZE_MB}MB",
                )

            image = Image.open(BytesIO(file_bytes))
            image.verify()
            image = Image.open(BytesIO(file_bytes))

            if image.mode not in ("RGB", "L"):
                image = image.convert("RGB")

            logger.info(
                "Uploaded image accepted: %s, %sx%s, mode=%s",
                upload_file.filename or "unknown",
                image.size[0],
                image.size[1],
                image.mode,
            )
            return image

        except GeminiServiceError:
            raise
        except (IOError, SyntaxError):
            raise GeminiServiceError(
                code="INVALID_IMAGE_FORMAT",
                message=f"Uploaded file is not a valid image: {upload_file.filename or 'unknown'}",
            )

    async def download_images(self, image_urls: list[str]) -> list[Image.Image]:
        """
        Download multiple images concurrently.

        Args:
            image_urls: List of image URLs

        Returns:
            List of PIL Image objects (same order as input URLs)

        Raises:
            GeminiServiceError: If any image fails to download
        """
        logger.info(f"Downloading {len(image_urls)} images concurrently...")

        tasks = [self.download_image(url) for url in image_urls]
        images = await asyncio.gather(*tasks)

        logger.info(f"Successfully downloaded {len(images)} images")
        return list(images)

    async def read_uploaded_images(self, upload_files: list[UploadFile]) -> list[Image.Image]:
        """Read multiple uploaded images concurrently."""
        logger.info(f"Reading {len(upload_files)} uploaded images...")
        tasks = [self.read_uploaded_image(file) for file in upload_files]
        images = await asyncio.gather(*tasks)
        logger.info(f"Successfully read {len(images)} uploaded images")
        return list(images)

    def _parse_gemini_response(
        self, raw_text: str, num_captions: int, is_multi_image: bool
    ) -> GenerateContentData:
        """
        Parse JSON response from Gemini.

        Args:
            raw_text: Raw text response from Gemini
            num_captions: Expected number of captions
            is_multi_image: Whether this was a multi-image request

        Returns:
            GenerateContentData object
        """
        # Clean up the response - remove markdown code blocks if present
        text = raw_text.strip()
        if text.startswith("```json"):
            text = text[7:]
        elif text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse Gemini response as JSON: {raw_text[:500]}")
            raise GeminiServiceError(
                code="AI_PARSE_ERROR",
                message=f"AI returned invalid JSON format: {str(e)}",
            )

        # Validate and extract fields
        captions = data.get("captions", [])
        if not isinstance(captions, list) or len(captions) == 0:
            raise GeminiServiceError(
                code="AI_PARSE_ERROR",
                message="AI did not return any captions",
            )

        # Ensure we have the right number of captions
        captions = captions[:num_captions]

        hashtags = data.get("hashtags", [])
        if not isinstance(hashtags, list):
            hashtags = []

        alt_text = data.get("altText", "")
        if not isinstance(alt_text, str):
            alt_text = ""

        # Parse imageAnalysis for multi-image responses
        image_analysis = None
        if is_multi_image:
            raw_analysis = data.get("imageAnalysis")
            if isinstance(raw_analysis, dict):
                image_analysis = ImageAnalysis(
                    isCoherent=raw_analysis.get("isCoherent", True),
                    themeDescription=raw_analysis.get("themeDescription", ""),
                )
            else:
                # Fallback if AI didn't return imageAnalysis
                image_analysis = ImageAnalysis(
                    isCoherent=True,
                    themeDescription="Nội dung được phân tích từ nhiều ảnh",
                )

        return GenerateContentData(
            captions=captions,
            hashtags=hashtags,
            altText=alt_text,
            note="Nội dung được tạo bởi AI dựa trên phân tích hình ảnh",
            imageAnalysis=image_analysis,
        )

    async def generate_content(
        self,
        image_urls: list[str],
        language: str = "vi",
        tone: str = "chill",
        length: str = "medium",
        include_hashtags: bool = True,
        num_captions: int = 3,
    ) -> GenerateContentData:
        """
        Generate social media content from one or more images.

        Args:
            image_urls: List of image URLs (1 to 10)
            language: "vi" or "en"
            tone: "fun", "chill", or "professional"
            length: "short", "medium", or "long"
            include_hashtags: Whether to generate hashtags
            num_captions: Number of caption variants (1-3)

        Returns:
            GenerateContentData with captions, hashtags, altText, note, and imageAnalysis

        Raises:
            GeminiServiceError: On any error
        """
        num_images = len(image_urls)

        # Step 1: Download all images
        logger.info(f"Generating content for {num_images} image(s)...")
        images = await self.download_images(image_urls)

        return await self._generate_content_from_images(
            images=images,
            language=language,
            tone=tone,
            length=length,
            include_hashtags=include_hashtags,
            num_captions=num_captions,
        )

    async def generate_content_from_uploads(
        self,
        upload_files: list[UploadFile],
        language: str = "vi",
        tone: str = "chill",
        length: str = "medium",
        include_hashtags: bool = True,
        num_captions: int = 3,
    ) -> GenerateContentData:
        """Generate content from uploaded image files."""
        logger.info(f"Generating content from {len(upload_files)} uploaded image(s)...")
        images = await self.read_uploaded_images(upload_files)
        return await self._generate_content_from_images(
            images=images,
            language=language,
            tone=tone,
            length=length,
            include_hashtags=include_hashtags,
            num_captions=num_captions,
        )

    async def _generate_content_from_images(
        self,
        images: list[Image.Image],
        language: str,
        tone: str,
        length: str,
        include_hashtags: bool,
        num_captions: int,
    ) -> GenerateContentData:
        """Generate content from already loaded PIL images."""
        num_images = len(images)
        is_multi_image = num_images > 1

        # Step 2: Build prompt (different for single vs multi-image)
        prompt = build_prompt(
            language=language,
            tone=tone,
            length=length,
            include_hashtags=include_hashtags,
            num_captions=num_captions,
            num_images=num_images,
        )

        # Step 3: Build content list [prompt, image1, image2, ...]
        content_parts = [prompt] + images

        # Step 4: Call Gemini API (in worker thread to avoid blocking FastAPI event loop)
        try:
            try:
                response = await asyncio.to_thread(
                    self.model.generate_content,
                    content_parts,
                    generation_config=genai.types.GenerationConfig(
                        response_mime_type="application/json",
                        temperature=0.8,
                        max_output_tokens=2048,
                    ),
                )
            except Exception as primary_err:
                logger.warn(f"Primary model ({settings.GEMINI_MODEL}) failed: {primary_err}. Retrying with gemini-2.0-flash...")
                fallback_model = genai.GenerativeModel("gemini-2.0-flash")
                response = await asyncio.to_thread(
                    fallback_model.generate_content,
                    content_parts,
                    generation_config=genai.types.GenerationConfig(
                        response_mime_type="application/json",
                        temperature=0.8,
                        max_output_tokens=2048,
                    ),
                )

            if not response.text:
                # Check for safety blocks
                if response.prompt_feedback and response.prompt_feedback.block_reason:
                    raise GeminiServiceError(
                        code="CONTENT_MODERATION",
                        message="Hình ảnh bị từ chối do vi phạm chính sách nội dung",
                    )
                raise GeminiServiceError(
                    code="AI_SERVICE_ERROR",
                    message="AI không trả về kết quả",
                )

            logger.info(f"Gemini raw response: {response.text[:200]}...")

        except GeminiServiceError:
            raise
        except Exception as e:
            error_msg = str(e).lower()
            logger.error(f"Raw Gemini API error: {str(e)}", exc_info=True)
            
            if "timeout" in error_msg or "deadline" in error_msg:
                raise GeminiServiceError(
                    code="TIMEOUT",
                    message="AI service timed out. Please try again.",
                )
            if "quota" in error_msg or "rate" in error_msg or "429" in error_msg:
                raise GeminiServiceError(
                    code="RATE_LIMITED",
                    message="AI service rate limited. Please try again later.",
                )
            raise GeminiServiceError(
                code="AI_SERVICE_ERROR",
                message=f"AI service error: {str(e)}",
            )

        # Step 5: Parse response
        return self._parse_gemini_response(response.text, num_captions, is_multi_image)


# Singleton instance
gemini_service: GeminiService | None = None


def get_gemini_service() -> GeminiService:
    """Get or create GeminiService singleton."""
    global gemini_service
    if gemini_service is None:
        gemini_service = GeminiService()
    return gemini_service

