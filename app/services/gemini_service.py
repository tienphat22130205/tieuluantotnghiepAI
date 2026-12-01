import asyncio
import json
import logging
from io import BytesIO

import httpx
from fastapi import UploadFile
from PIL import Image
import google.generativeai as genai

from app.config import settings
from app.prompts import (
    build_generation_prompt as build_prompt,
    build_moderation_prompt,
    build_search_prompt,
)
from app.schemas.generate import GenerateContentData, ImageAnalysis
from app.schemas.moderation import ModerationData
from app.schemas.search import AISearchData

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

    def _get_candidate_models(self, preferred: list[str] | None = None) -> list[str]:
        """Return deduplicated list of valid Gemini models to try."""
        candidates = preferred or [
            settings.GEMINI_MODEL,
            "gemini-3.7-flash",
            "gemini-3.6-flash",
            "gemini-3.5-flash-lite",
            "gemini-flash-lite-latest",
            "gemini-2.5-flash",
        ]
        unique: list[str] = []
        for model_name in candidates:
            if model_name and model_name not in unique:
                unique.append(model_name)
        return unique

    async def _call_gemini_json(
        self,
        model_name: str,
        content_parts: list,
        temperature: float,
        max_output_tokens: int,
        timeout_seconds: int,
    ):
        """Invoke Gemini generate_content in a worker thread with an explicit timeout."""
        cur_model = genai.GenerativeModel(model_name)

        def _invoke():
            return cur_model.generate_content(
                content_parts,
                generation_config=genai.types.GenerationConfig(
                    response_mime_type="application/json",
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                ),
                request_options={"timeout": timeout_seconds},
            )

        return await asyncio.wait_for(
            asyncio.to_thread(_invoke),
            timeout=timeout_seconds + 2,
        )

    async def download_image(self, image_url: str, timeout_seconds: float = 10.0) -> Image.Image:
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
                timeout=httpx.Timeout(timeout_seconds),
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

        # Step 4: Call Gemini API with valid fallback models and explicit timeout
        models_to_try = self._get_candidate_models()[:4]
        last_error: Exception | None = None
        response = None

        try:
            for idx, model_name in enumerate(models_to_try):
                try:
                    response = await self._call_gemini_json(
                        model_name=model_name,
                        content_parts=content_parts,
                        temperature=0.8,
                        max_output_tokens=4096,
                        timeout_seconds=self.timeout,
                    )
                    break
                except Exception as model_err:
                    last_error = model_err
                    if idx < len(models_to_try) - 1:
                        logger.warning(
                            f"Model ({model_name}) failed: {model_err}. Retrying with {models_to_try[idx + 1]}..."
                        )
                    else:
                        raise

            if not response or not response.text:
                # Check for safety blocks
                if response and response.prompt_feedback and response.prompt_feedback.block_reason:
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
        except asyncio.TimeoutError as e:
            logger.error(f"Gemini API timed out after {self.timeout}s: {last_error or e}")
            raise GeminiServiceError(
                code="TIMEOUT",
                message="AI service timed out. Please try again.",
            )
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

    def _check_fast_local_toxic(self, text: str) -> ModerationData | None:
        """Instant tier-1 regex filter for common Vietnamese toxic slurs."""
        if not text:
            return None
        import re
        text_lower = text.lower()

        toxic_patterns = [
            (r'\b(ngu|ngu ngoc|ngu xuẩn|ngu dốt|ngu lồn|ngu loz|ngu vcl|ngu vc|ngu quá v|ngu vl|óc chó|oc cho|não tàn|nao tan|não phẳng)\b', 'miệt thị trí tuệ'),
            (r'\b(đm|đmm|dmm|đcm|vcl|vcc|đéo|mẹ mày|bố mày|cút đi|cút mẹ mày)\b', 'chửi thề, lăng mạ'),
            (r'\b(chó đẻ|thằng rác|con rác|rác rưởi|mặt lợn|súc vật|súc sinh|chết tiệt)\b', 'xúc phạm nhân phẩm'),
        ]

        found_words = []
        reasons = []

        for pattern, label in toxic_patterns:
            matches = re.findall(pattern, text_lower)
            if matches:
                for m in matches:
                    word = m if isinstance(m, str) else m[0]
                    found_words.append(word.strip())
                reasons.append(f"Chứa từ ngữ {label}")

        if found_words:
            unique_words = list(set(found_words))
            return ModerationData(
                isAppropriate=False,
                decision="REJECTED",
                safetyScore=0.1,
                violationCategories=["TOXIC_LANGUAGE", "HARASSMENT"],
                toxicKeywordsFound=unique_words,
                reasons=reasons or ["Nội dung chứa từ ngữ xúc phạm, miệt thị không phù hợp."],
                suggestedAction="BLOCK",
                userFriendlyMessage=f"Nội dung chứa từ ngữ chưa phù hợp ({', '.join(unique_words)}). Vui lòng sử dụng ngôn từ văn minh và lịch sự hơn.",
            )
        return None

    def _parse_moderation_response(self, raw_text: str) -> ModerationData:
        """Parse JSON response from Gemini for content moderation."""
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
            return ModerationData(
                isAppropriate=bool(data.get("isAppropriate", True)),
                decision=str(data.get("decision", "APPROVED")),
                safetyScore=float(data.get("safetyScore", 1.0)),
                violationCategories=list(data.get("violationCategories", [])),
                toxicKeywordsFound=list(data.get("toxicKeywordsFound", [])),
                reasons=list(data.get("reasons", [])),
                suggestedAction=str(data.get("suggestedAction", "ALLOW")),
                userFriendlyMessage=str(data.get("userFriendlyMessage", "")),
            )
        except Exception as e:
            logger.error(f"Failed to parse Moderation JSON: {raw_text[:500]}")
            # If text indicates rejection or toxic words, don't allow
            if '"REJECTED"' in raw_text or '"isAppropriate": false' in raw_text or '"TOXIC_LANGUAGE"' in raw_text:
                return ModerationData(
                    isAppropriate=False,
                    decision="REJECTED",
                    safetyScore=0.15,
                    violationCategories=["TOXIC_LANGUAGE"],
                    toxicKeywordsFound=[],
                    reasons=["Nội dung có dấu hiệu vi phạm tiêu chuẩn cộng đồng."],
                    suggestedAction="BLOCK",
                    userFriendlyMessage="Nội dung chứa từ ngữ chưa phù hợp với tiêu chuẩn cộng đồng. Vui lòng điều chỉnh lại.",
                )

            return ModerationData(
                isAppropriate=True,
                decision="APPROVED",
                safetyScore=1.0,
                violationCategories=[],
                toxicKeywordsFound=[],
                reasons=[],
                suggestedAction="ALLOW",
                userFriendlyMessage="",
            )

    async def moderate_content(
        self,
        text: str = "",
        images: list[Image.Image] | None = None,
    ) -> ModerationData:
        """
        Evaluate text and optional images for toxicity, hate speech, spam, scam, sexual, violence, or illegal goods.
        Uses 2-tier check: Fast Local Filter + Gemini Multi-Modal AI.
        """
        # Tier 1: Instant local regex check
        local_check = self._check_fast_local_toxic(text)
        if local_check is not None:
            logger.info(f"Tier-1 Fast Filter matched toxic keywords: {local_check.toxicKeywordsFound}")
            return local_check

        # Tier 2: Gemini Multi-Modal AI
        system_instruction = build_moderation_prompt()

        content_parts = [system_instruction]
        if text:
            content_parts.append(f"Nội dung văn bản cần kiểm duyệt: \"{text}\"")
        if images:
            content_parts.extend(images)

        # Try primary model then fast valid fallback models if rate-limited or timed out
        models_to_try = self._get_candidate_models(
            [
                settings.GEMINI_MODEL,
                "gemini-3.5-flash-lite",
                "gemini-3.6-flash",
                "gemini-3.7-flash",
                "gemini-flash-lite-latest",
            ]
        )

        for model_name in models_to_try:
            try:
                response = await self._call_gemini_json(
                    model_name=model_name,
                    content_parts=content_parts,
                    temperature=0.1,
                    max_output_tokens=1024,
                    timeout_seconds=12,
                )
                if response.text:
                    logger.info(f"Moderation ({model_name}) raw response: {response.text[:200]}...")
                    return self._parse_moderation_response(response.text)
            except Exception as e:
                logger.warning(f"Moderation with {model_name} failed: {str(e)[:150]}. Trying fallback...")
                continue

        # If all models exhausted, return approved or safe default
        return ModerationData(
            isAppropriate=True,
            decision="APPROVED",
            safetyScore=1.0,
            violationCategories=[],
            toxicKeywordsFound=[],
            reasons=[],
            suggestedAction="ALLOW",
            userFriendlyMessage="",
        )

    async def analyze_and_rank_search(
        self,
        query: str,
        posts: list,
        lang: str = "vi",
    ) -> AISearchData:
        """
        Analyze social posts with respect to user search query,
        generate an AI Overview summary with key insights, rank posts semantically,
        and provide suggested search keywords.
        """
        system_instruction, user_content = build_search_prompt(query, posts, lang)

        # Download up to 3 candidate post images with short timeout to keep AI Search fast
        image_parts = []
        image_tasks = []
        task_post_ids = []

        for p in posts[:12]:
            p_id = getattr(p, "id", None) or (p.get("id") if isinstance(p, dict) else "")
            p_imgs = getattr(p, "images", None) or (p.get("images") if isinstance(p, dict) else [])
            if p_id and p_imgs and len(p_imgs) > 0 and p_imgs[0]:
                first_img_url = p_imgs[0]
                image_tasks.append(self.download_image(first_img_url, timeout_seconds=4.0))
                task_post_ids.append(p_id)
                if len(image_tasks) >= 3:
                    break

        if image_tasks:
            try:
                downloaded_images = await asyncio.wait_for(
                    asyncio.gather(*image_tasks, return_exceptions=True),
                    timeout=6.0,
                )
                for post_id, img_res in zip(task_post_ids, downloaded_images):
                    if isinstance(img_res, Image.Image):
                        image_parts.append(f"Hình ảnh thực tế đính kèm của bài viết [ID: {post_id}]:")
                        image_parts.append(img_res)
            except Exception as img_err:
                logger.warning(f"Failed to gather candidate search images: {img_err}")

        content_parts = [system_instruction, user_content] + image_parts

        models_to_try = self._get_candidate_models(
            [
                settings.GEMINI_MODEL,
                "gemini-3.7-flash",
                "gemini-3.6-flash",
                "gemini-3.5-flash-lite",
                "gemini-flash-lite-latest",
            ]
        )[:4]

        for model_name in models_to_try:
            try:
                response = await self._call_gemini_json(
                    model_name=model_name,
                    content_parts=content_parts,
                    temperature=0.2,
                    max_output_tokens=2048,
                    timeout_seconds=18,
                )

                if response.text:
                    parsed = self._clean_and_parse_search_json(response.text)
                    return AISearchData(
                        overview=parsed.get("overview", f"Tổng hợp kết quả tìm kiếm cho '{query}'."),
                        key_insights=parsed.get("key_insights", []),
                        suggested_keywords=parsed.get("suggested_keywords", []),
                        ranked_post_ids=parsed.get("ranked_post_ids", []),
                    )
            except Exception as e:
                logger.warning(f"AI Search with {model_name} failed: {str(e)[:150]}. Trying fallback...")
                continue

        # Fallback if AI models unavailable
        return AISearchData(
            overview=f"Không tìm thấy bài viết liên quan trực tiếp đến '{query}'.",
            key_insights=[],
            suggested_keywords=[query, f"{query} mới nhất", f"thảo luận {query}"],
            ranked_post_ids=[],
        )

    def _clean_and_parse_search_json(self, raw_text: str) -> dict:
        """Robust parser for AI Search JSON response, handling markdown fences, raw newlines and truncation."""
        import re
        text = (raw_text or "").strip()
        if text.startswith("```json"):
            text = text[7:]
        elif text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

        # 1. Standard strict=False
        try:
            return json.loads(text, strict=False)
        except Exception:
            pass

        # 2. Extract JSON object between outer braces
        first_brace = text.find("{")
        last_brace = text.rfind("}")
        if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
            sub = text[first_brace:last_brace + 1]
            try:
                return json.loads(sub, strict=False)
            except Exception:
                pass

        # 3. Regex fallback
        overview_match = re.search(r'"overview"\s*:\s*"(.*?)(?:(?<!\\)"|\n\s*"key_insights")', text, re.DOTALL)
        insights_match = re.search(r'"key_insights"\s*:\s*\[(.*?)\]', text, re.DOTALL)
        keywords_match = re.search(r'"suggested_keywords"\s*:\s*\[(.*?)\]', text, re.DOTALL)
        ranked_match = re.search(r'"ranked_post_ids"\s*:\s*\[(.*?)\]', text, re.DOTALL)

        overview = overview_match.group(1).replace('\\"', '"').replace('\n', ' ').strip() if overview_match else ""

        def parse_str_list(match_str):
            if not match_str:
                return []
            return [m.strip().strip('"\'') for m in re.findall(r'"([^"]*)"', match_str)]

        return {
            "overview": overview,
            "key_insights": parse_str_list(insights_match.group(1) if insights_match else ""),
            "suggested_keywords": parse_str_list(keywords_match.group(1) if keywords_match else ""),
            "ranked_post_ids": parse_str_list(ranked_match.group(1) if ranked_match else ""),
        }


# Singleton instance
gemini_service: GeminiService | None = None


def get_gemini_service() -> GeminiService:
    """Get or create GeminiService singleton."""
    global gemini_service
    if gemini_service is None:
        gemini_service = GeminiService()
    return gemini_service

