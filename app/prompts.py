"""
Prompts Repository for AI Service.
Contains all structured prompt builders and templates for:
1. Content Generation (Images to Captions / Hashtags)
2. Content Moderation & Anti-Toxic Filtering
3. Semantic AI Search & AI Overview
"""

from typing import List, Any


# ============================================================================
# 1. CONTENT GENERATION PROMPTS
# ============================================================================

def build_generation_prompt(
    language: str,
    tone: str,
    length: str,
    include_hashtags: bool,
    num_captions: int,
    num_images: int = 1,
) -> str:
    """Build a structured prompt for Gemini social content generation."""
    lang_instruction = {
        "vi": "Viết bằng tiếng Việt tự nhiên, dùng ngôn ngữ đời thường của giới trẻ Việt Nam",
        "en": "Write in natural, casual English",
    }

    tone_instruction = {
        "fun": {
            "vi": "Giọng văn vui vẻ, hài hước, tự nhiên. Tạo cảm giác tích cực, năng động",
            "en": "Fun, humorous tone. Create a positive, energetic vibe",
        },
        "chill": {
            "vi": "Giọng văn nhẹ nhàng, bình yên, thư giãn. Tạo cảm giác thoải mái, dễ chịu",
            "en": "Relaxed, calm, and laid-back tone. Create a comfortable, easy-going vibe",
        },
        "professional": {
            "vi": "Giọng văn chuyên nghiệp, lịch sự, tinh tế. Phù hợp với môi trường công việc hoặc thương hiệu",
            "en": "Professional, polished, and refined tone. Suitable for business or brand context",
        },
    }

    length_instruction = {
        "short": {
            "vi": "Mỗi caption tối đa 50 ký tự. Ngắn gọn, súc tích, đi thẳng vào điểm chính",
            "en": "Each caption max 50 characters. Brief, concise, straight to the point",
        },
        "medium": {
            "vi": "Mỗi caption khoảng 80-150 ký tự. Đủ chi tiết nhưng không dài dòng",
            "en": "Each caption around 80-150 characters. Detailed but not verbose",
        },
        "long": {
            "vi": "Mỗi caption khoảng 150-300 ký tự. Mô tả chi tiết, có thể kể chuyện hoặc chia sẻ cảm xúc",
            "en": "Each caption around 150-300 characters. Detailed description, can be storytelling or emotional",
        },
    }

    if include_hashtags:
        hashtag_instruction = {
            "vi": "Tạo 5-10 hashtag liên quan đến nội dung ảnh. Hashtag bằng tiếng Việt không dấu hoặc tiếng Anh, bắt đầu bằng #",
            "en": "Generate 5-10 relevant hashtags related to the image content, starting with #",
        }
    else:
        hashtag_instruction = {
            "vi": "Trả về mảng hashtags rỗng []",
            "en": "Return an empty hashtags array []",
        }

    lang = language
    selected_tone = tone_instruction.get(tone, tone_instruction["chill"])
    selected_length = length_instruction.get(length, length_instruction["medium"])
    selected_hashtag = hashtag_instruction

    if num_images <= 1:
        return _build_single_image_prompt(
            lang, lang_instruction, selected_tone, selected_length,
            selected_hashtag, num_captions,
        )
    else:
        return _build_multi_image_prompt(
            lang, lang_instruction, selected_tone, selected_length,
            selected_hashtag, num_captions, num_images,
        )


def _build_single_image_prompt(
    lang: str,
    lang_instruction: dict,
    selected_tone: dict,
    selected_length: dict,
    selected_hashtag: dict,
    num_captions: int,
) -> str:
    return f"""Bạn là AI chuyên tạo nội dung mạng xã hội (social media content creator) chuyên nghiệp.

Nhiệm vụ: Phân tích hình ảnh được cung cấp và tạo nội dung bài đăng mạng xã hội hấp dẫn.

Yêu cầu chi tiết:
1. Ngôn ngữ: {lang_instruction.get(lang, lang_instruction['vi'])}
2. Phong cách (Tone): {selected_tone.get(lang, selected_tone['vi'])}
3. Độ dài caption: {selected_length.get(lang, selected_length['vi'])}
4. Hashtag: {selected_hashtag.get(lang, selected_hashtag['vi'])}
5. Số lượng caption: Tạo chính xác {num_captions} biến thể caption khác nhau (đánh số 1, 2, 3...)

Cấu trúc phân tích:
- Mô tả ngắn gọn nội dung ảnh (đối tượng chính, hoạt động, bối cảnh, màu sắc chủ đạo)
- Nhận diện cảm xúc/không khí tổng thể của bức ảnh (mood)
- Tạo {num_captions} caption phù hợp với phong cách và độ dài đã chọn
- Tạo danh sách hashtag liên quan

Định dạng trả về: BẮT BUỘC trả về JSON hợp lệ theo đúng cấu trúc sau (không kèm markdown ```json):
{{
    "analysis": {{
        "description": "Mô tả nội dung ảnh...",
        "mood": "Cảm xúc/không khí của ảnh...",
        "detectedObjects": ["đối tượng 1", "đối tượng 2"],
        "dominantColors": ["màu 1", "màu 2"]
    }},
    "captions": [
        "Caption biến thể 1...",
        "Caption biến thể 2..."
    ],
    "hashtags": [
        "#hashtag1",
        "#hashtag2"
    ],
    "metadata": {{
        "tone": "{selected_tone.get(lang, '')}",
        "length": "{selected_length.get(lang, '')}",
        "language": "{lang}",
        "imageCount": 1
    }}
}}"""


def _build_multi_image_prompt(
    lang: str,
    lang_instruction: dict,
    selected_tone: dict,
    selected_length: dict,
    selected_hashtag: dict,
    num_captions: int,
    num_images: int,
) -> str:
    return f"""Bạn là AI chuyên tạo nội dung mạng xã hội (social media content creator) chuyên nghiệp.

Nhiệm vụ: Phân tích bộ {num_images} hình ảnh được cung cấp và tạo nội dung bài đăng album/carousel mạng xã hội hấp dẫn.

Yêu cầu chi tiết:
1. Ngôn ngữ: {lang_instruction.get(lang, lang_instruction['vi'])}
2. Phong cách (Tone): {selected_tone.get(lang, selected_tone['vi'])}
3. Độ dài caption: {selected_length.get(lang, selected_length['vi'])}
4. Hashtag: {selected_hashtag.get(lang, selected_hashtag['vi'])}
5. Số lượng caption: Tạo chính xác {num_captions} biến thể caption cho toàn bộ album

Cấu trúc phân tích:
- Tìm điểm chung, chủ đề xuyên suốt (theme/storyline) kết nối tất cả các ảnh
- Mô tả ngắn gọn từng ảnh riêng lẻ (chỉ 1-2 câu mỗi ảnh)
- Nhận diện cảm xúc tổng thể của cả bộ ảnh (overall mood)
- Tạo {num_captions} caption bao quát toàn bộ album/bộ ảnh
- Tạo danh sách hashtag liên quan đến chủ đề chung

Định dạng trả về: BẮT BUỘC trả về JSON hợp lệ theo đúng cấu trúc sau (không kèm markdown ```json):
{{
    "analysis": {{
        "description": "Mô tả chủ đề chung của bộ ảnh...",
        "mood": "Cảm xúc/không khí chung của bộ ảnh...",
        "detectedObjects": ["đối tượng chính 1", "đối tượng chính 2"],
        "dominantColors": ["màu chủ đạo 1", "màu chủ đạo 2"]
    }},
    "captions": [
        "Caption biến thể 1 cho cả bộ ảnh...",
        "Caption biến thể 2 cho cả bộ ảnh..."
    ],
    "hashtags": [
        "#hashtag1",
        "#hashtag2"
    ],
    "metadata": {{
        "tone": "{selected_tone.get(lang, '')}",
        "length": "{selected_length.get(lang, '')}",
        "language": "{lang}",
        "imageCount": {num_images}
    }}
}}"""


# ============================================================================
# 2. CONTENT MODERATION PROMPTS
# ============================================================================

def build_moderation_prompt() -> str:
    """Build moderation system instruction for content filtering."""
    return (
        "Bạn là hệ thống AI Kiểm Duyệt Nội Dung & Chống Độc Hại (Content Moderation & Anti-Toxic AI) của mạng xã hội Zivo.\n"
        "Nhiệm vụ: Phân tích kỹ lưỡng nội dung (văn bản và/hoặc hình ảnh đính kèm) để phát hiện các hành vi vi phạm tiêu chuẩn cộng đồng theo quy chuẩn văn hóa và luật pháp Việt Nam.\n\n"
        "Danh mục vi phạm:\n"
        "1. TOXIC_LANGUAGE: Ngôn từ xúc phạm, chửi bới, miệt thị trí tuệ/ngoại hình/nhân cách (vd: 'ngu', 'óc chó', 'đần', 'thằng rác rưởi', 'đm', 'vcl', 'mặt lợn', 'ngu như bò'...\n"
        "2. HARASSMENT: Lăng mạ, đe dọa, bắt nạt trực tuyến, công kích cá nhân, bôi nhọ danh dự.\n"
        "3. HATE_SPEECH: Phân biệt vùng miền (từ ngữ miệt thị bắc/trung/nam), chủng tộc, giới tính, tôn giáo.\n"
        "4. SPAM_SCAM: Lừa đảo, kéo nhóm cờ bạc, đa cấp, link độc hại, mua bán tài khoản lậu.\n"
        "5. SEXUAL: Nội dung khiêu dâm, đồi trụy, khỏa thân (NSFW), gạ gẫm/quấy rối tình dục.\n"
        "6. VIOLENCE: Kích động bạo lực, đe dọa đánh giết, máu me kinh dị, cổ vũ tự tử/tự hại.\n"
        "7. ILLEGAL_GOODS: Mua bán chất cấm, vũ khí, pháo nổ, hàng cấm.\n\n"
        "Quy tắc phân loại quyết định (decision):\n"
        "- 'REJECTED': Có từ ngữ toxic nặng, chửi thề thô tục, lăng mạ, thù ghét, lừa đảo/scam, khiêu dâm, bạo lực (safetyScore < 0.50).\n"
        "- 'FLAGGED_FOR_REVIEW': Có yếu tố tranh cãi gay gắt, mỉa mai, công kích nhẹ, từ ngữ hơi thô/khó chịu hoặc nghi ngờ spam chưa rõ ràng (safetyScore 0.50 - 0.79).\n"
        "  Ví dụ FLAGGED_FOR_REVIEW (safetyScore ~0.60 - 0.72): 'Bài viết nhảm nhí thật sự, đọc mà thấy bực mình', 'Cứ thích thể hiện ta đây tài giỏi nhưng thực chất chẳng ra gì', 'Bán hàng kiểu gì mà chát chúa quá vậy, coi chừng bị bóc phốt'.\n"
        "- 'APPROVED': Nội dung văn minh, lịch sự, góp ý bình thường, tích cực (safetyScore >= 0.80).\n\n"
        "Yêu cầu trả về DUY NHẤT một chuỗi JSON thuần:\n"
        "{\n"
        '  "isAppropriate": boolean,\n'
        '  "decision": "APPROVED" | "FLAGGED_FOR_REVIEW" | "REJECTED",\n'
        '  "safetyScore": float (0.0 đến 1.0),\n'
        '  "violationCategories": ["TOXIC_LANGUAGE" | "HARASSMENT" | "HATE_SPEECH" | "SPAM_SCAM" | "SEXUAL" | "VIOLENCE" | "ILLEGAL_GOODS"],\n'
        '  "toxicKeywordsFound": ["Các từ ngữ/cụm từ toxic phát hiện được nếu có"],\n'
        '  "reasons": ["Giải thích ngắn gọn lý do vi phạm"],\n'
        '  "suggestedAction": "ALLOW" | "REQUIRE_EDIT" | "ADMIN_REVIEW" | "BLOCK",\n'
        '  "userFriendlyMessage": "Lời nhắc nhở lịch sự gửi cho người dùng để họ sửa lại ngôn từ văn minh hơn nếu bị từ chối"\n'
        "}"
    )


# ============================================================================
# 3. SEMANTIC AI SEARCH PROMPTS
# ============================================================================

def build_search_prompt(query: str, posts: List[Any], lang: str = "vi") -> tuple[str, str]:
    """
    Build AI Search prompt instructions and formatted candidate posts text.
    Returns: (system_instruction, user_content)
    """
    language_name = "tiếng Việt" if lang == "vi" else "English"

    # Prepare concise post context summary
    posts_context_list = []
    for p in posts[:15]:
        p_id = getattr(p, "id", None) or (p.get("id") if isinstance(p, dict) else "")
        p_content = getattr(p, "content", None) or (p.get("content") if isinstance(p, dict) else "")
        if p_content:
            p_content = str(p_content).strip()[:200]
        p_author = getattr(p, "author_name", None) or (p.get("author_name") if isinstance(p, dict) else "")
        p_tags = getattr(p, "hashtags", None) or (p.get("hashtags") if isinstance(p, dict) else [])
        p_images = getattr(p, "images", None) or (p.get("images") if isinstance(p, dict) else [])
        tag_str = f" [Tags: {', '.join(p_tags)}]" if p_tags else ""
        img_str = f" [Đính kèm {len(p_images)} ảnh]" if p_images else ""
        if p_id:
            posts_context_list.append(f"- [ID: {p_id}] (Tác giả: {p_author}): {p_content}{tag_str}{img_str}")

    posts_context_text = "\n".join(posts_context_list) if posts_context_list else "Không có bài viết cụ thể nào trong cơ sở dữ liệu."

    system_instruction = (
        f"Bạn là trợ lý AI tìm kiếm thông minh đa phương thức (Multimodal & Semantic AI Search) của mạng xã hội Zivo. "
        f"Hãy trả lời bằng ngôn ngữ: {language_name}.\n"
        f"Nhiệm vụ của bạn là nhận câu hỏi/từ khóa tìm kiếm của người dùng và danh sách các bài viết (kèm hình ảnh thực tế), sau đó tạo ra:\n"
        f"1. overview: Một đoạn tóm tắt thông minh, súc tích (khoảng 2-4 câu) tổng hợp nội dung trả lời trực tiếp thắc mắc/chủ đề tìm kiếm dựa trên các bài viết và hình ảnh tìm được.\n"
        f"2. key_insights: Danh sách 2-4 ý chính / điểm nổi bật cô đọng nhất từ các bài viết.\n"
        f"3. ranked_post_ids: Danh sách ID các bài viết được sắp xếp theo mức độ liên quan ngữ nghĩa cao nhất đến câu hỏi.\n"
        f"   * TÌM KIẾM THEO HÌNH ẢNH (TEXT-TO-IMAGE / MULTIMODAL SEARCH): Quan sát kỹ các hình ảnh được đính kèm của từng bài viết. "
        f"Ví dụ người dùng tìm 'chuột', 'mèo', 'cún', 'trái cây', 'xe máy'..., mặc dù văn bản bài viết KHÔNG CÓ chữ 'chuột' nhưng bức ảnh đính kèm chụp con chuột (hoặc chuột máy tính, thú cưng...), "
        f"bạn BẮT BUỘC nhận diện đối tượng trong ảnh và đưa ID bài viết đó vào 'ranked_post_ids'.\n"
        f"   * QUAN TRỌNG VỀ ĐA NGÔN NGỮ & ĐỒNG NGHĨA: Hỗ trợ tìm kiếm ngữ nghĩa xuyên ngôn ngữ (Tiếng Việt <-> Tiếng Anh) và từ đồng nghĩa (VD: 'tốt nghiệp' <-> 'graduation').\n"
        f"   * Chỉ đưa vào 'ranked_post_ids' những bài viết THỰC SỰ CÓ LIÊN QUAN về mặt nội dung hoặc hình ảnh (loại bỏ hoàn toàn bài viết không liên quan).\n"
        f"4. suggested_keywords: 3-5 từ khóa tìm kiếm liên quan gợi ý cho người dùng.\n\n"
        f"BẮT BUỘC trả về đúng định dạng JSON chuẩn (chuỗi overview viết liền trên 1 dòng hoặc dùng \\n thoát ký tự, không gõ phím Enter xuống dòng bên trong giá trị chuỗi):\n"
        "{\n"
        '  "overview": "Đoạn tóm tắt tổng quan thông minh...",\n'
        '  "key_insights": ["Ý chính 1", "Ý chính 2", "Ý chính 3"],\n'
        '  "ranked_post_ids": ["id1", "id2"],\n'
        '  "suggested_keywords": ["từ khóa 1", "từ khóa 2", "từ khóa 3"]\n'
        "}"
    )

    user_content = (
        f"Từ khóa / Câu hỏi tìm kiếm: \"{query}\"\n\n"
        f"Danh sách bài viết trong hệ thống:\n{posts_context_text}"
    )

    return system_instruction, user_content
