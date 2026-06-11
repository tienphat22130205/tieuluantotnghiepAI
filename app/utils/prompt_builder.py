def build_prompt(
    language: str,
    tone: str,
    length: str,
    include_hashtags: bool,
    num_captions: int,
    num_images: int = 1,
) -> str:
    """
    Build a structured prompt for Gemini based on user parameters.

    Args:
        language: "vi" or "en"
        tone: "fun", "chill", or "professional"
        length: "short", "medium", or "long"
        include_hashtags: Whether to include hashtags
        num_captions: Number of caption variants (1-3)
        num_images: Number of images being analyzed

    Returns:
        Formatted prompt string
    """

    # === Language mapping ===
    lang_instruction = {
        "vi": "Viết bằng tiếng Việt tự nhiên, dùng ngôn ngữ đời thường của giới trẻ Việt Nam",
        "en": "Write in natural, casual English",
    }

    # === Tone mapping ===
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

    # === Length mapping (character limits) ===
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

    # === Hashtag instruction ===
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

    # === Choose single-image or multi-image prompt ===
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
    """Build prompt for single image analysis."""

    if lang == "vi":
        return f"""Bạn là một chuyên gia tạo nội dung cho mạng xã hội.

NHIỆM VỤ: Phân tích hình ảnh được cung cấp và tạo caption cho bài đăng mạng xã hội.

QUY TẮC BẮT BUỘC:
1. CHỈ mô tả những gì thực sự nhìn thấy trong ảnh
2. KHÔNG bịa đặt, suy đoán thông tin không có trong ảnh
3. KHÔNG tạo nội dung nhạy cảm, chính trị, bạo lực, phân biệt
4. {lang_instruction[lang]}
5. {selected_tone[lang]}
6. {selected_length[lang]}
7. KHÔNG dùng emoji trong caption, hashtag, altText

HASHTAG:
{selected_hashtag[lang]}

ALT TEXT:
Tạo một đoạn mô tả ngắn (1-2 câu) về nội dung ảnh để hỗ trợ accessibility.

YÊU CẦU OUTPUT:
- Tạo đúng {num_captions} phiên bản caption khác nhau
- Mỗi caption phải có nội dung và cách diễn đạt khác nhau
- CHỈ trả về JSON theo format dưới đây, KHÔNG thêm text hay markdown nào khác

FORMAT JSON:
{{
  "captions": ["caption 1", "caption 2", "caption 3"],
  "hashtags": ["#tag1", "#tag2"],
  "altText": "mô tả ngắn về ảnh"
}}"""
    else:
        return f"""You are an expert social media content creator.

TASK: Analyze the provided image and create captions for a social media post.

MANDATORY RULES:
1. ONLY describe what is actually visible in the image
2. DO NOT fabricate or assume information not present in the image
3. DO NOT create sensitive, political, violent, or discriminatory content
4. {lang_instruction[lang]}
5. {selected_tone[lang]}
6. {selected_length[lang]}
7. Do not use emojis in captions, hashtags, or altText

HASHTAGS:
{selected_hashtag[lang]}

ALT TEXT:
Create a short description (1-2 sentences) of the image content for accessibility.

OUTPUT REQUIREMENTS:
- Generate exactly {num_captions} different caption variants
- Each caption must have different content and expression style
- ONLY return JSON in the format below, NO additional text or markdown

JSON FORMAT:
{{
  "captions": ["caption 1", "caption 2", "caption 3"],
  "hashtags": ["#tag1", "#tag2"],
  "altText": "short image description"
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
    """Build prompt for multi-image analysis.

    Key strategy:
    - First, AI must determine if images share a common theme
    - If coherent (same theme): create unified captions covering all images
    - If not coherent (different themes): create captions that cleverly tie them together
      or acknowledge the variety naturally
    """

    if lang == "vi":
        return f"""Bạn là một chuyên gia tạo nội dung cho mạng xã hội.

NHIỆM VỤ: Phân tích {num_images} hình ảnh được cung cấp và tạo caption cho MỘT bài đăng mạng xã hội chứa tất cả các ảnh này.

BƯỚC 1 - PHÂN TÍCH CHỦ ĐỀ:
Trước tiên, hãy xác định xem {num_images} ảnh này có cùng chủ đề/bối cảnh hay không.

Các trường hợp:
A) CÙNG CHỦ ĐỀ (ví dụ: cùng chuyến đi, cùng sự kiện, cùng một nơi, cùng hoạt động):
   → Tạo caption thống nhất bao quát tất cả ảnh như một câu chuyện liền mạch
   → Caption nên kết nối các khoảnh khắc trong ảnh thành một narrative tổng thể

B) KHÁC CHỦ ĐỀ (ví dụ: một ảnh ăn uống, một ảnh du lịch, một ảnh công việc):
   → Tạo caption sáng tạo để gộp các chủ đề khác nhau một cách tự nhiên
   → Có thể dùng các cách như: "Một ngày nhiều trải nghiệm...", "Cuộc sống là sự kết hợp giữa...", liệt kê highlight từ mỗi ảnh
   → KHÔNG tạo caption riêng lẻ cho từng ảnh, mà phải là 1 caption chung cho cả bài đăng

QUY TẮC BẮT BUỘC:
1. CHỈ mô tả những gì thực sự nhìn thấy trong các ảnh
2. KHÔNG bịa đặt, suy đoán thông tin không có trong ảnh
3. KHÔNG tạo nội dung nhạy cảm, chính trị, bạo lực, phân biệt
4. {lang_instruction[lang]}
5. {selected_tone[lang]}
6. {selected_length[lang]}
7. KHÔNG dùng emoji trong caption, hashtag, altText

HASHTAG:
{selected_hashtag[lang]}

ALT TEXT:
Tạo một đoạn mô tả ngắn (1-2 câu) bao quát nội dung TẤT CẢ các ảnh.

YÊU CẦU OUTPUT:
- Tạo đúng {num_captions} phiên bản caption khác nhau (mỗi caption bao gồm NỘI DUNG TỪ TẤT CẢ các ảnh)
- Mỗi caption phải có nội dung và cách diễn đạt khác nhau
- CHỈ trả về JSON theo format dưới đây, KHÔNG thêm text hay markdown nào khác

FORMAT JSON:
{{
  "captions": ["caption 1 (bao quát tất cả ảnh)", "caption 2", "caption 3"],
  "hashtags": ["#tag1", "#tag2"],
  "altText": "mô tả ngắn bao quát tất cả ảnh",
  "imageAnalysis": {{
    "isCoherent": true hoặc false,
    "themeDescription": "mô tả ngắn về chủ đề chung (nếu cùng chủ đề) hoặc liệt kê các chủ đề khác nhau"
  }}
}}"""
    else:
        return f"""You are an expert social media content creator.

TASK: Analyze the {num_images} provided images and create captions for a SINGLE social media post containing all these images.

STEP 1 - THEME ANALYSIS:
First, determine whether the {num_images} images share a common theme/context.

Scenarios:
A) SAME THEME (e.g., same trip, same event, same place, same activity):
   → Create unified captions that cover all images as one cohesive story
   → Captions should connect the moments across images into an overall narrative

B) DIFFERENT THEMES (e.g., one food photo, one travel photo, one work photo):
   → Create creative captions that naturally tie the different themes together
   → Use approaches like: "A day of many experiences...", "Life is a mix of...", highlight reel from each image
   → DO NOT create separate captions for each image; create ONE caption for the entire post

MANDATORY RULES:
1. ONLY describe what is actually visible in the images
2. DO NOT fabricate or assume information not present in the images
3. DO NOT create sensitive, political, violent, or discriminatory content
4. {lang_instruction[lang]}
5. {selected_tone[lang]}
6. {selected_length[lang]}
7. Do not use emojis in captions, hashtags, or altText

HASHTAGS:
{selected_hashtag[lang]}

ALT TEXT:
Create a short description (1-2 sentences) covering ALL images collectively.

OUTPUT REQUIREMENTS:
- Generate exactly {num_captions} different caption variants (each covering ALL images)
- Each caption must have different content and expression style
- ONLY return JSON in the format below, NO additional text or markdown

JSON FORMAT:
{{
  "captions": ["caption 1 (covering all images)", "caption 2", "caption 3"],
  "hashtags": ["#tag1", "#tag2"],
  "altText": "short description covering all images",
  "imageAnalysis": {{
    "isCoherent": true or false,
    "themeDescription": "brief description of common theme (if coherent) or list of different themes"
  }}
}}"""
