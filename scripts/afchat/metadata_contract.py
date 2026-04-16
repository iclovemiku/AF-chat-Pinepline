import json
import re
from typing import Any, Dict, Iterable, List


REQUIRED_META_FIELDS = (
    "caption",
    "audio_caption",
    "transcript",
    "speech_characteristics",
    "scene_inference",
)

NO_SPEECH_VALUES = {
    "",
    "无",
    "无人声",
    "none",
    "n/a",
    "na",
    "no speech",
}

GENERIC_AUDIO_CAPTION_PATTERNS = (
    "背景中没有明显的环境音",
    "背景中没有明显的环境声音",
    "背景中没有明显的环境声音或事件",
    "背景中没有明显的环境音或事件",
    "主要是说话人的声音",
    "只有说话声",
)

ACOUSTIC_CUE_KEYWORDS = (
    "哭",
    "笑",
    "叹气",
    "哽咽",
    "停顿",
    "喘息",
    "急促",
    "低沉",
    "高亢",
    "沙哑",
    "颤抖",
    "压低",
    "沉默",
    "爆发",
    "laugh",
    "cry",
    "sigh",
    "breath",
    "pause",
)

ENVIRONMENT_CUE_KEYWORDS = (
    "室内",
    "室外",
    "街道",
    "办公室",
    "家中",
    "录音室",
    "车内",
    "人群",
    "交通",
    "风声",
    "雨声",
    "回声",
    "混响",
    "背景",
    "环境",
    "podcast",
    "studio",
)


def normalize_whitespace(value: str) -> str:
    value = value.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    return re.sub(r"\s{2,}", " ", value).strip()


def safe_string(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return normalize_whitespace(value)
    if isinstance(value, (list, dict)):
        return normalize_whitespace(json.dumps(value, ensure_ascii=False))
    return normalize_whitespace(str(value))


def chinese_char_ratio(text: str) -> float:
    text = safe_string(text)
    if not text:
        return 0.0
    chinese_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
    letters = len(re.findall(r"[A-Za-z]", text))
    total = chinese_chars + letters
    if total == 0:
        return 0.0
    return chinese_chars / total


def english_char_ratio(text: str) -> float:
    text = safe_string(text)
    if not text:
        return 0.0
    english_chars = len(re.findall(r"[A-Za-z]", text))
    chinese_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
    total = chinese_chars + english_chars
    if total == 0:
        return 0.0
    return english_chars / total


def is_no_speech_transcript(text: str) -> bool:
    normalized = safe_string(text).lower()
    return normalized in NO_SPEECH_VALUES


def detect_language(text: str) -> str:
    normalized = safe_string(text)
    if not normalized:
        return "empty"
    if is_no_speech_transcript(normalized):
        return "no_speech"

    zh_ratio = chinese_char_ratio(normalized)
    en_ratio = english_char_ratio(normalized)

    if zh_ratio >= 0.75:
        return "zh"
    if en_ratio >= 0.75:
        return "en"
    if zh_ratio > 0 and en_ratio > 0:
        return "mixed"
    if zh_ratio > 0:
        return "zh"
    if en_ratio > 0:
        return "en"
    return "unknown"


def is_generic_audio_caption(text: str) -> bool:
    normalized = safe_string(text)
    if not normalized:
        return True
    return any(pattern in normalized for pattern in GENERIC_AUDIO_CAPTION_PATTERNS)


def contains_acoustic_cues(text: str) -> bool:
    normalized = safe_string(text).lower()
    return any(keyword.lower() in normalized for keyword in ACOUSTIC_CUE_KEYWORDS)


def contains_environment_cues(text: str) -> bool:
    normalized = safe_string(text).lower()
    return any(keyword.lower() in normalized for keyword in ENVIRONMENT_CUE_KEYWORDS)


def infer_scene_inference(meta_data: Dict[str, Any]) -> str:
    scene_inference = safe_string(meta_data.get("scene_inference"))
    if scene_inference:
        return scene_inference

    audio_caption = safe_string(meta_data.get("audio_caption"))
    caption = safe_string(meta_data.get("caption"))
    transcript = safe_string(meta_data.get("transcript"))

    if audio_caption:
        if contains_environment_cues(audio_caption):
            return audio_caption
        return f"推测场景与以下环境描述接近：{audio_caption}"

    if caption:
        return f"推测场景与主要声音事件相关：{caption}"

    if not transcript or is_no_speech_transcript(transcript):
        return "场景信息不足，可能是环境事件较弱或无明显人声的录音片段。"

    return "场景信息不足，可能是近距离人声为主的录音片段。"


def infer_speech_characteristics(meta_data: Dict[str, Any], source_hint: Dict[str, Any] | None = None) -> str:
    characteristics = safe_string(meta_data.get("speech_characteristics"))
    if characteristics:
        return characteristics

    transcript = safe_string(meta_data.get("transcript"))
    if not transcript or is_no_speech_transcript(transcript):
        return "未检测到稳定人声，语音特征不足。"

    fragments: List[str] = []
    caption = safe_string(meta_data.get("caption"))
    audio_caption = safe_string(meta_data.get("audio_caption"))
    emotion_label = safe_string((source_hint or {}).get("emotion_label"))

    if emotion_label:
        fragments.append(f"来源标签提示情绪可能偏向{emotion_label}")

    if contains_acoustic_cues(caption):
        fragments.append("描述中存在较明显的情绪性声学线索")
    elif contains_acoustic_cues(audio_caption):
        fragments.append("环境声和说话声之间可能存在情绪张力")
    else:
        fragments.append("人声特征未充分展开，建议补充语速、停顿和情绪强度")

    return "，".join(fragments) + "。"


def normalize_meta_data(
    meta_data: Dict[str, Any] | None,
    source_hint: Dict[str, Any] | None = None,
    preserve_extra_fields: bool = True,
    backfill_from_source: bool = False,
) -> Dict[str, Any]:
    meta_data = meta_data or {}
    source_hint = source_hint or {}

    normalized: Dict[str, Any] = {}
    if preserve_extra_fields and isinstance(meta_data, dict):
        for key, value in meta_data.items():
            if key not in REQUIRED_META_FIELDS:
                normalized[key] = value

    caption = safe_string(meta_data.get("caption"))
    audio_caption = safe_string(meta_data.get("audio_caption"))
    transcript = safe_string(meta_data.get("transcript"))
    speech_characteristics = safe_string(meta_data.get("speech_characteristics"))
    scene_inference = safe_string(meta_data.get("scene_inference"))

    if backfill_from_source:
        transcript_hint = safe_string(source_hint.get("transcript"))
        if transcript_hint and (not transcript or is_no_speech_transcript(transcript)):
            transcript = transcript_hint

        emotion_label = safe_string(source_hint.get("emotion_label"))
        if emotion_label and "emotion_hint" not in normalized:
            normalized["emotion_hint"] = emotion_label

        affect_profile = safe_string(source_hint.get("affect_profile"))
        if affect_profile and "affect_profile" not in normalized:
            normalized["affect_profile"] = affect_profile

    if not audio_caption and caption:
        audio_caption = "背景音信息较弱，主要以人声或主体事件为主。"

    normalized.update(
        {
            "caption": caption,
            "audio_caption": audio_caption,
            "transcript": transcript if transcript else "无",
            "speech_characteristics": infer_speech_characteristics(
                {
                    "caption": caption,
                    "audio_caption": audio_caption,
                    "transcript": transcript,
                    "speech_characteristics": speech_characteristics,
                    "scene_inference": scene_inference,
                },
                source_hint=source_hint,
            ),
            "scene_inference": infer_scene_inference(
                {
                    "caption": caption,
                    "audio_caption": audio_caption,
                    "transcript": transcript,
                    "speech_characteristics": speech_characteristics,
                    "scene_inference": scene_inference,
                }
            ),
        }
    )
    return normalized


def normalize_metadata_record(
    record: Dict[str, Any],
    source_hint: Dict[str, Any] | None = None,
    backfill_from_source: bool = False,
) -> Dict[str, Any]:
    normalized = dict(record)
    if record.get("status") == "success":
        normalized["meta_data"] = normalize_meta_data(
            record.get("meta_data"),
            source_hint=source_hint,
            backfill_from_source=backfill_from_source,
        )
    return normalized


def metadata_issues(meta_data: Dict[str, Any] | None) -> List[str]:
    meta_data = meta_data or {}
    issues: List[str] = []

    for field in REQUIRED_META_FIELDS:
        if not safe_string(meta_data.get(field)):
            issues.append(f"missing:{field}")

    if detect_language(meta_data.get("caption", "")) not in {"zh", "mixed"}:
        issues.append("caption_not_chinese")

    audio_caption = safe_string(meta_data.get("audio_caption"))
    if is_generic_audio_caption(audio_caption):
        issues.append("generic_audio_caption")

    transcript_language = detect_language(meta_data.get("transcript", ""))
    if transcript_language == "en":
        issues.append("transcript_is_english")

    if not contains_acoustic_cues(meta_data.get("caption", "")) and not contains_acoustic_cues(
        meta_data.get("speech_characteristics", "")
    ):
        issues.append("weak_acoustic_cues")

    if not contains_environment_cues(meta_data.get("audio_caption", "")) and not contains_environment_cues(
        meta_data.get("scene_inference", "")
    ):
        issues.append("weak_scene_cues")

    return issues


def load_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)
