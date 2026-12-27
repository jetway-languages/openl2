LANGUAGE_NAMES = {
    "ar-ma": "Moroccan Arabic (Darija)",
    "bn-bd": "Bengali",
    "da-dk": "Danish",
    "de": "German",
    "el-gr": "Greek",
    "en": "English",
    "en-uk": "English (British)",
    "en-us": "English (American)",
    "es": "Spanish (South American)",
    "es-mx": "Spanish (Mexican)",
    "es-es": "Spanish (Spain)",
    "fa": "Farsi",
    "fi-fi": "Finnish",
    "fr": "French",
    "he-il": "Hebrew",
    "hi-in": "Hindi",
    "id-id": "Indonesian",
    "it": "Italian",
    "ja-jp": "Japanese",
    "ko-kr": "Korean",
    "la": "Latin",
    "nb-no": "Norwegian (Bokmål)",
    "nl": "Dutch",
    "nl-nl": "Dutch",
    "pl": "Polish",
    "pt-br": "Portuguese (Brazilian)",
    "pt-pt": "Portugese (European)",
    "ru": "Russian",
    "si-lk": "Sinhala (Sri Lanka)",
    "sv-se": "Swedish",
    "ta-in": "Tamil (India)",
    "th-th": "Thai",
    "tr-tr": "Turkish",
    "uk-ua": "Ukrainian",
    "vi-vn": "Vietnamese",
    "zh-tw": "Chinese (Taiwan, Traditional)",
    "zh-cn": "Chinese (China, Simplified)",
}

LANGUAGE_NAMES_REVERSED = {v: k for k, v in LANGUAGE_NAMES.items()}

# Canonical persisted study-language identities shared by OpenL2-authored
# courses and Jetway learner spaces. Provider and dictionary adapters may
# derive a base language from these values, but persisted content must not use
# an alias such as ``nl`` when Jetway's study variety is ``nl-nl``.
CANONICAL_STUDY_LANGUAGE_CODES = frozenset(
    {
        "ar-ma",
        "bn-bd",
        "da-dk",
        "de",
        "el-gr",
        "en",
        "es-es",
        "es-mx",
        "fi-fi",
        "fr",
        "he-il",
        "hi-in",
        "id-id",
        "it",
        "ja-jp",
        "ko-kr",
        "la",
        "nb-no",
        "nl-nl",
        "pt-br",
        "pt-pt",
        "ru",
        "si-lk",
        "sv-se",
        "ta-in",
        "th-th",
        "tr-tr",
        "uk-ua",
        "vi-vn",
        "zh-cn",
        "zh-tw",
    }
)

STUDY_LANGUAGE_ALIASES = {
    "nl": "nl-nl",
}


def normalize_language_code(value: str) -> str:
    return str(value or "").strip().lower().replace("_", "-")


def resolve_study_language_code(value: str) -> str:
    """Resolve an unambiguous authoring/search alias to persisted identity."""

    normalized = normalize_language_code(value)
    canonical = STUDY_LANGUAGE_ALIASES.get(normalized, normalized)
    return require_canonical_study_language_code(canonical)


def require_canonical_study_language_code(value: str) -> str:
    """Reject unsupported or alias language values at persistence boundaries."""

    normalized = normalize_language_code(value)
    if normalized not in CANONICAL_STUDY_LANGUAGE_CODES:
        replacement = STUDY_LANGUAGE_ALIASES.get(normalized)
        suffix = f"; use {replacement!r}" if replacement else ""
        raise ValueError(f"Unsupported or non-canonical study language code: {value!r}{suffix}")
    return normalized

CEFR_LEVELS = {"A0", "A1", "A2", "B1", "B2", "C1", "C2"}

ARTICLES = {
    "da-dk": ["en", "et"],
    "de": ["der", "die", "das"],
    "el-gr": ["ο", "η", "το", "οι", "τα"],
    "en": ["a", "an", "the"],
    "en-uk": ["a", "an", "the"],
    "en-us": ["a", "an", "the"],
    "es": ["el", "la", "los", "las"],
    "es-mx": ["el", "la", "los", "las"],
    "es-es": ["el", "la", "los", "las"],
    "fr": ["le", "la", "les", "l'"],
    "he-il": ["ה"],
    "it": ["il", "la", "i", "le"],
    "nb-no": ["en", "et", "ei"],
    "nl": ["de", "het", "een"],
    "nl-nl": ["de", "het", "een"],
    "pt-br": ["o", "a", "os", "as"],
    "pt-pt": ["o", "a", "os", "as"],
    "ru": ["мой", "моя", "моё", "мои"],
    "sv-se": ["en", "ett"],
    "uk-ua": ["мій", "моя", "моє", "мої"],
    "zh-tw": ["一", "一些", "一個", "一些"],
    "zh-cn": ["一", "一些", "一", "一些"],
}
