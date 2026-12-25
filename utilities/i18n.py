"""Multilingual support (English, Hindi, Tamil, Telugu) for FarmGuard AI."""

SUPPORTED_LANGUAGES: dict[str, dict[str, str]] = {
    "English": {"code": "en", "native": "English", "tts_code": "en"},
    "Hindi": {"code": "hi", "native": "हिन्दी", "tts_code": "hi"},
    "Tamil": {"code": "ta", "native": "தமிழ்", "tts_code": "ta"},
    "Telugu": {"code": "te", "native": "తెలుగు", "tts_code": "te"},
}

UI_TRANSLATIONS: dict[str, dict[str, str]] = {
    "English": {
        "assistant_title": "AI Agricultural Assistant",
        "ask_placeholder": "Ask about crop diseases, weather risks, soil nutrients, or irrigation...",
        "ask_button": "Get Grounded Recommendation",
        "greeting": "Ask a farming question in English, Hindi, Tamil, or Telugu. Responses are grounded in ICAR/FAO knowledge and your farm context.",
        "evidence_header": "Retrieved Agricultural Evidence",
        "reasoning_header": "Multi-Agent Reasoning Trace",
        "demo_notice": "Demonstration Mode: IBM Granite credentials are not configured. Showing structured, evidence-grounded synthesis without external LLM calls.",
    },
    "Hindi": {
        "assistant_title": "एआई कृषि सहायक (AI Agricultural Assistant)",
        "ask_placeholder": "फसल रोग, मौसम जोखिम, मिट्टी के पोषक तत्व या सिंचाई के बारे में पूछें...",
        "ask_button": "सुझाव प्राप्त करें",
        "greeting": "हिंदी में खेती से जुड़ा कोई भी प्रश्न पूछें। उत्तर ICAR/FAO ज्ञान और आपके खेत की स्थिति पर आधारित होंगे।",
        "evidence_header": "प्राप्त कृषि प्रमाण (Retrieved Evidence)",
        "reasoning_header": "मल्टी-एजेंट विश्लेषण प्रक्रिया",
        "demo_notice": "डेमो मोड: IBM Granite API क्रेडेंशियल सेट नहीं हैं। बाहरी LLM कॉल के बिना प्रमाण-आधारित सारांश दिखाया जा रहा है।",
    },
    "Tamil": {
        "assistant_title": "AI வேளாண் உதவியாளர் (AI Agricultural Assistant)",
        "ask_placeholder": "பயிர் நோய்கள், வானிலை அபாயம், மண் சத்துக்கள் அல்லது பாசனம் குறித்து கேளுங்கள்...",
        "ask_button": "பரிந்துரை பெறுக",
        "greeting": "தமிழில் விவசாயம் தொடர்பான கேள்விகளைக் கேளுங்கள். ICAR/FAO தகவல்கள் மற்றும் உங்கள் பண்ணை தரவின் அடிப்படையில் பதில் வழங்கப்படும்.",
        "evidence_header": "ஆதாரப்பூர்வமான வேளாண் தகவல்கள்",
        "reasoning_header": "பல-முகவர் பகுப்பாய்வு (Agent Trace)",
        "demo_notice": "செயல்முறை விளக்க நிலை: IBM Granite API விசைகள் அமைக்கப்படவில்லை. ஆதார அடிப்படையிலான சுருக்கம் காட்டப்படுகிறது.",
    },
    "Telugu": {
        "assistant_title": "AI వ్యవసాయ సహాయకుడు (AI Agricultural Assistant)",
        "ask_placeholder": "పంట వ్యాధులు, వాతావరణ ప్రమాదాలు, నేల పోషకాలు లేదా నీటిపారుదల గురించి అడగండి...",
        "ask_button": "సిఫార్సు పొందండి",
        "greeting": "తెలుగులో వ్యవసాయ ప్రశ్నలు అడగండి. ICAR/FAO సమాచారం మరియు మీ పొలం డేటా ఆధారంగా సమాధానాలు ఇవ్వబడతాయి.",
        "evidence_header": "సేకరించిన వ్యవసాయ ఆధారాలు",
        "reasoning_header": "మల్టీ-ఏజెంట్ విశ్లేషణ (Agent Trace)",
        "demo_notice": "డెమో మోడ్: IBM Granite API వివరాలు కాన్ఫిగర్ చేయబడలేదు. బాహ్య LLM లేకుండా ఆధార-ఆధారిత సారాంశం చూపబడుతోంది.",
    },
}


def get_ui_text(language: str, key: str) -> str:
    """Return localized UI text with English fallback."""
    lang_dict = UI_TRANSLATIONS.get(language, UI_TRANSLATIONS["English"])
    return lang_dict.get(key, UI_TRANSLATIONS["English"].get(key, key))


def get_tts_lang_code(language: str) -> str:
    """Return the gTTS language code for a supported language."""
    return SUPPORTED_LANGUAGES.get(language, SUPPORTED_LANGUAGES["English"])["tts_code"]
