# FarmGuard AI — Known Limitations (`KNOWN_LIMITATIONS.md`)

1. **PlantVillage Benchmark Scope:** The `97.50%` (`39/40`) benchmark was measured on a 40-image sample across 8 Tomato, Potato, and Bell Pepper classes from `spMohanty/PlantVillage-Dataset`, not the full 54,305-image / 38-class dataset.
2. **Unsupported Crops in CNN:** Crops outside the 38-class PlantVillage subset (e.g., Wheat, Rice/Paddy) are routed to OpenCV foliage screening (`unsupported_crop_cv_screening`) rather than CNN classification.
3. **Multilingual Offline Limits:** Without live IBM Granite credentials, non-English advisory translation relies on external free endpoints (`GoogleTranslator` / `MyMemoryTranslator`) subject to rate limits, and offline RAG queries in Tamil/Hindi/Telugu rely on a 30-term agricultural glossary (`55%` on 20-question benchmark when Google Translate is rate-limited).
4. **Severe Multi-Word Typos in RAG:** `60%` (`9/15`) Recall@3 on heavily misspelled queries when multiple tokens fail `difflib` cutoff `0.76`.
5. **Ephemeral Cloud SQLite:** Streamlit Community Cloud resets local SQLite (`database/farmguard.db`) on container restarts.
6. **Optional Cloud Credentials:** Live IBM Granite (`watsonx.ai`) and OpenAI Whisper STT require user API keys in `.env` / Streamlit Secrets.
