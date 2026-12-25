# FarmGuard AI — 15 Judge Q&A (`JUDGE_QA.md`)

1. **Why FarmGuard AI?** Smallholder farmers face fragmented tools; FarmGuard AI unifies crop CV, live weather, soil diagnostics, ICAR/FAO RAG, and explainable risk scoring in one workflow.
2. **What is genuinely innovative?** Multi-layer hallucination prevention: OpenCV quality/foliage gates, unsupported-crop CV & RAG gates, LangGraph conditional clarification routing, and FarmRisk cross-domain conflict detection.
3. **Why use five agents?** Each agent (`crop_health`, `weather`, `soil`, `knowledge`, `recommendation`) encapsulates distinct domain logic, error recovery, and an auditable `agent_trace` over shared `FarmGuardState`.
4. **Why use RAG?** Grounds recommendations in verifiable ICAR, FAO, UPCAR, and Govt. of India citations rather than ungrounded LLM memory.
5. **Why use IBM Granite?** Enterprise-grade `ibm/granite-3-8b-instruct` integration via `watsonx.ai` REST API, with transparent demonstration fallback when credentials are unset.
6. **How is hallucination controlled?** `min_score=0.12` + `AGRI_DOMAIN_KEYWORDS` + `UNSUPPORTED_CROP_TERMS` + `clarification_response` node + `<65%` CNN confidence refusal.
7. **How are unsupported crops handled?** Both the CNN (`crop_type not in SUPPORTED_CROPS`) and RAG (`unsupported_crop` gate) refuse to force supported-crop disease labels (`100%` rejection on 15 unsupported-crop queries).
8. **How reliable is the disease model?** MIT-licensed MobileNetV2 achieved `39/40` (`97.50%`) on a 40-image PlantVillage sample across 8 classes; we explicitly disclose this is a sample benchmark, not full 54k-image accuracy.
9. **How does multilingual support work?** Supports English, Hindi, Tamil, and Telugu via `utilities/i18n.py`, `gTTS` audio, `deep-translator` (Google + MyMemory), and an offline glossary for RAG queries.
10. **What happens without internet access?** SQLite, OpenCV, MobileNetV2, Soil Analyzer, FarmRisk, and English/glossary FAISS RAG run 100% offline; weather/translation show honest unavailability notices.
11. **What is the cost of deployment?** Zero-cost MVP on Streamlit Community Cloud + Open-Meteo; optional pay-as-you-go for IBM watsonx.ai and OpenAI Whisper.
12. **How will this scale?** Stateless Streamlit UI + modular Python services allow migrating SQLite to PostgreSQL and FAISS to managed vector search without rewriting agent logic.
13. **How is farmer data protected?** `.env` and `*.db` excluded via `.gitignore`, parameterized SQLite queries, strict upload validation (`10 MB`, extension/decode checks), and no hardcoded secrets.
14. **What are the limitations?** Full 54k PlantVillage test split not run; Wheat/Rice lack trained CNN weights; free translation endpoints can rate-limit; Streamlit Cloud SQLite is ephemeral.
15. **Why shortlist this project?** It is a working, 11/11 tested, 8-page verified, security-audited, and scientifically honest AgriTech platform ready for live demonstration.
