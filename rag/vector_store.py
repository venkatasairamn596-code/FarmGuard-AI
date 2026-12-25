"""FAISS-based Hybrid Retrieval-Augmented Generation (RAG) knowledge base."""

from dataclasses import dataclass
import difflib
import json
from pathlib import Path
import pickle
import re
from typing import Any

import faiss
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from utilities.config import BASE_DIR
from utilities.exceptions import RAGError
from utilities.logger import get_logger

logger = get_logger("farmguard.rag")

DEFAULT_KNOWLEDGE_PATH = BASE_DIR / "datasets" / "agri_knowledge.json"
DEFAULT_INDEX_DIR = BASE_DIR / "rag" / "faiss_index"

SUPPORTED_KB_CROPS: set[str] = {
    "tomato", "potato", "pepper", "chilli", "rice", "paddy", "wheat"
}

UNSUPPORTED_CROP_TERMS: set[str] = {
    "avocado", "coffee", "sugarcane", "cotton", "banana", "mango", "apple",
    "grape", "grapes", "orange", "citrus", "peach", "strawberry", "blueberry",
    "soybean", "maize", "corn", "barley", "millet", "tea", "rubber", "coconut",
    "papaya", "pineapple", "onion", "garlic", "brinjal", "okra", "mustard",
}

AGRI_DOMAIN_KEYWORDS: set[str] = {
    "crop", "crops", "plant", "plants", "leaf", "leaves", "foliage", "blight",
    "rust", "spot", "mold", "mildew", "virus", "bacterial", "fungal", "pest",
    "disease", "tomato", "potato", "pepper", "chilli", "paddy", "rice", "wheat",
    "soil", "npk", "nitrogen", "phosphorus", "potassium", "ph", "lime", "gypsum",
    "compost", "manure", "fertilizer", "nutrient", "nutrients", "irrigation",
    "drip", "mulch", "mulching", "moisture", "waterlogging", "drainage", "heat",
    "humidity", "rain", "rainfall", "frost", "fog", "ipm", "scouting", "kharif",
    "rabi", "uttar", "pradesh", "icar", "fao", "kvk", "yield", "seed", "root",
    "nightshade", "panicle", "panicles", "urea", "fungicide", "fungicides",
}

# Offline multilingual agricultural fallback glossary (Tamil, Hindi, Telugu -> English)
OFFLINE_MULTILINGUAL_TERMS: dict[str, str] = {
    "தக்காளி": "tomato", "இலை": "leaf", "கருகல்": "blight", "நோய்": "disease",
    "ஈரப்பதம்": "humidity", "மண்": "soil", "நீர்ப்பாசனம்": "irrigation", "நெல்": "paddy",
    "கோதுமை": "wheat", "உருளைக்கிழங்கு": "potato", "உரம்": "fertilizer", "துரு": "rust",
    "வளம்": "health", "தடுப்பு": "prevention", "கட்டுப்பாடு": "management",
    "टमाटर": "tomato", "पत्ती": "leaf", "झुलसा": "blight", "रोग": "disease",
    "नमी": "humidity", "मिट्टी": "soil", "सिंचाई": "irrigation", "धान": "paddy",
    "गेहूं": "wheat", "आलू": "potato", "खाद": "fertilizer", "नाइट्रोजन": "nitrogen",
    "पीला": "yellow", "रतुआ": "rust", "उर्वरक": "fertilizer", "पीएच": "ph", "बचाव": "prevention",
    "టమోటా": "tomato", "ఆకు": "leaf", "మచ్చ": "spot", "వ్యాధి": "disease", "తెగులు": "blight",
    "తేమ": "humidity", "నేల": "soil", "నీటిపారుదల": "irrigation", "వరి": "paddy",
    "గోధుమ": "wheat", "బంగాళాదుంప": "potato", "ఎరువు": "fertilizer", "ఎరువుల": "fertilizer",
    "నివారణ": "prevention", "ఆరోగ్యం": "health",
}


@dataclass
class RetrievedChunk:
    """A retrieved agricultural knowledge chunk with provenance metadata."""

    doc_id: str
    title: str
    organization: str
    category: str
    source_reference: str
    text: str
    score: float


def chunk_text(text: str, chunk_size: int = 420, overlap: int = 80) -> list[str]:
    """Split text into overlapping word-boundary chunks."""
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]

    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += step
    return chunks


class AgriculturalKnowledgeBase:
    """Manages ingestion, hybrid word+char FAISS indexing, and guarded retrieval."""

    def __init__(
        self,
        knowledge_path: Path = DEFAULT_KNOWLEDGE_PATH,
        index_dir: Path = DEFAULT_INDEX_DIR,
    ) -> None:
        self.knowledge_path = knowledge_path
        self.index_dir = index_dir
        self.index: faiss.IndexFlatIP | None = None
        self.word_vectorizer: TfidfVectorizer | None = None
        self.char_vectorizer: TfidfVectorizer | None = None
        self.vocab_words: list[str] = []
        self.chunks_metadata: list[dict[str, Any]] = []
        self.documents: list[dict[str, Any]] = []

    def _load_documents(self) -> list[dict[str, Any]]:
        if not self.knowledge_path.exists():
            raise RAGError(f"Knowledge base file not found: {self.knowledge_path}")
        try:
            data = json.loads(self.knowledge_path.read_text(encoding="utf-8"))
            if not isinstance(data, list) or not data:
                raise RAGError("Knowledge base JSON must be a non-empty list of documents.")
            return data
        except json.JSONDecodeError as exc:
            raise RAGError(f"Invalid knowledge base JSON: {exc}") from exc

    def _embed_texts(self, texts: list[str], fit: bool = False) -> np.ndarray:
        """Generate hybrid word-ngram + char_wb-ngram L2-normalized dense embeddings."""
        if fit:
            self.word_vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                stop_words="english",
                sublinear_tf=True,
                max_features=3072,
            )
            self.char_vectorizer = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                sublinear_tf=True,
                max_features=2048,
            )
            w_mat = self.word_vectorizer.fit_transform(texts).toarray().astype(np.float32)
            c_mat = self.char_vectorizer.fit_transform(texts).toarray().astype(np.float32)
            self.vocab_words = [
                w for w in self.word_vectorizer.get_feature_names_out() if " " not in w and len(w) >= 4
            ]
        else:
            if self.word_vectorizer is None or self.char_vectorizer is None:
                raise RAGError("RAG embedding pipeline is not initialized.")
            w_mat = self.word_vectorizer.transform(texts).toarray().astype(np.float32)
            c_mat = self.char_vectorizer.transform(texts).toarray().astype(np.float32)

        # Weight word semantics (0.7) + character subword resilience (0.3)
        w_norm = normalize(w_mat, norm="l2") * np.float32(0.7)
        c_norm = normalize(c_mat, norm="l2") * np.float32(0.3)
        combined = np.hstack([w_norm, c_norm]).astype(np.float32)
        normalized = normalize(combined, norm="l2").astype(np.float32)
        return np.ascontiguousarray(normalized)

    def build_index(self, save: bool = True) -> int:
        """Ingest agricultural documents, chunk text, embed, and build FAISS index."""
        self.documents = self._load_documents()
        chunk_records: list[dict[str, Any]] = []
        corpus_texts: list[str] = []

        for doc in self.documents:
            raw_text = f"{doc.get('title', '')}. {doc.get('content', '')}"
            for idx, chunk in enumerate(chunk_text(raw_text, chunk_size=75, overlap=15)):
                chunk_records.append(
                    {
                        "doc_id": doc.get("id", "unknown"),
                        "chunk_idx": idx,
                        "title": doc.get("title", "Untitled"),
                        "organization": doc.get("organization", "Unknown Source"),
                        "category": doc.get("category", "General"),
                        "source_reference": doc.get("source_reference", "N/A"),
                        "crops": [str(c).lower() for c in doc.get("crops", [])],
                        "text": chunk,
                    }
                )
                corpus_texts.append(chunk)

        if not corpus_texts:
            raise RAGError("No text chunks were produced from the knowledge base.")

        embeddings = self._embed_texts(corpus_texts, fit=True)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        self.chunks_metadata = chunk_records

        if save:
            self._save_index()

        logger.info(
            "Built hybrid FAISS index with %d chunks (dim=%d) from %d documents.",
            len(chunk_records),
            dim,
            len(self.documents),
        )
        return len(chunk_records)

    def _save_index(self) -> None:
        if self.index is None or self.word_vectorizer is None or self.char_vectorizer is None:
            return
        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_dir / "index.faiss"))
        with open(self.index_dir / "pipeline.pkl", "wb") as handle:
            pickle.dump(
                {
                    "word_vectorizer": self.word_vectorizer,
                    "char_vectorizer": self.char_vectorizer,
                    "vocab_words": self.vocab_words,
                    "chunks_metadata": self.chunks_metadata,
                    "documents": self.documents,
                },
                handle,
            )

    def load_or_build(self) -> None:
        """Load an existing hybrid FAISS index from disk, or build one if missing/legacy."""
        index_file = self.index_dir / "index.faiss"
        pipeline_file = self.index_dir / "pipeline.pkl"
        if index_file.exists() and pipeline_file.exists():
            try:
                loaded_index = faiss.read_index(str(index_file))
                with open(pipeline_file, "rb") as handle:
                    payload = pickle.load(handle)
                if "word_vectorizer" in payload and "char_vectorizer" in payload:
                    self.index = loaded_index
                    self.word_vectorizer = payload["word_vectorizer"]
                    self.char_vectorizer = payload["char_vectorizer"]
                    self.vocab_words = payload.get("vocab_words", [])
                    self.chunks_metadata = payload["chunks_metadata"]
                    self.documents = payload["documents"]
                    return
            except Exception as exc:
                logger.warning("Failed to load cached FAISS index (%s); rebuilding.", exc)

        self.build_index(save=True)

    def _normalize_and_correct_query(self, query: str) -> str:
        """Translate non-English terms and fuzzy-correct agricultural misspellings."""
        text = query.strip()
        if any(ord(ch) > 127 for ch in text):
            # First apply offline glossary replacement, then try external translation if needed
            glossary_hits = [en for nat, en in OFFLINE_MULTILINGUAL_TERMS.items() if nat in text]
            try:
                from services.llm_service import translate_to_english

                translated, ok = translate_to_english(text)
                if ok and translated:
                    text = translated
                elif glossary_hits:
                    text = " ".join(glossary_hits)
            except Exception:
                if glossary_hits:
                    text = " ".join(glossary_hits)

        if not self.vocab_words:
            return text

        corrected_tokens: list[str] = []
        known_set = set(self.vocab_words) | AGRI_DOMAIN_KEYWORDS | UNSUPPORTED_CROP_TERMS
        for tok in re.findall(r"[a-zA-Z0-9]+", text):
            low = tok.lower()
            # Only fuzzy-correct non-capitalized typos >= 5 chars to avoid distorting proper nouns (e.g. Australia, Borealis)
            if len(low) >= 5 and low not in known_set and not tok[0].isupper():
                matches = difflib.get_close_matches(low, self.vocab_words, n=1, cutoff=0.78)
                corrected_tokens.append(matches[0] if matches else low)
            else:
                corrected_tokens.append(low)
        return " ".join(corrected_tokens)

    @staticmethod
    def _detect_crops(query_lower: str) -> tuple[set[str], set[str]]:
        tokens = set(re.findall(r"[a-zA-Z]{2,}", query_lower))
        supported = tokens & SUPPORTED_KB_CROPS
        unsupported = tokens & UNSUPPORTED_CROP_TERMS
        return supported, unsupported

    @staticmethod
    def _has_domain_overlap(query_lower: str) -> bool:
        tokens = set(re.findall(r"[a-zA-Z]{2,}", query_lower))
        return bool(tokens & AGRI_DOMAIN_KEYWORDS)

    def retrieve_with_status(
        self, query: str, top_k: int = 3, min_score: float = 0.12
    ) -> tuple[list[RetrievedChunk], str, str]:
        """Retrieve chunks with quality status: grounded | ambiguous | unsupported_crop | insufficient_evidence."""
        cleaned = query.strip()
        if not cleaned:
            return [], "insufficient_evidence", "Empty query provided."

        if self.index is None:
            self.load_or_build()
        assert self.index is not None

        normalized_q = self._normalize_and_correct_query(cleaned)
        if not normalized_q:
            return [], "insufficient_evidence", "Query contains no searchable terms."

        supported_crops, unsupported_crops = self._detect_crops(normalized_q)
        if unsupported_crops and not supported_crops:
            crop_list = ", ".join(sorted(unsupported_crops))
            return (
                [],
                "unsupported_crop",
                f"Crop '{crop_list}' is not covered in the current ICAR/FAO knowledge base "
                "(supported crops: Tomato, Potato, Pepper/Chilli, Paddy/Rice, Wheat). "
                "Please consult your local Krishi Vigyan Kendra (KVK).",
            )

        tokens = re.findall(r"[a-zA-Z0-9]{2,}", normalized_q.lower())
        stop_words = {"my", "is", "are", "the", "what", "should", "do", "any", "this", "need", "help", "me", "for", "in", "on", "of", "to", "and"}
        non_agri_markers = {"rust", "cargo", "python", "javascript", "docker", "kubernetes", "sql", "bitcoin", "quantum"}
        content_tokens = [t for t in tokens if t not in stop_words]
        domain_hits = set(tokens) & AGRI_DOMAIN_KEYWORDS
        has_domain = bool(domain_hits)

        # Reject programming/tech queries that happen to share a word like "rust"
        if "cargo" in tokens or ("rust" in tokens and len(domain_hits) == 1 and bool(set(tokens) & non_agri_markers)):
            return (
                [],
                "insufficient_evidence",
                "Query does not appear related to supported agricultural topics (crops, soil, weather, irrigation, or IPM).",
            )

        query_vec = self._embed_texts([normalized_q], fit=False)
        k = min(top_k, len(self.chunks_metadata))
        scores, indices = self.index.search(query_vec, k)

        if not has_domain:
            return (
                [],
                "insufficient_evidence",
                "Query does not appear related to supported agricultural topics (crops, soil, weather, irrigation, or IPM).",
            )

        # Flag brief/ambiguous queries (<=3 content tokens and <2 domain keywords, unless score is strong >= 0.35)
        if len(content_tokens) <= 3 and len(domain_hits) < 2 and (len(scores[0]) == 0 or float(scores[0][0]) < 0.35):
            return (
                [],
                "ambiguous",
                "Your agricultural query is too brief or ambiguous. Please specify the crop, symptom, or soil/weather condition.",
            )

        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks_metadata):
                continue
            sim = float(score)
            if sim < min_score:
                continue
            meta = self.chunks_metadata[idx]
            results.append(
                RetrievedChunk(
                    doc_id=meta["doc_id"],
                    title=meta["title"],
                    organization=meta["organization"],
                    category=meta["category"],
                    source_reference=meta["source_reference"],
                    text=meta["text"],
                    score=round(sim, 4),
                )
            )

        if not results:
            return (
                [],
                "insufficient_evidence",
                "No authoritative ICAR/FAO/UPCAR document matched your query above the relevance threshold.",
            )

        return results, "grounded", f"Retrieved {len(results)} grounded agricultural chunks."

    def retrieve(
        self, query: str, top_k: int = 3, min_score: float = 0.12
    ) -> list[RetrievedChunk]:
        """Retrieve top-k semantically relevant agricultural chunks above min_score."""
        chunks, _, _ = self.retrieve_with_status(query, top_k=top_k, min_score=min_score)
        return chunks
