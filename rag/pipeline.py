"""RAG orchestration for multilingual text and audio queries."""

from pathlib import Path
from typing import Optional

import requests

from rag_voice_chat.config import ASR_API_URL, FAISS_SEARCH_K, RAG_PROMPT_TEMPLATE
from rag_voice_chat.embeddings.embedder import Embedder
from rag_voice_chat.embeddings.vector_store import VectorStore
from rag_voice_chat.llm.cohere import CohereClient
from rag_voice_chat.translation.sarvam import SarvamTranslator


class RAGPipeline:
    def __init__(
        self,
        vector_store: VectorStore,
        embedder: Embedder,
        translator: SarvamTranslator,
        llm_client: CohereClient,
        asr_url: Optional[str] = None,
    ):
        self.vector_store = vector_store
        self.embedder = embedder
        self.translator = translator
        self.llm_client = llm_client
        self.asr_url = asr_url or ASR_API_URL

    @staticmethod
    def _context(retrieved_chunks: list) -> str:
        sources = []
        for index, (chunk, _score) in enumerate(retrieved_chunks, start=1):
            page = f", Page {chunk['page_number']}" if chunk.get("page_number") else ""
            sources.append(
                f"[S{index}] {chunk.get('source_name', 'Unknown source')}{page}\n"
                f"{chunk['text']}"
            )
        return "\n\n".join(sources)

    def _answer(self, query: str, language: str) -> str:
        if not self.vector_store.is_loaded():
            self.vector_store.load_index()
        retrieved = self.vector_store.search(query, self.embedder, k=FAISS_SEARCH_K)
        if not retrieved:
            return "I couldn't find relevant official information to answer your question."
        prompt = RAG_PROMPT_TEMPLATE.format(
            context=self._context(retrieved),
            question=query,
            language={"en": "English", "hi": "Hindi", "kn": "Kannada"}.get(
                language, "English"
            ),
        )
        answer = self.llm_client.generate(prompt)
        if language != "en":
            try:
                answer = self.translator.translate(
                    answer, source_lang="en-IN", target_lang=f"{language}-IN"
                )
            except (RuntimeError, ValueError) as exc:
                print(f"Warning: answer translation failed: {exc}")
        return answer

    def process_text(self, query: str, language: str = "en") -> str:
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        english_query = query
        if language != "en":
            try:
                english_query = self.translator.translate(
                    query, source_lang=f"{language}-IN", target_lang="en-IN"
                )
            except (RuntimeError, ValueError) as exc:
                print(f"Warning: query translation failed; using original: {exc}")
        return self._answer(english_query, language)

    def process_audio(self, audio_path: str, language: str = "hi") -> str:
        path = Path(audio_path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")
        transcription = self._call_asr_service(str(path), language)
        if not transcription.strip():
            raise RuntimeError("ASR returned empty transcription")
        return self.process_text(transcription, language)

    def _call_asr_service(self, audio_path: str, language: str = "hi") -> str:
        try:
            with open(audio_path, "rb") as audio_file:
                response = requests.post(
                    f"{self.asr_url}/transcribe",
                    files={"audio": (Path(audio_path).name, audio_file, "audio/*")},
                    data={"language": language},
                    timeout=120,
                )
            if response.status_code != 200:
                raise RuntimeError(
                    f"ASR API returned status {response.status_code}: {response.text}"
                )
            return response.json().get("text", "")
        except requests.Timeout as exc:
            raise RuntimeError("ASR service request timed out") from exc
        except requests.RequestException as exc:
            raise RuntimeError(f"ASR service request failed: {exc}") from exc
