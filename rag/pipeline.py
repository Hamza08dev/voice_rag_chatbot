"""RAG Pipeline for orchestrating the complete voice-to-answer flow.

Coordinates ASR → Translation → Retrieval → LLM generation.
"""

import requests
from typing import Optional
from pathlib import Path

from rag_voice_chat.config import (
    ASR_API_URL,
    RAG_PROMPT_TEMPLATE,
    FAISS_SEARCH_K
)
from rag_voice_chat.embeddings.vector_store import VectorStore
from rag_voice_chat.embeddings.embedder import Embedder
from rag_voice_chat.translation.sarvam import SarvamTranslator
from rag_voice_chat.llm.cohere import CohereClient


class RAGPipeline:
    """Orchestrates the complete RAG pipeline from audio to answer.
    
    Handles the full flow:
    1. Audio transcription (ASR)
    2. Translation to English
    3. Vector retrieval
    4. LLM generation
    """
    
    def __init__(
        self,
        vector_store: VectorStore,
        embedder: Embedder,
        translator: SarvamTranslator,
        llm_client: CohereClient,
        asr_url: Optional[str] = None
    ):
        """Initialize RAG pipeline.
        
        Args:
            vector_store: VectorStore instance for retrieval
            embedder: Embedder instance for query embeddings
            translator: SarvamTranslator instance for translation
            llm_client: CohereClient instance for LLM generation
            asr_url: URL of ASR FastAPI service (default: from config)
        """
        self.vector_store = vector_store
        self.embedder = embedder
        self.translator = translator
        self.llm_client = llm_client
        self.asr_url = asr_url or ASR_API_URL
    
    def process_audio(self, audio_path: str) -> str:
        """Process audio input through the complete RAG pipeline.
        
        Args:
            audio_path: Path to audio file
        
        Returns:
            Final answer text from LLM
        
        Raises:
            FileNotFoundError: If audio file doesn't exist
            RuntimeError: If any step in the pipeline fails
        """
        audio_path = Path(audio_path)
        
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        print("🎤 Transcribing audio using IndicConformer...")
        transcribed_text = self._call_asr_service(str(audio_path))
        if not transcribed_text or not transcribed_text.strip():
            raise RuntimeError("ASR returned empty transcription")
        print(f"✓ Transcribed: {transcribed_text}")
        
        print("🌐 Translating to English using Sarvam API...")
        try:
            english_query = self.translator.translate(transcribed_text)
            print(f"✓ Translated: {english_query}")
        except Exception as e:
            print(f"⚠ Translation failed, using original text: {str(e)}")
            english_query = transcribed_text
        
        print("🔍 Retrieving relevant context from knowledge base...")
        try:
            if not self.vector_store.is_loaded():
                self.vector_store.load_index()
            
            retrieved_chunks = self.vector_store.search(
                english_query,
                self.embedder,
                k=FAISS_SEARCH_K
            )
        except Exception as e:
            raise RuntimeError(f"Vector retrieval failed: {str(e)}")
        
        if not retrieved_chunks:
            return "I couldn't find relevant information to answer your question."
        
        print(f"✓ Retrieved {len(retrieved_chunks)} relevant chunks")
        
        context = "\n\n".join([chunk for chunk, score in retrieved_chunks])
        prompt = RAG_PROMPT_TEMPLATE.format(
            context=context,
            question=english_query
        )
        
        print("🤖 Generating answer using Cohere LLM...")
        answer = self.llm_client.generate(prompt)
        print("✓ Answer generated")
        return answer
    
    def process_text(self, query: str) -> str:
        """Process text query through RAG pipeline (skip ASR).
        
        Args:
            query: Text query string
        
        Returns:
            Final answer text from LLM
        
        Raises:
            RuntimeError: If any step in the pipeline fails
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        
        print("🌐 Translating to English using Sarvam API...")
        try:
            english_query = self.translator.translate(query)
            print(f"✓ Translated: {english_query}")
        except Exception as e:
            print(f"⚠ Translation failed, using original text: {str(e)}")
            english_query = query
        
        print("🔍 Retrieving relevant context from knowledge base...")
        try:
            if not self.vector_store.is_loaded():
                self.vector_store.load_index()
            
            retrieved_chunks = self.vector_store.search(
                english_query,
                self.embedder,
                k=FAISS_SEARCH_K
            )
        except Exception as e:
            raise RuntimeError(f"Vector retrieval failed: {str(e)}")
        
        if not retrieved_chunks:
            return "I couldn't find relevant information to answer your question."
        
        print(f"✓ Retrieved {len(retrieved_chunks)} relevant chunks")
        
        context = "\n\n".join([chunk for chunk, score in retrieved_chunks])
        prompt = RAG_PROMPT_TEMPLATE.format(
            context=context,
            question=english_query
        )
        
        print("🤖 Generating answer using Cohere LLM...")
        answer = self.llm_client.generate(prompt)
        print("✓ Answer generated")
        return answer
    
    def _call_asr_service(self, audio_path: str) -> str:
        """Call ASR FastAPI service to transcribe audio.
        
        Args:
            audio_path: Path to audio file
        
        Returns:
            Transcribed text
        
        Raises:
            requests.RequestException: If API call fails
            RuntimeError: If transcription fails
        """
        url = f"{self.asr_url}/transcribe"
        
        try:
            with open(audio_path, "rb") as audio_file:
                files = {"audio": (Path(audio_path).name, audio_file, "audio/*")}
                
                response = requests.post(
                    url,
                    files=files,
                    timeout=120
                )
                
                if response.status_code == 200:
                    result = response.json()
                    return result.get("text", "")
                else:
                    print(f"❌ ASR API error: Status {response.status_code}")
                else:
                    error_msg = f"ASR API returned status {response.status_code}"
                    try:
                        error_detail = response.json()
                        error_msg += f": {error_detail}"
                    except:
                        error_msg += f": {response.text}"
                    raise RuntimeError(error_msg)
        
        except requests.Timeout:
            raise RuntimeError("ASR service request timed out")
        
        except requests.RequestException as e:
            raise RuntimeError(f"ASR service request failed: {str(e)}")
        
        except FileNotFoundError:
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
