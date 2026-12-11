"""Gradio UI for voice-enabled RAG chatbot.

Modern, ChatGPT-like interface with audio input and chat history.
"""

import gradio as gr
import numpy as np
import soundfile as sf
import tempfile
from pathlib import Path
from typing import Tuple, Optional

from rag_voice_chat.embeddings.vector_store import VectorStore
from rag_voice_chat.embeddings.embedder import Embedder
from rag_voice_chat.translation.sarvam import SarvamTranslator
from rag_voice_chat.llm.cohere import CohereClient
from rag_voice_chat.rag.pipeline import RAGPipeline


def initialize_pipeline() -> RAGPipeline:
    """Initialize and return RAG pipeline instance.
    
    Returns:
        Initialized RAGPipeline instance
    """
    try:
        embedder = Embedder()
        vector_store = VectorStore()
        translator = SarvamTranslator()
        llm_client = CohereClient()
        
        pipeline = RAGPipeline(
            vector_store=vector_store,
            embedder=embedder,
            translator=translator,
            llm_client=llm_client
        )
        
        try:
            vector_store.load_index()
        except FileNotFoundError:
            print("Warning: FAISS index not found. Please build the index first.")
        
        return pipeline
    
    except Exception as e:
        raise RuntimeError(f"Failed to initialize pipeline: {str(e)}")


def process_audio(
    audio: Optional[Tuple[int, np.ndarray]],
    history: list,
    pipeline: RAGPipeline,
    language: str = "hi",
    ) -> list:
    """Process audio input and return response.
    
    Args:
        audio: Audio input tuple (sample_rate, audio_data) from Gradio
        history: Chat history list
        pipeline: RAGPipeline instance
    
    Returns:
        Updated chat history
    """
    if audio is None:
        return history if history else []
    
    if history is None:
        history = []
    
    formatted_history = []
    for item in history:
        if isinstance(item, dict) and "role" in item and "content" in item:
            formatted_history.append(item)
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            formatted_history.append({"role": "user", "content": item[0]})
            formatted_history.append({"role": "assistant", "content": item[1]})
    
    try:
        sample_rate, audio_data = audio
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            tmp_path = tmp_file.name
            sf.write(tmp_path, audio_data, sample_rate)
        
        answer = pipeline.process_audio(tmp_path, language=language)
        Path(tmp_path).unlink()
        
        formatted_history.append({"role": "user", "content": "🎤 [Audio]"})
        formatted_history.append({"role": "assistant", "content": answer})
        
        return formatted_history
    
    except Exception as e:
        error_msg = f"Error processing audio: {str(e)}"
        formatted_history.append({"role": "user", "content": "🎤 [Audio]"})
        formatted_history.append({"role": "assistant", "content": f"❌ {error_msg}"})
        return formatted_history


def process_text(
    message: str,
    history: list,
    pipeline: RAGPipeline,
    language: str = "en",
) -> Tuple[list, str]:
    """Process text input and return response.
    
    Args:
        message: User text message
        history: Chat history list
        pipeline: RAGPipeline instance
    
    Returns:
        Updated chat history and empty message string
    """
    if not message or not message.strip():
        return history, ""
    
    if history is None:
        history = []
    
    formatted_history = []
    for item in history:
        if isinstance(item, dict) and "role" in item and "content" in item:
            formatted_history.append(item)
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            formatted_history.append({"role": "user", "content": item[0]})
            formatted_history.append({"role": "assistant", "content": item[1]})
    
    try:
        answer = pipeline.process_text(message, language=language)
        
        formatted_history.append({"role": "user", "content": message})
        formatted_history.append({"role": "assistant", "content": answer})
        
        return formatted_history, ""
    
    except Exception as e:
        error_msg = f"Error processing text: {str(e)}"
        formatted_history.append({"role": "user", "content": message})
        formatted_history.append({"role": "assistant", "content": f"❌ {error_msg}"})
        return formatted_history, ""


def create_ui() -> gr.Blocks:
    """Create and return Gradio interface.
    
    Returns:
        Gradio Blocks interface
    """
    try:
        pipeline = initialize_pipeline()
    except Exception as e:
        print(f"Warning: Pipeline initialization failed: {e}")
        pipeline = None
    
    css = """
    .gradio-container {
        max-width: 900px !important;
        margin: auto !important;
    }
    .chatbot {
        height: 600px !important;
    }
    """
    
    with gr.Blocks(css=css, theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # 🎤 Vaani — RVU SoCSE Assistant
            
            Ask RV University SoCSE questions in English, Hindi, or Kannada using voice or text.
            """,
            elem_classes="header"
        )
        
        chatbot = gr.Chatbot(
            label="Conversation",
            height=600,
            show_label=False,
            container=True
        )
        
        pipeline_state = gr.State(value=pipeline)
        history_state = gr.State(value=[])
        
        with gr.Row():
            language_input = gr.Dropdown(
                choices=[("English", "en"), ("Hindi", "hi"), ("Kannada", "kn")],
                value="en",
                label="Response language",
            )
            audio_input = gr.Audio(
                label="🎤 Record or Upload Audio",
                type="numpy",
                sources=["microphone", "upload"]
            )
            
            with gr.Column(scale=4):
                text_input = gr.Textbox(
                    label="Or type your question",
                    placeholder="Ask a question...",
                    lines=2
                )
        
        with gr.Row():
            audio_btn = gr.Button("🎤 Process Audio", variant="primary")
            text_btn = gr.Button("💬 Send Message", variant="primary")
            clear_btn = gr.Button("🗑️ Clear Chat")
        
        audio_btn.click(
            fn=process_audio,
            inputs=[audio_input, history_state, pipeline_state, language_input],
            outputs=[chatbot]
        )
        
        text_btn.click(
            fn=process_text,
            inputs=[text_input, history_state, pipeline_state, language_input],
            outputs=[chatbot, text_input]
        )
        
        text_input.submit(
            fn=process_text,
            inputs=[text_input, history_state, pipeline_state, language_input],
            outputs=[chatbot, text_input]
        )
        
        clear_btn.click(
            fn=lambda: ([], []),
            inputs=[],
            outputs=[chatbot, history_state]
        )
        
        gr.Markdown(
            """
            ---
            **Note:** Make sure the ASR service is running and the FAISS index is built before using the chatbot.
            """,
            elem_classes="footer"
        )
    
    return demo


def main():
    """Main entry point for Gradio app."""
    demo = create_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )


if __name__ == "__main__":
    main()
