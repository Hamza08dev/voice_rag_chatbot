"""FastAPI service for ASR transcription.

Provides REST API endpoint for audio transcription using IndicConformer.
Loads the model once at startup for efficient reuse.
"""

import tempfile
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import uvicorn

from rag_voice_chat.asr.model import ASRModel
from rag_voice_chat.config import ASR_API_PORT, ASR_LANGUAGE


app = FastAPI(
    title="ASR Transcription Service",
    description="IndicConformer-based speech-to-text transcription API",
    version="1.0.0"
)

# Global ASR model instance (loaded at startup)
asr_model: ASRModel = None


class TranscriptionResponse(BaseModel):
    """Response model for transcription endpoint."""
    text: str
    status: str = "success"


@app.on_event("startup")
async def startup_event():
    """Load ASR model when the server starts."""
    global asr_model
    try:
        print("Loading IndicConformer ASR model...")
        asr_model = ASRModel(language=ASR_LANGUAGE)
        print("ASR model loaded successfully!")
    except Exception as e:
        print(f"ERROR: Failed to load ASR model: {e}")
        print("Server will start but transcription will fail until model is loaded.")
        asr_model = None


@app.get("/")
async def root():
    """Health check endpoint."""
    model_status = "loaded" if asr_model is not None else "not loaded"
    return {
        "status": "healthy",
        "service": "ASR Transcription",
        "model_status": model_status
    }


@app.post("/transcribe", response_model=TranscriptionResponse)
async def transcribe_endpoint(
    audio: UploadFile = File(...),
    language: str = "hi",
):
    """Transcribe audio file to text.
    
    Args:
        audio: Audio file (WAV, MP3, M4A, FLAC)
    
    Returns:
        JSON response with transcribed text
    
    Raises:
        HTTPException: If transcription fails
    """
    # Validate file type
    valid_extensions = [".wav", ".mp3", ".m4a", ".flac"]
    file_extension = Path(audio.filename).suffix.lower()
    
    if file_extension not in valid_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format: {file_extension}. "
                   f"Supported formats: {', '.join(valid_extensions)}"
        )
    
    # Save uploaded file to temporary location
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=file_extension
    ) as tmp_file:
        try:
            # Write uploaded content to temp file
            content = await audio.read()
            tmp_file.write(content)
            tmp_file_path = tmp_file.name
            
            # Transcribe audio
            try:
                if asr_model is None:
                    raise HTTPException(
                        status_code=503,
                        detail="ASR model not loaded. Please check server logs."
                    )
                
                transcribed_text = asr_model.transcribe(
                    tmp_file_path, language=language
                )
                
                return TranscriptionResponse(
                    text=transcribed_text,
                    status="success"
                )
            
            except FileNotFoundError as e:
                raise HTTPException(
                    status_code=404,
                    detail=f"Audio file not found: {str(e)}"
                )
            
            except ValueError as e:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid audio file: {str(e)}"
                )
            
            except RuntimeError as e:
                raise HTTPException(
                    status_code=500,
                    detail=f"Transcription failed: {str(e)}"
                )
            
            except Exception as e:
                raise HTTPException(
                    status_code=500,
                    detail=f"Unexpected error: {str(e)}"
                )
        
        finally:
            # Clean up temporary file
            try:
                Path(tmp_file_path).unlink()
            except Exception:
                pass


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {str(exc)}"}
    )


def run_server(host: str = "0.0.0.0", port: int = ASR_API_PORT):
    """Run the ASR API server.
    
    Args:
        host: Host to bind to (default: 0.0.0.0)
        port: Port to bind to (default: from config)
    """
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_server()
