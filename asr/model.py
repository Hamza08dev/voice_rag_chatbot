"""IndicConformer ASR model for speech-to-text transcription.

Supports Hindi and other Indic languages using IndicConformer models via Hugging Face.
"""

import os
from pathlib import Path
from typing import Optional
import numpy as np

from rag_voice_chat.config import ASR_LANGUAGE, ASR_MODEL_NAME, ASR_DECODER, SUPPORTED_LANGUAGES


class ASRModel:
    """IndicConformer ASR model wrapper using Hugging Face transformers.
    
    Loads the model once and reuses it for multiple transcriptions.
    """
    
    def __init__(
        self,
        model_name: str = ASR_MODEL_NAME,
        language: str = ASR_LANGUAGE,
        decoder: str = ASR_DECODER
    ):
        """Initialize ASR model.
        
        Args:
            model_name: Hugging Face model identifier (default: multilingual model)
            language: Default language code (default: "hi" for Hindi)
            decoder: Decoding method - "ctc" or "rnnt" (default: from config)
        """
        self.model_name = model_name
        self.language = language
        self.decoder = decoder
        self.model = None
        self.device = None
        self._load_model()
    
    def _load_model(self) -> None:
        """Load the IndicConformer model from Hugging Face."""
        try:
            import torch
            from transformers import AutoModel
            import os
            import warnings
            
            print(f"Loading IndicConformer model from Hugging Face: {self.model_name}...")
            
            # Determine device
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            device_name = "GPU" if self.device.type == "cuda" else "CPU"
            print(f"Using device: {device_name}")
            
            os.environ.setdefault("HF_HUB_DISABLE_EXPERIMENTAL_WARNING", "1")
            os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
            os.environ.setdefault("ORT_DISABLE_ONNX_OPTIMIZATIONS", "1")
            os.environ.setdefault("HF_HUB_DISABLE_SAFETENSORS_WARNING", "1")
            
            warnings.filterwarnings("ignore", category=UserWarning, message=".*onnx.*")
            warnings.filterwarnings("ignore", category=FutureWarning, message=".*onnx.*")
            warnings.filterwarnings("ignore", message=".*404.*")
            
            print("Downloading model (this may take a few minutes on first run)...")
            self.model = AutoModel.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                local_files_only=False
            )
            self.model.eval()
            self.model = self.model.to(self.device)
            
            print(f"Using {self.decoder.upper()} decoding")
            print("IndicConformer model loaded successfully!")
        
        except ImportError as e:
            raise ImportError(
                f"Required libraries not installed: {str(e)}\n"
                "Install with: pip install torch transformers onnx onnxruntime"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to load ASR model: {str(e)}")
    
    def transcribe(
        self,
        audio_path: str,
        language: Optional[str] = None,
        decoder: Optional[str] = None
    ) -> str:
        """Transcribe audio file to text.
        
        Args:
            audio_path: Path to audio file
            language: Language code (default: self.language)
            decoder: Decoding method - "ctc" or "rnnt" (default: self.decoder)
        
        Returns:
            Transcribed text string
        
        Raises:
            FileNotFoundError: If audio file doesn't exist
            ValueError: If audio file format is unsupported
            RuntimeError: If transcription fails
        """
        try:
            import torch
        except ImportError:
            raise ImportError("torch is required for transcription")
        
        audio_path = Path(audio_path)
        
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        # Validate audio format
        valid_extensions = [".wav", ".mp3", ".m4a", ".flac"]
        if audio_path.suffix.lower() not in valid_extensions:
            raise ValueError(
                f"Unsupported audio format: {audio_path.suffix}. "
                f"Supported formats: {', '.join(valid_extensions)}"
            )
        
        if self.model is None:
            raise RuntimeError("ASR model not loaded. Call _load_model() first.")
        
        try:
            # Use specified language or default
            lang = language or self.language
            if lang not in SUPPORTED_LANGUAGES:
                raise ValueError(
                    f"Unsupported ASR language '{lang}'. "
                    f"Choose from {', '.join(SUPPORTED_LANGUAGES)}."
                )
            dec = decoder or self.decoder
            
            # Use soundfile instead of torchaudio to avoid Windows compatibility issues
            target_sample_rate = 16000
            try:
                import soundfile as sf
                audio_np, sr = sf.read(str(audio_path), dtype="float32")
                if getattr(audio_np, "ndim", 1) > 1:
                    audio_np = np.mean(audio_np, axis=1)
            except Exception:
                import librosa
                audio_np, sr = librosa.load(str(audio_path), sr=None, mono=True)

            if sr != target_sample_rate:
                import librosa
                audio_np = librosa.resample(audio_np, orig_sr=sr, target_sr=target_sample_rate)
                sr = target_sample_rate

            wav = torch.from_numpy(np.asarray(audio_np, dtype=np.float32)).unsqueeze(0)  # [1, T]
            
            # Move to device
            wav = wav.to(self.device)
            
            # Perform transcription
            transcription = self.model(wav, lang, dec)
            
            return transcription
        
        except Exception as e:
            raise RuntimeError(f"Transcription failed: {str(e)}")


def transcribe_audio(
    audio_path: str,
    language: str = ASR_LANGUAGE,
    model_name: Optional[str] = None
) -> str:
    """Transcribe audio file to text using IndicConformer model.
    
    Convenience function that creates a temporary ASRModel instance.
    For better performance, use ASRModel class directly and reuse the instance.
    
    Args:
        audio_path: Path to audio file (WAV, MP3, etc.)
        language: Language code (default: "hi" for Hindi)
        model_name: Hugging Face model identifier (default: multilingual model)
    
    Returns:
        Transcribed text string
    
    Raises:
        FileNotFoundError: If audio file doesn't exist
        ValueError: If audio file format is unsupported
        RuntimeError: If transcription fails
    """
    model = ASRModel(model_name=model_name, language=language)
    return model.transcribe(audio_path, language)


def load_audio_file(audio_path: str) -> np.ndarray:
    """Load audio file and return as numpy array.
    
    Args:
        audio_path: Path to audio file
    
    Returns:
        Audio data as numpy array (samples, channels)
    """
    try:
        import librosa
        # Load audio file
        audio, sr = librosa.load(audio_path, sr=16000)  # 16kHz sample rate
        return audio, sr
    except ImportError:
        raise ImportError(
            "librosa library required for audio processing. "
            "Install with: pip install librosa"
        )

