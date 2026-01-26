"""Sarvam Translation API wrapper for text translation.

Translates text from Indian languages to English using Sarvam AI API.
"""

import requests
from typing import Optional
import time

from rag_voice_chat.config import (
    SARVAM_API_KEY,
    SARVAM_API_URL,
    TRANSLATION_SOURCE_LANG,
    TRANSLATION_TARGET_LANG
)


class SarvamTranslator:
    """Wrapper for Sarvam Translation API.
    
    Handles API authentication, request formatting, and error handling.
    """
    
    def __init__(self, api_key: Optional[str] = None, api_url: Optional[str] = None):
        """Initialize Sarvam translator.
        
        Args:
            api_key: Sarvam API key (default: from config)
            api_url: Sarvam API URL (default: from config)
        """
        self.api_key = api_key or SARVAM_API_KEY
        self.api_url = api_url or SARVAM_API_URL
        
        if not self.api_key:
            raise ValueError(
                "Sarvam API key not provided. "
                "Set SARVAM_API_KEY environment variable."
            )
    
    def translate(
        self,
        text: str,
        source_lang: str = TRANSLATION_SOURCE_LANG,
        target_lang: str = TRANSLATION_TARGET_LANG
    ) -> str:
        """Translate text from source language to target language.
        
        Args:
            text: Text to translate
            source_lang: Source language code (default: "hi" for Hindi)
            target_lang: Target language code (default: "en" for English)
        
        Returns:
            Translated text string
        
        Raises:
            ValueError: If input text is empty
            requests.RequestException: If API request fails
            RuntimeError: If translation fails
        """
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty")
        
        # If already in target language, return as-is
        if source_lang == target_lang:
            return text
        
        # Prepare API request
        # Sarvam API uses api-subscription-key header, not Authorization Bearer
        headers = {
            "api-subscription-key": self.api_key,
            "Content-Type": "application/json"
        }
        
        # Sarvam API uses different parameter names
        payload = {
            "input": text,
            "source_language_code": source_lang,
            "target_language_code": target_lang,
            "model": "sarvam-translate:v1"  # Use the translation model
        }
        
        # Make API request with retry logic
        max_retries = 3
        retry_delay = 1
        
        for attempt in range(max_retries):
            try:
                response = requests.post(
                    self.api_url,
                    headers=headers,
                    json=payload,
                    timeout=30
                )
                
                if response.status_code == 200:
                    result = response.json()
                    
                    if "translated_text" in result:
                        translated = result["translated_text"]
                        print(f"✓ Sarvam API response: Status {response.status_code}")
                        return translated
                    elif "text" in result:
                        translated = result["text"]
                        print(f"✓ Sarvam API response: Status {response.status_code}")
                        return translated
                    elif "output" in result:
                        translated = result["output"]
                        print(f"✓ Sarvam API response: Status {response.status_code}")
                        return translated
                    else:
                        raise RuntimeError(f"Unexpected API response structure: {result}")
                
                elif response.status_code == 401:
                    print(f"❌ Sarvam API authentication failed: Status {response.status_code}")
                    raise RuntimeError(
                        "Sarvam API authentication failed. "
                        "Please check your API key."
                    )
                
                elif response.status_code == 429:
                    print(f"⚠ Rate limit hit: Status {response.status_code}")
                    if attempt < max_retries - 1:
                        wait_time = retry_delay * (2 ** attempt)
                        print(f"   Retrying in {wait_time} seconds...")
                        time.sleep(wait_time)
                        continue
                    else:
                        raise RuntimeError(
                            "Sarvam API rate limit exceeded. "
                            "Please try again later."
                        )
                
                else:
                    print(f"❌ Sarvam API error: Status {response.status_code}")
                    error_msg = f"Translation failed with status {response.status_code}"
                    try:
                        error_detail = response.json()
                        error_msg += f": {error_detail}"
                    except:
                        error_msg += f": {response.text}"
                    
                    raise RuntimeError(error_msg)
            
            except requests.Timeout:
                if attempt < max_retries - 1:
                    time.sleep(retry_delay * (2 ** attempt))
                    continue
                else:
                    raise RuntimeError("Sarvam API request timed out")
            
            except requests.RequestException as e:
                if attempt < max_retries - 1:
                    time.sleep(retry_delay * (2 ** attempt))
                    continue
                else:
                    raise RuntimeError(f"Sarvam API request failed: {str(e)}")
        
        raise RuntimeError("Translation failed after all retry attempts")
