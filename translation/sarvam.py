"""Sarvam Translation API wrapper."""

import time
from typing import Optional

import requests

from rag_voice_chat.config import SARVAM_API_KEY, SARVAM_API_URL


class SarvamTranslator:
    def __init__(self, api_key: Optional[str] = None, api_url: Optional[str] = None):
        self.api_key = api_key or SARVAM_API_KEY
        self.api_url = api_url or SARVAM_API_URL
        if not self.api_key:
            raise ValueError("Sarvam API key not provided. Set SARVAM_API_KEY.")

    def translate(
        self,
        text: str,
        source_lang: str = "hi-IN",
        target_lang: str = "en-IN",
    ) -> str:
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty")
        if source_lang == target_lang:
            return text
        payload = {
            "input": text,
            "source_language_code": source_lang,
            "target_language_code": target_lang,
            "model": "sarvam-translate:v1",
        }
        headers = {
            "api-subscription-key": self.api_key,
            "Content-Type": "application/json",
        }
        for attempt in range(3):
            try:
                response = requests.post(
                    self.api_url, headers=headers, json=payload, timeout=30
                )
                if response.status_code == 200:
                    result = response.json()
                    for key in ("translated_text", "text", "output"):
                        if result.get(key):
                            return result[key]
                    raise RuntimeError(f"Unexpected API response structure: {result}")
                if response.status_code == 429 and attempt < 2:
                    time.sleep(2**attempt)
                    continue
                raise RuntimeError(
                    f"Translation failed with status {response.status_code}: "
                    f"{response.text}"
                )
            except requests.Timeout as exc:
                if attempt == 2:
                    raise RuntimeError("Sarvam API request timed out") from exc
            except requests.RequestException as exc:
                if attempt == 2:
                    raise RuntimeError(f"Sarvam API request failed: {exc}") from exc
        raise RuntimeError("Translation failed after all retry attempts")
