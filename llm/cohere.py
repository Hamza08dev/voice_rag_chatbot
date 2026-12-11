"""Cohere chat API client."""

from typing import Optional

import requests

from rag_voice_chat.config import (
    COHERE_API_KEY,
    COHERE_MAX_TOKENS,
    COHERE_MODEL,
    COHERE_TEMPERATURE,
)


class CohereClient:
    def __init__(self, api_key: Optional[str] = None, default_model: Optional[str] = None):
        self.api_key = (api_key or COHERE_API_KEY).strip()
        self.default_model = default_model or COHERE_MODEL
        if not self.api_key:
            raise ValueError("Cohere API key not provided. Set COHERE_API_KEY.")

    def generate(
        self,
        prompt: str,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        system_prompt: Optional[str] = None,
    ) -> str:
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")
        payload = {
            "message": prompt,
            "model": model or self.default_model,
            "max_tokens": max_tokens or COHERE_MAX_TOKENS,
            "temperature": (
                COHERE_TEMPERATURE if temperature is None else temperature
            ),
        }
        if system_prompt:
            payload["preamble"] = system_prompt
        response = requests.post(
            "https://api.cohere.com/v1/chat",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            json=payload,
            timeout=60,
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"Cohere generation failed with status {response.status_code}: "
                f"{response.text}"
            )
        result = response.json()
        if not result.get("text"):
            raise RuntimeError(f"Unexpected Cohere response structure: {result}")
        return result["text"]
