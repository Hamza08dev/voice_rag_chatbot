"""Cohere LLM client for text generation.

Provides interface to Cohere API for text generation.
"""

import requests
import time
from typing import Optional

from rag_voice_chat.config import (
    COHERE_API_KEY,
    COHERE_MODEL,
    COHERE_MAX_TOKENS,
    COHERE_TEMPERATURE
)


class CohereClient:
    """Client for Cohere API.
    
    Handles API authentication, request formatting, and response parsing.
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        default_model: Optional[str] = None
    ):
        """Initialize Cohere client.
        
        Args:
            api_key: Cohere API key (default: from config)
            default_model: Default model to use (default: from config)
        """
        self.api_key = api_key or COHERE_API_KEY
        self.default_model = default_model or COHERE_MODEL
        self.api_url = "https://api.cohere.com/v1/chat"
        
        # Strip whitespace from API key
        if self.api_key:
            self.api_key = self.api_key.strip()
        
        if not self.api_key:
            raise ValueError(
                "Cohere API key not provided. "
                "Set COHERE_API_KEY environment variable. "
                "Get your API key from: https://dashboard.cohere.com/api-keys"
            )
    
    def generate(
        self,
        prompt: str,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        system_prompt: Optional[str] = None
    ) -> str:
        """Generate text using Cohere API.
        
        Args:
            prompt: User prompt/message
            model: Model to use (default: self.default_model)
            max_tokens: Maximum tokens to generate (default: from config)
            temperature: Sampling temperature (default: from config)
            system_prompt: Optional system prompt (prepended to prompt)
        
        Returns:
            Generated text string
        
        Raises:
            ValueError: If prompt is empty
            requests.RequestException: If API request fails
            RuntimeError: If generation fails
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty")
        
        model = model or self.default_model
        max_tokens = max_tokens or COHERE_MAX_TOKENS
        temperature = temperature if temperature is not None else COHERE_TEMPERATURE
        
        # Prepare request payload for Chat API
        payload = {
            "message": prompt,
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature
        }
        
        # Add preamble (system prompt) if provided
        if system_prompt:
            payload["preamble"] = system_prompt
        
        # Prepare headers
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        max_retries = 3
        retry_delay = 2
        
        for attempt in range(max_retries):
            try:
                response = requests.post(
                    self.api_url,
                    headers=headers,
                    json=payload,
                    timeout=60
                )
                
                if response.status_code == 200:
                    result = response.json()
                    
                    # Extract generated text from Chat API response
                    if "text" in result:
                        return result["text"]
                    
                    # Fallback: check for error or unexpected structure
                    raise RuntimeError(f"Unexpected API response structure: {result}")
                
                elif response.status_code == 401:
                    raise RuntimeError(
                        "Cohere API authentication failed. "
                        "Please check your API key is correct. "
                        "Get your API key from: https://dashboard.cohere.com/api-keys"
                    )
                
                elif response.status_code == 429:
                    # Rate limit - wait and retry
                    if attempt < max_retries - 1:
                        retry_after = response.headers.get("Retry-After")
                        if retry_after:
                            wait_time = int(retry_after)
                        else:
                            wait_time = retry_delay * (2 ** attempt)
                        
                        time.sleep(wait_time)
                        continue
                    else:
                        raise RuntimeError(
                            "Cohere API rate limit exceeded. "
                            "Please wait a few minutes and try again."
                        )
                
                else:
                    # Other HTTP errors
                    error_msg = f"Generation failed with status {response.status_code}"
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
                    raise RuntimeError("Cohere API request timed out")
            
            except requests.RequestException as e:
                if attempt < max_retries - 1:
                    time.sleep(retry_delay * (2 ** attempt))
                    continue
                else:
                    raise RuntimeError(f"Cohere API request failed: {str(e)}")
        
        raise RuntimeError("Text generation failed after all retry attempts")
