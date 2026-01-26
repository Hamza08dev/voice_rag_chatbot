"""Google Gemini LLM client for text generation.

Provides interface to Google Gemini API for text generation.
"""

import requests
import time
from typing import Optional

from rag_voice_chat.config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GEMINI_MAX_TOKENS,
    GEMINI_TEMPERATURE
)


class GeminiClient:
    """Client for Google Gemini API.
    
    Handles API authentication, request formatting, and response parsing.
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        default_model: Optional[str] = None
    ):
        """Initialize Gemini client.
        
        Args:
            api_key: Gemini API key (default: from config)
            default_model: Default model to use (default: from config)
        """
        self.api_key = api_key or GEMINI_API_KEY
        self.default_model = default_model or GEMINI_MODEL
        self.api_url = "https://generativelanguage.googleapis.com/v1beta/models"
        
        # Strip whitespace from API key
        if self.api_key:
            self.api_key = self.api_key.strip()
        
        if not self.api_key:
            raise ValueError(
                "Gemini API key not provided. "
                "Set GEMINI_API_KEY environment variable. "
                "Get your free API key from: https://aistudio.google.com/apikey"
            )
        
        # Debug: Verify API key is set
        if len(self.api_key) > 8:
            masked_key = f"{self.api_key[:4]}...{self.api_key[-4:]}"
            print(f"Gemini API key loaded: {masked_key} (length: {len(self.api_key)})")
        else:
            print(f"Warning: Gemini API key seems too short: {len(self.api_key)} characters")
    
    def generate(
        self,
        prompt: str,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        system_prompt: Optional[str] = None
    ) -> str:
        """Generate text using Gemini API.
        
        Args:
            prompt: User prompt/message
            model: Model to use (default: self.default_model)
            max_tokens: Maximum tokens to generate (default: from config)
            temperature: Sampling temperature (default: from config)
            system_prompt: Optional system prompt (Gemini uses system_instruction)
        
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
        max_tokens = max_tokens or GEMINI_MAX_TOKENS
        temperature = temperature if temperature is not None else GEMINI_TEMPERATURE
        
        # Gemini API endpoint
        url = f"{self.api_url}/{model}:generateContent"
        
        # Prepare request payload
        payload = {
            "contents": [{
                "parts": [{
                    "text": prompt
                }]
            }],
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": temperature
            }
        }
        
        # Add system instruction if provided
        if system_prompt:
            payload["systemInstruction"] = {
                "parts": [{
                    "text": system_prompt
                }]
            }
        
        # Prepare headers
        headers = {
            "Content-Type": "application/json"
        }
        
        # Make API request with retry logic
        max_retries = 3
        retry_delay = 2
        
        print(f"Making Gemini API request to: {url}")
        print(f"Model: {model}")
        print(f"API Key present: {'Yes' if self.api_key else 'No'} (length: {len(self.api_key) if self.api_key else 0})")
        
        for attempt in range(max_retries):
            try:
                # Gemini API uses API key as query parameter
                response = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    params={"key": self.api_key},
                    timeout=60
                )
                
                # Check for successful response
                if response.status_code == 200:
                    result = response.json()
                    print("✅ Gemini API request successful!")
                    
                    # Extract generated text from response
                    if "candidates" in result and len(result["candidates"]) > 0:
                        candidate = result["candidates"][0]
                        if "content" in candidate and "parts" in candidate["content"]:
                            parts = candidate["content"]["parts"]
                            if len(parts) > 0 and "text" in parts[0]:
                                return parts[0]["text"]
                    
                    # Fallback: check for error or unexpected structure
                    raise RuntimeError(f"Unexpected API response structure: {result}")
                
                elif response.status_code == 401:
                    try:
                        error_detail = response.json()
                        print(f"❌ Authentication failed. Response: {error_detail}")
                    except:
                        print(f"❌ Authentication failed. Response text: {response.text}")
                    
                    raise RuntimeError(
                        "Gemini API authentication failed. "
                        "Please check your API key is correct. "
                        "Get your free API key from: https://aistudio.google.com/apikey"
                    )
                
                elif response.status_code == 429:
                    # Rate limit - wait and retry
                    if attempt < max_retries - 1:
                        retry_after = response.headers.get("Retry-After")
                        if retry_after:
                            wait_time = int(retry_after)
                        else:
                            wait_time = retry_delay * (2 ** attempt)
                        
                        print(f"⚠️ Rate limit hit. Waiting {wait_time} seconds before retry {attempt + 1}/{max_retries}...")
                        time.sleep(wait_time)
                        continue
                    else:
                        raise RuntimeError(
                            "Gemini API rate limit exceeded. "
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
                    raise RuntimeError("Gemini API request timed out")
            
            except requests.RequestException as e:
                if attempt < max_retries - 1:
                    time.sleep(retry_delay * (2 ** attempt))
                    continue
                else:
                    raise RuntimeError(f"Gemini API request failed: {str(e)}")
        
        raise RuntimeError("Text generation failed after all retry attempts")
