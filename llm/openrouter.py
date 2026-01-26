"""OpenRouter LLM client for text generation.

Provides interface to OpenRouter API for accessing various LLM models.
"""

import requests
import time
from typing import Optional, Dict, Any

from rag_voice_chat.config import (
    OPENROUTER_API_KEY,
    OPENROUTER_API_URL,
    OPENROUTER_MODEL,
    OPENROUTER_MAX_TOKENS,
    OPENROUTER_TEMPERATURE
)


class OpenRouterClient:
    """Client for OpenRouter API.
    
    Handles API authentication, request formatting, and response parsing.
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        api_url: Optional[str] = None,
        default_model: Optional[str] = None
    ):
        """Initialize OpenRouter client.
        
        Args:
            api_key: OpenRouter API key (default: from config)
            api_url: OpenRouter API URL (default: from config)
            default_model: Default model to use (default: from config)
        """
        self.api_key = api_key or OPENROUTER_API_KEY
        self.api_url = api_url or OPENROUTER_API_URL
        self.default_model = default_model or OPENROUTER_MODEL
        
        # Strip whitespace from API key
        if self.api_key:
            self.api_key = self.api_key.strip()
        
        if not self.api_key:
            raise ValueError(
                "OpenRouter API key not provided. "
                "Set OPENROUTER_API_KEY environment variable."
            )
        
        # Debug: Verify API key is set (show first/last 4 chars only for security)
        if len(self.api_key) > 8:
            masked_key = f"{self.api_key[:4]}...{self.api_key[-4:]}"
            print(f"OpenRouter API key loaded: {masked_key} (length: {len(self.api_key)})")
        else:
            print(f"Warning: OpenRouter API key seems too short: {len(self.api_key)} characters")
    
    def generate(
        self,
        prompt: str,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        system_prompt: Optional[str] = None
    ) -> str:
        """Generate text using OpenRouter API.
        
        Args:
            prompt: User prompt/message
            model: Model to use (default: self.default_model)
            max_tokens: Maximum tokens to generate (default: from config)
            temperature: Sampling temperature (default: from config)
            system_prompt: Optional system prompt for chat models
        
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
        max_tokens = max_tokens or OPENROUTER_MAX_TOKENS
        temperature = temperature if temperature is not None else OPENROUTER_TEMPERATURE
        
        # Prepare messages for chat API
        messages = []
        
        if system_prompt:
            messages.append({
                "role": "system",
                "content": system_prompt
            })
        
        messages.append({
            "role": "user",
            "content": prompt
        })
        
        # Prepare API request
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/rag-voice-chat",  # Optional: for tracking
            "X-Title": "RAG Voice Chatbot"  # Optional: for tracking
        }
        
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature
        }
        
        # Debug: Log request details (without exposing full API key)
        print(f"Making OpenRouter API request to: {self.api_url}")
        print(f"Model: {model}")
        print(f"API Key present: {'Yes' if self.api_key else 'No'} (length: {len(self.api_key) if self.api_key else 0})")
        
        # Make API request with retry logic
        # Free models have very strict rate limits (often 1-2 requests per minute)
        # Use fewer retries but much longer delays
        max_retries = 3
        retry_delay = 30  # Start with 30 seconds for free models
        
        for attempt in range(max_retries):
            try:
                response = requests.post(
                    self.api_url,
                    headers=headers,
                    json=payload,
                    timeout=60  # LLM requests can take longer
                )
                
                # Check for successful response
                if response.status_code == 200:
                    result = response.json()
                    print("✅ OpenRouter API request successful!")
                    
                    # Extract generated text from response
                    if "choices" in result and len(result["choices"]) > 0:
                        choice = result["choices"][0]
                        if "message" in choice:
                            return choice["message"]["content"]
                        elif "text" in choice:
                            return choice["text"]
                    
                    # Fallback: return raw response if structure is unexpected
                    raise RuntimeError(f"Unexpected API response structure: {result}")
                
                elif response.status_code == 401:
                    # Get more details about the auth failure
                    try:
                        error_detail = response.json()
                        print(f"❌ Authentication failed. Response: {error_detail}")
                    except:
                        print(f"❌ Authentication failed. Response text: {response.text}")
                    
                    raise RuntimeError(
                        "OpenRouter API authentication failed. "
                        "Please check your API key is correct and set in the environment variable."
                    )
                
                elif response.status_code == 429:
                    # Rate limit - wait and retry with exponential backoff
                    if attempt < max_retries - 1:
                        # Check for retry-after header
                        retry_after = response.headers.get("Retry-After")
                        if retry_after:
                            wait_time = int(retry_after)
                        else:
                            # For free models, use longer delays: 30s, 60s
                            wait_time = retry_delay * (attempt + 1)
                        
                        print(f"⚠️ Rate limit hit. Free models allow ~1-2 requests/minute.")
                        print(f"   Waiting {wait_time} seconds before retry {attempt + 1}/{max_retries}...")
                        print(f"   Tip: Wait 60+ seconds between requests for free models.")
                        time.sleep(wait_time)
                        continue
                    else:
                        raise RuntimeError(
                            "OpenRouter API rate limit exceeded after all retries. "
                            "Free models allow only 1-2 requests per minute. "
                            "Please wait 60+ seconds before trying again, "
                            "or consider using a paid model for better rate limits."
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
                    raise RuntimeError("OpenRouter API request timed out")
            
            except requests.RequestException as e:
                if attempt < max_retries - 1:
                    time.sleep(retry_delay * (2 ** attempt))
                    continue
                else:
                    raise RuntimeError(f"OpenRouter API request failed: {str(e)}")
        
        raise RuntimeError("Text generation failed after all retry attempts")
