"""Multi-provider LLM API client."""

import httpx
from typing import List, Dict, Any, Optional
from .config import (
    OPENROUTER_API_KEY, GEMINI_API_KEY, DEEPSEEK_API_KEY,
    OPENROUTER_API_URL, GEMINI_API_URL, DEEPSEEK_API_URL,
    get_provider_and_model
)


async def _query_openrouter(
    model: str,
    messages: List[Dict[str, str]],
    timeout: float = 120.0
) -> Optional[Dict[str, Any]]:
    """Query OpenRouter API."""
    if not OPENROUTER_API_KEY:
        print("Error: OPENROUTER_API_KEY not set")
        return None

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model,
        "messages": messages,
    }

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                OPENROUTER_API_URL,
                headers=headers,
                json=payload
            )
            response.raise_for_status()

            data = response.json()
            message = data['choices'][0]['message']

            return {
                'content': message.get('content'),
                'reasoning_details': message.get('reasoning_details')
            }
    except Exception as e:
        print(f"Error querying OpenRouter model {model}: {e}")
        return None


async def _query_gemini(
    model: str,
    messages: List[Dict[str, str]],
    timeout: float = 120.0
) -> Optional[Dict[str, Any]]:
    """Query Google Gemini API directly."""
    if not GEMINI_API_KEY:
        print("Error: GEMINI_API_KEY not set")
        return None

    # Convert messages to Gemini format
    # Gemini expects a list of Content objects with 'parts' and 'role'
    # Role mapping: 'user' -> 'user', 'assistant' -> 'model'
    contents = []
    for msg in messages:
        role = "user" if msg["role"] == "user" else "model"
        contents.append({
            "role": role,
            "parts": [{"text": msg["content"]}]
        })

    payload = {
        "contents": contents,
        "generationConfig": {
            "temperature": 0.7,
            "topP": 0.8,
        }
    }

    url = GEMINI_API_URL.format(model=model)
    full_url = f"{url}?key={GEMINI_API_KEY}"

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                full_url,
                json=payload
            )
            response.raise_for_status()

            data = response.json()
            
            # Extract text from response
            # Gemini returns candidates[0].content.parts[0].text
            if 'candidates' in data and len(data['candidates']) > 0:
                candidate = data['candidates'][0]
                if 'content' in candidate and 'parts' in candidate['content']:
                    text = candidate['content']['parts'][0].get('text', '')
                    return {
                        'content': text,
                        'reasoning_details': None  # Gemini doesn't provide reasoning details
                    }
            
            print(f"Unexpected Gemini response format: {data}")
            return None
    except Exception as e:
        print(f"Error querying Gemini model {model}: {e}")
        return None


async def _query_deepseek(
    model: str,
    messages: List[Dict[str, str]],
    timeout: float = 120.0
) -> Optional[Dict[str, Any]]:
    """Query DeepSeek API directly."""
    if not DEEPSEEK_API_KEY:
        print("Error: DEEPSEEK_API_KEY not set")
        return None

    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model,
        "messages": messages,
        "stream": False
    }

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                DEEPSEEK_API_URL,
                headers=headers,
                json=payload
            )
            response.raise_for_status()

            data = response.json()
            message = data['choices'][0]['message']

            return {
                'content': message.get('content'),
                'reasoning_details': None  # DeepSeek doesn't provide reasoning details
            }
    except Exception as e:
        print(f"Error querying DeepSeek model {model}: {e}")
        return None


async def query_model(
    model: str,
    messages: List[Dict[str, str]],
    timeout: float = 120.0
) -> Optional[Dict[str, Any]]:
    """
    Query a single model, automatically routing to the appropriate provider.

    Args:
        model: Model identifier with optional provider prefix
               Examples: "openai/gpt-4o", "gemini:gemini-1.5-pro", "deepseek:deepseek-chat"
        messages: List of message dicts with 'role' and 'content'
        timeout: Request timeout in seconds

    Returns:
        Response dict with 'content' and optional 'reasoning_details', or None if failed
    """
    provider, actual_model = get_provider_and_model(model)
    
    if provider == "openrouter":
        return await _query_openrouter(actual_model, messages, timeout)
    elif provider == "gemini":
        return await _query_gemini(actual_model, messages, timeout)
    elif provider == "deepseek":
        return await _query_deepseek(actual_model, messages, timeout)
    else:
        print(f"Error: Unknown provider for model {model}")
        return None


async def query_models_parallel(
    models: List[str],
    messages: List[Dict[str, str]]
) -> Dict[str, Optional[Dict[str, Any]]]:
    """
    Query multiple models in parallel.

    Args:
        models: List of model identifiers (with optional provider prefixes)
        messages: List of message dicts to send to each model

    Returns:
        Dict mapping model identifier to response dict (or None if failed)
    """
    import asyncio

    # Create tasks for all models
    tasks = [query_model(model, messages) for model in models]

    # Wait for all to complete
    responses = await asyncio.gather(*tasks)

    # Map models to their responses
    return {model: response for model, response in zip(models, responses)}
