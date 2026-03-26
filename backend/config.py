"""
Configuration for the LLM Council.

Supports multiple LLM providers:
- OpenRouter (default): Use OpenRouter model identifiers (e.g., "openai/gpt-5.1")
- Google Gemini direct API: Prefix with "gemini:" (e.g., "gemini:gemini-1.5-pro")
- DeepSeek direct API: Prefix with "deepseek:" (e.g., "deepseek:deepseek-chat")

Environment variables required for each provider you plan to use.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# Provider API keys
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

# Council members - list of model identifiers with optional provider prefix
# Format: "provider:model_name" or "openrouter_model_identifier"
# Examples:
# - "openai/gpt-5.1" (OpenRouter default)
# - "gemini:gemini-1.5-pro" (Google Gemini direct)
# - "deepseek:deepseek-chat" (DeepSeek direct)
COUNCIL_MODELS = [
    "mistralai/devstral-2512:free",
    "nvidia/nemotron-nano-12b-v2-vl:free",
    "google/gemma-3n-e4b-it:free",
    "cognitivecomputations/dolphin-mistral-24b-venice-edition:free",
    # Example mixed provider configurations (uncomment and set API keys in .env):
    # "openai/gpt-4o",                     # OpenRouter (no prefix)
    # "gemini:gemini-1.5-pro",             # Google Gemini direct
    # "deepseek:deepseek-chat",            # DeepSeek direct
    # "anthropic/claude-3.5-sonnet",       # OpenRouter
]

# Chairman model - synthesizes final response
CHAIRMAN_MODEL = "tngtech/deepseek-r1t-chimera:free"
# Examples:
# CHAIRMAN_MODEL = "gemini:gemini-1.5-pro"    # Google Gemini direct
# CHAIRMAN_MODEL = "openai/gpt-4o"            # OpenRouter

# API endpoints
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
DEEPSEEK_API_URL = "https://api.deepseek.com/v1/chat/completions"

# Data directory for conversation storage
DATA_DIR = "data/conversations"

# Provider detection helper
def get_provider_and_model(model_identifier: str) -> tuple[str, str]:
    """
    Parse model identifier to determine provider and actual model name.
    
    Returns:
        Tuple of (provider, model_name)
        Provider can be: "openrouter", "gemini", "deepseek"
    """
    if model_identifier.startswith("gemini:"):
        return "gemini", model_identifier[7:]  # Remove "gemini:" prefix
    elif model_identifier.startswith("deepseek:"):
        return "deepseek", model_identifier[9:]  # Remove "deepseek:" prefix
    else:
        # Default to OpenRouter (existing format)
        return "openrouter", model_identifier
