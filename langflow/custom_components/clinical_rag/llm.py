"""Backward compatibility stub — re-export from generation subfolder."""
try:
    from .generation.llm import OpenAICompatibleChatModel  # noqa: F401
except Exception:
    pass
