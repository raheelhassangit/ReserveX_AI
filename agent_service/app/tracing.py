import logging
import os

logger = logging.getLogger("agent")

TRACING_ON = bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def trace_config(user_key: str, session_id: str) -> dict:
    """Extra config entries for graph calls. Empty if Langfuse isn't configured."""
    if not TRACING_ON:
        return {}
    try:
        from langfuse.langchain import CallbackHandler

        return {
            "callbacks": [CallbackHandler()],
            "metadata": {
                "langfuse_user_id": user_key,
                "langfuse_session_id": session_id,
            },
        }
    except Exception:
        logger.warning("Langfuse setup failed, tracing disabled", exc_info=True)
        return {}