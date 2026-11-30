"""Compatibility imports. Use text_context for exact text inspection."""
from .text_context import (
    TextContext as MaterialContext,
)
from .text_context import (
    TextContextSession as MaterialContextSession,
)
from .text_context import (
    text_context as material_context,
)
from .text_context import (
    text_context_session as material_context_session,
)
from .text_context import (
    text_review_context as material_review_context,
)

__all__ = ["MaterialContext", "MaterialContextSession", "material_context", "material_context_session", "material_review_context"]
