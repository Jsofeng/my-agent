"""Safe placeholder for headless Jarvis smoke coverage."""

import unittest


@unittest.skip(
    "Jarvis currently constructs integrations and launches Gradio during module import; "
    "a side-effect-free app factory is not implemented, and smoke import may load private config."
)
def test_gradio_app_builds_headlessly_with_edith_enabled_and_disabled() -> None:
    """Enable after Jarvis exposes an import-safe app factory with injected integrations."""
