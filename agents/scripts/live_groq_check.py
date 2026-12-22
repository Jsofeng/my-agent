"""Optional manual check that Groq still returns schema-valid extraction JSON."""

from __future__ import annotations

import logging
import os
import sys
from datetime import UTC, datetime

from pydantic import TypeAdapter
from smolagents import LiteLLMModel

from edith.extraction.extractor import SmolagentsLLMClient
from edith.extraction.prompts import SYSTEM_PROMPT, build_extraction_prompt
from edith.extraction.schemas import ExtractedMemory


def main() -> int:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("GROQ_API_KEY is not configured; live check skipped.")
        return 0
    logging.disable(logging.CRITICAL)
    try:
        model = LiteLLMModel(
            model_id="groq/qwen/qwen3.8-27b",
            api_key=api_key,
            temperature=0.0,
        )
        client = SmolagentsLLMClient(model)
        prompt = build_extraction_prompt(
            ["I enjoy learning about fictional marine biology examples."],
            datetime.now(UTC),
            "UTC",
        )
        raw = client.complete(SYSTEM_PROMPT, prompt, temperature=0.0)
        candidates = TypeAdapter(list[ExtractedMemory]).validate_json(raw)
        if not candidates:
            raise ValueError("empty candidate list")
    except Exception as exc:
        print(f"Live Groq check failed ({type(exc).__name__}); details suppressed.")
        return 1
    print(f"Live Groq check succeeded; validated {len(candidates)} candidate(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
