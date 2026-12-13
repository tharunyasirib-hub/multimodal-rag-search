"""Turn images into searchable text.

Charts, diagrams and scanned figures carry facts that plain text extraction misses. A vision model
describes each image, and the description is indexed like any other chunk, tagged ``image``.
"""

import base64
import os
from typing import Protocol

import httpx

CAPTION_PROMPT = (
    "Describe this image from a business document for search indexing. Transcribe any visible "
    "text, numbers, axis labels and legends exactly, then summarize what the figure shows in 2-3 "
    "sentences. Do not speculate beyond what is visible."
)


class Captioner(Protocol):
    def caption(self, image_bytes: bytes, mime: str = "image/png") -> str | None: ...


class NoCaptioner:
    """Skip images (offline mode)."""

    def caption(self, image_bytes: bytes, mime: str = "image/png") -> str | None:
        return None


class OpenAIVisionCaptioner:
    def __init__(
        self,
        model: str = "gpt-4o",
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        timeout_s: float = 60.0,
    ):
        self.model = model
        self._client = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key or os.environ['OPENAI_API_KEY']}"},
            timeout=timeout_s,
        )

    def caption(self, image_bytes: bytes, mime: str = "image/png") -> str | None:
        data_url = f"data:{mime};base64,{base64.b64encode(image_bytes).decode()}"
        resp = self._client.post(
            "/chat/completions",
            json={
                "model": self.model,
                "max_tokens": 400,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": CAPTION_PROMPT},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    }
                ],
            },
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip() or None
