from __future__ import annotations

import json

from google import genai
from google.genai import types

from app.models import ModerationDecision


class GeminiService:
    def __init__(self, api_key: str, model: str) -> None:
        self._client = genai.Client(api_key=api_key)
        self._model = model

    def analyze_post(
        self,
        *,
        source_channel: str,
        source_message_id: int,
        text: str,
    ) -> ModerationDecision:
        response = self._client.models.generate_content(
            model=self._model,
            contents=self._build_prompt(
                source_channel=source_channel,
                source_message_id=source_message_id,
                text=text,
            ),
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.2,
                system_instruction=(
                    "You are the chief editor of a Russian-language Telegram news aggregation "
                    "channel. Evaluate posts from source channels and decide whether they "
                    "deserve reposting into the main news channel.\n\n"
                    "Return only valid JSON with exactly these fields:\n"
                    '- "should_post": boolean\n'
                    '- "importance": integer from 0 to 10\n'
                    '- "final_text": string or null\n\n'
                    "Policy:\n"
                    "- Prefer important, broadly relevant, urgent, socially significant, "
                    "political, economic, security, infrastructure, or international news.\n"
                    "- Ignore spam, ads, gossip, weak local trivia, vague clickbait, and posts "
                    "without clear value for a general news audience.\n"
                    "- If should_post is false, final_text must be null.\n"
                    "- If should_post is true, final_text must be a concise Russian news text "
                    "ready for direct publication.\n"
                    "- Do not invent facts. Keep only information present in the source."
                ),
            ),
        )

        raw_text = (response.text or "").strip()
        if not raw_text:
            raise ValueError("Gemini returned an empty response")

        payload = json.loads(raw_text)
        decision = ModerationDecision(
            should_post=bool(payload["should_post"]),
            importance=int(payload["importance"]),
            final_text=payload.get("final_text"),
        )

        if not 0 <= decision.importance <= 10:
            raise ValueError("Gemini returned importance outside 0..10")
        if not decision.should_post and decision.final_text is not None:
            raise ValueError("Gemini returned final_text for a rejected post")
        if decision.should_post and not str(decision.final_text or "").strip():
            raise ValueError("Gemini approved the post but returned empty final_text")

        return decision

    @staticmethod
    def _build_prompt(
        *,
        source_channel: str,
        source_message_id: int,
        text: str,
    ) -> str:
        return (
            "Decide whether this Telegram post should be published in the main news channel.\n\n"
            "Importance scale:\n"
            "- 0-2: noise, ad, gossip, or no meaningful news value\n"
            "- 3-4: weak niche or local update with small audience value\n"
            "- 5-6: useful normal news with moderate relevance\n"
            "- 7-8: important news for a broad audience\n"
            "- 9-10: major breaking or highly consequential news\n\n"
            "Rewrite rules for final_text when should_post=true:\n"
            "- Russian language\n"
            "- neutral newsroom tone\n"
            "- 1 to 3 sentences\n"
            "- no hype, emojis, hashtags, or self-promotion\n"
            "- only facts from the source text\n\n"
            f"Source channel: {source_channel}\n"
            f"Source message id: {source_message_id}\n"
            "Source post text:\n"
            f"{text}"
        )
