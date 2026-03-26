from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class ModerationDecision:
    should_post: bool
    importance: int
    final_text: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PostEntity:
    type: str
    value: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(slots=True)
class MediaItem:
    type: str
    file_name: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(slots=True)
class StoredPost:
    source_channel_id: str
    source_channel_username: str | None
    source_message_id: int
    source_post_url: str | None
    published_at: str
    received_at: str
    text: str
    caption: str
    full_text: str
    moderation: ModerationDecision | None = None
    media: list[MediaItem] = field(default_factory=list)
    entities: list[PostEntity] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.moderation is not None:
            data["moderation"] = self.moderation.to_dict()
        data["media"] = [item.to_dict() for item in self.media]
        data["entities"] = [item.to_dict() for item in self.entities]
        return data
