from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from app.models import StoredPost


class FileStorage:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.posts_dir = self.data_dir / "posts"
        self.media_dir = self.data_dir / "media"
        self.state_dir = self.data_dir / "state"
        self.processed_state_path = self.state_dir / "processed_messages.json"
        self.last_seen_post_numbers_path = self.state_dir / "last_seen_post_numbers.json"
        self.legacy_last_seen_posts_path = self.state_dir / "last_seen_posts.json"
        self.ensure_directories()

    def ensure_directories(self) -> None:
        for path in (self.data_dir, self.posts_dir, self.media_dir, self.state_dir):
            path.mkdir(parents=True, exist_ok=True)

    def post_path(self, channel_id: str | int, message_id: int) -> Path:
        post_dir = self.posts_dir / str(channel_id)
        post_dir.mkdir(parents=True, exist_ok=True)
        return post_dir / f"{message_id}.json"

    def media_path(
        self,
        channel_id: str | int,
        message_id: int,
        index: int,
        extension: str,
    ) -> Path:
        media_dir = self.media_dir / str(channel_id)
        media_dir.mkdir(parents=True, exist_ok=True)
        normalized_extension = extension if extension.startswith(".") else f".{extension}"
        return media_dir / f"{message_id}_{index}{normalized_extension}"

    def save_post(self, post: StoredPost) -> Path:
        path = self.post_path(post.source_channel_id, post.source_message_id)
        self.write_json_atomic(path, post.to_dict())
        return path

    def load_processed_messages(self) -> set[str]:
        if not self.processed_state_path.exists():
            return set()

        with self.processed_state_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if isinstance(data, dict):
            raw_items = data.get("processed_keys", [])
        elif isinstance(data, list):
            raw_items = data
        else:
            raise ValueError("processed_messages.json must contain a list or an object with processed_keys")

        return {str(item) for item in raw_items}

    def save_processed_messages(self, processed_keys: set[str]) -> None:
        payload = {"processed_keys": sorted(processed_keys)}
        self.write_json_atomic(self.processed_state_path, payload)

    def load_last_seen_post_numbers(self) -> dict[str, int]:
        if self.last_seen_post_numbers_path.exists():
            with self.last_seen_post_numbers_path.open("r", encoding="utf-8") as file:
                data = json.load(file)

            if not isinstance(data, dict):
                raise ValueError("last_seen_post_numbers.json must contain an object")

            return {str(key): int(value) for key, value in data.items()}

        if self.legacy_last_seen_posts_path.exists():
            with self.legacy_last_seen_posts_path.open("r", encoding="utf-8") as file:
                legacy_data = json.load(file)

            if not isinstance(legacy_data, dict):
                raise ValueError("last_seen_posts.json must contain an object")

            converted: dict[str, int] = {}
            for key, value in legacy_data.items():
                username = str(key)
                raw_value = str(value).rstrip("/").rsplit("/", 1)[-1]
                converted[username] = int(raw_value)

            self.save_last_seen_post_numbers(converted)
            return converted

        return {}

    def save_last_seen_post_numbers(self, last_seen_posts: dict[str, int]) -> None:
        payload = {str(key): int(value) for key, value in sorted(last_seen_posts.items())}
        self.write_json_atomic(self.last_seen_post_numbers_path, payload)

    def remove_file_if_exists(self, path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except TypeError:
            if path.exists():
                path.unlink()

    def write_json_atomic(self, path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_file_path: Path | None = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                delete=False,
                dir=path.parent,
                suffix=".tmp",
            ) as temp_file:
                json.dump(payload, temp_file, ensure_ascii=False, indent=2)
                temp_file.write("\n")
                temp_file.flush()
                os.fsync(temp_file.fileno())
                temp_file_path = Path(temp_file.name)

            os.replace(temp_file_path, path)
        except Exception:
            if temp_file_path is not None:
                self.remove_file_if_exists(temp_file_path)
            raise
