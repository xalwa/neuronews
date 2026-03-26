from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
import os
import re
import signal
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup, Tag
from dotenv import load_dotenv

from app.gemini_service import GeminiService
from app.models import MediaItem, PostEntity, StoredPost
from app.storage import FileStorage

LOGGER = logging.getLogger("telegram_reposter")

PUBLIC_POST_URL_RE = re.compile(
    r"^https?://t\.me/(?P<username>[A-Za-z0-9_]+)/(?P<message_id>\d+)/?$",
    re.IGNORECASE,
)
URL_RE = re.compile(r"https?://[^\s]+", re.IGNORECASE)
MENTION_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_]{2,}")
HASHTAG_RE = re.compile(r"(?<!\w)#[A-Za-z0-9_]+")
BACKGROUND_URL_RE = re.compile(r"url\((['\"]?)(?P<url>.+?)\1\)")
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/135.0.0.0 Safari/537.36"
)


class TelegramBotApiError(RuntimeError):
    pass


@dataclass(slots=True)
class TrackedChannel:
    username: str
    last_message_id: int


@dataclass(slots=True)
class Config:
    bot_token: str
    gemini_api_key: str
    gemini_model: str
    target_channel: str
    data_dir: Path
    log_level: str
    poll_interval_seconds: float
    request_timeout_seconds: float
    max_posts_per_cycle: int


@dataclass(slots=True)
class ScrapedMedia:
    type: str
    url: str


@dataclass(slots=True)
class ScrapedPost:
    source_channel_username: str
    source_message_id: int
    source_post_url: str
    published_at: str
    text: str
    full_text: str
    media: list[ScrapedMedia]
    entities: list[PostEntity]


def load_config() -> Config:
    load_dotenv()

    bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    target_channel_raw = os.getenv("TARGET_CHANNEL", "").strip()

    if not bot_token:
        raise ValueError("TELEGRAM_BOT_TOKEN is required")
    if not gemini_api_key:
        raise ValueError("GEMINI_API_KEY is required")
    if not target_channel_raw:
        raise ValueError("TARGET_CHANNEL is required")

    data_dir = Path(os.getenv("DATA_DIR", "./data")).expanduser()
    log_level = os.getenv("LOG_LEVEL", "INFO").strip().upper()
    poll_interval_seconds = max(float(os.getenv("POLL_INTERVAL_SECONDS", "60").strip()), 5.0)
    request_timeout_seconds = max(float(os.getenv("REQUEST_TIMEOUT_SECONDS", "20").strip()), 5.0)
    max_posts_per_cycle = max(int(os.getenv("MAX_POSTS_PER_CYCLE", "20").strip()), 1)

    return Config(
        bot_token=bot_token,
        gemini_api_key=gemini_api_key,
        gemini_model=gemini_model,
        target_channel=parse_target_channel(target_channel_raw),
        data_dir=data_dir,
        log_level=log_level,
        poll_interval_seconds=poll_interval_seconds,
        request_timeout_seconds=request_timeout_seconds,
        max_posts_per_cycle=max_posts_per_cycle,
    )


def parse_source_channels(raw_value: str) -> dict[str, int]:
    raw_value = raw_value.strip()
    if not raw_value:
        raise ValueError("SOURCE_CHANNELS must contain at least one channel mapping")

    if raw_value.startswith("{"):
        try:
            parsed = json.loads(raw_value)
        except json.JSONDecodeError as error:
            raise ValueError(f"SOURCE_CHANNELS must be valid JSON: {error}") from error

        if not isinstance(parsed, dict):
            raise ValueError("SOURCE_CHANNELS JSON must be an object")

        channels: dict[str, int] = {}
        for raw_username, raw_message_id in parsed.items():
            username = normalize_channel_username(str(raw_username))
            message_id = parse_message_id(raw_message_id, username)
            channels[username] = message_id

        if not channels:
            raise ValueError("SOURCE_CHANNELS JSON must not be empty")

        return channels

    channels = {}
    for item in raw_value.split(","):
        value = item.strip()
        if not value:
            continue

        if "=" not in value:
            raise ValueError(
                "Each SOURCE_CHANNELS entry must look like channel_username=16"
            )

        raw_username, raw_message_id = value.split("=", 1)
        username = normalize_channel_username(raw_username.strip())
        if username in channels:
            raise ValueError(f"Duplicate source channel '{username}' in SOURCE_CHANNELS")
        channels[username] = parse_message_id(raw_message_id.strip(), username)

    if not channels:
        raise ValueError("SOURCE_CHANNELS must contain at least one channel mapping")

    return channels


def parse_message_id(raw_value: Any, username: str) -> int:
    value = str(raw_value).strip()
    if not value.isdigit():
        raise ValueError(f"Last post number for '{username}' must be a positive integer")

    message_id = int(value)
    if message_id < 0:
        raise ValueError(f"Last post number for '{username}' cannot be negative")
    return message_id


def parse_target_channel(raw_value: str) -> str:
    value = raw_value.strip()
    if not value:
        raise ValueError("TARGET_CHANNEL cannot be empty")
    if value.startswith("@"):
        return value
    if value.lstrip("-").isdigit():
        return value
    return f"@{value}"


def normalize_channel_username(value: str) -> str:
    normalized = value.strip().removeprefix("@")
    if not normalized:
        raise ValueError("Channel username cannot be empty")
    if not re.fullmatch(r"[A-Za-z0-9_]+", normalized):
        raise ValueError(f"Unsupported Telegram channel username: {value}")
    return normalized


def parse_public_post_url(raw_value: str) -> tuple[str, int, str]:
    match = PUBLIC_POST_URL_RE.fullmatch(raw_value.strip())
    if not match:
        raise ValueError(
            "Each SOURCE_CHANNELS entry must be a public post URL like https://t.me/channel/31"
        )

    username = normalize_channel_username(match.group("username"))
    message_id = int(match.group("message_id"))
    return username, message_id, build_post_url(username, message_id)


def setup_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def build_post_url(username: str, message_id: int) -> str:
    return f"https://t.me/{username}/{message_id}"


def build_post_fetch_url(username: str, message_id: int) -> str:
    # Telegram often serves the public post content only on the embed variant.
    return f"{build_post_url(username, message_id)}?embed=1&mode=tme"


def to_utc_iso(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def parse_published_at(raw_value: str | None) -> str:
    if not raw_value:
        return to_utc_iso(datetime.now(UTC))
    normalized = raw_value.replace("Z", "+00:00")
    try:
        return to_utc_iso(datetime.fromisoformat(normalized))
    except ValueError:
        LOGGER.warning("Unable to parse published_at value '%s'", raw_value)
        return to_utc_iso(datetime.now(UTC))


def build_full_text(text: str, caption: str) -> str:
    parts: list[str] = []
    for item in (text.strip(), caption.strip()):
        if item and item not in parts:
            parts.append(item)
    return "\n\n".join(parts)


def extract_entities_from_text(text: str) -> list[PostEntity]:
    entities: list[PostEntity] = []
    seen: set[tuple[str, str]] = set()

    for entity_type, pattern in (
        ("url", URL_RE),
        ("mention", MENTION_RE),
        ("hashtag", HASHTAG_RE),
    ):
        for match in pattern.finditer(text):
            value = match.group(0).rstrip(").,!?")
            key = (entity_type, value)
            if value and key not in seen:
                seen.add(key)
                entities.append(PostEntity(type=entity_type, value=value))

    return entities


def text_from_node(node: Tag | None) -> str:
    if node is None:
        return ""
    return node.get_text("\n", strip=True)


def extract_background_image_url(style_value: str) -> str | None:
    match = BACKGROUND_URL_RE.search(style_value)
    if not match:
        return None
    return match.group("url")


def node_has_parent_with_class(node: Tag, class_name: str) -> bool:
    parent = node.parent
    while isinstance(parent, Tag):
        classes = parent.get("class", [])
        if class_name in classes:
            return True
        parent = parent.parent
    return False


def detect_media_urls(soup: BeautifulSoup) -> list[ScrapedMedia]:
    media_items: list[ScrapedMedia] = []
    seen: set[tuple[str, str]] = set()

    for photo_node in soup.select(".tgme_widget_message_photo_wrap"):
        if node_has_parent_with_class(photo_node, "tgme_widget_message_link_preview"):
            continue
        photo_url = extract_background_image_url(photo_node.get("style", ""))
        if not photo_url:
            continue
        key = ("photo", photo_url)
        if key not in seen:
            seen.add(key)
            media_items.append(ScrapedMedia(type="photo", url=photo_url))

    for video_node in soup.select("video"):
        if node_has_parent_with_class(video_node, "tgme_widget_message_link_preview"):
            continue

        video_url = video_node.get("src", "").strip()
        if not video_url:
            source_node = video_node.find("source")
            if isinstance(source_node, Tag):
                video_url = source_node.get("src", "").strip()

        if not video_url:
            continue

        key = ("video", video_url)
        if key not in seen:
            seen.add(key)
            media_items.append(ScrapedMedia(type="video", url=video_url))

    return media_items


def scrape_post_from_html(html: str, fallback_url: str) -> ScrapedPost | None:
    soup = BeautifulSoup(html, "html.parser")
    message_node = soup.select_one(".tgme_widget_message")
    if not isinstance(message_node, Tag):
        return None

    data_post = message_node.get("data-post", "").strip()
    username: str | None = None
    message_id: int | None = None

    if data_post and "/" in data_post:
        raw_username, raw_message_id = data_post.rsplit("/", 1)
        username = normalize_channel_username(raw_username)
        if raw_message_id.isdigit():
            message_id = int(raw_message_id)

    if username is None or message_id is None:
        username, message_id, _normalized_url = parse_public_post_url(fallback_url)

    time_node = soup.select_one(".tgme_widget_message_date time")
    published_at = parse_published_at(time_node.get("datetime") if isinstance(time_node, Tag) else None)
    text = text_from_node(soup.select_one(".tgme_widget_message_text"))
    media = detect_media_urls(soup)
    entities = extract_entities_from_text(text)

    return ScrapedPost(
        source_channel_username=username,
        source_message_id=message_id,
        source_post_url=build_post_url(username, message_id),
        published_at=published_at,
        text=text,
        full_text=text,
        media=media,
        entities=entities,
    )


def has_post_content(scraped_post: ScrapedPost) -> bool:
    if scraped_post.text.strip():
        return True
    if scraped_post.full_text.strip():
        return True
    return any(item.url.strip() for item in scraped_post.media)


async def retry_async(
    operation_name: str,
    coroutine_factory: Any,
    *,
    attempts: int = 3,
    initial_delay_seconds: float = 2.0,
) -> Any:
    delay = initial_delay_seconds

    for attempt in range(1, attempts + 1):
        try:
            return await coroutine_factory()
        except (
            asyncio.TimeoutError,
            OSError,
            requests.RequestException,
            TelegramBotApiError,
        ) as error:
            if attempt >= attempts:
                LOGGER.exception("%s failed after %s attempts", operation_name, attempt)
                raise

            LOGGER.warning(
                "%s failed on attempt %s/%s: %s. Retrying in %.1f seconds",
                operation_name,
                attempt,
                attempts,
                error,
                delay,
            )
            await asyncio.sleep(delay)
            delay *= 2


def sync_get_text(session: requests.Session, url: str, timeout_seconds: float) -> str | None:
    response = session.get(url, timeout=timeout_seconds)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    if "text/html" not in response.headers.get("Content-Type", ""):
        return None
    return response.text


def sync_download_file(
    session: requests.Session,
    source_url: str,
    destination: Path,
    timeout_seconds: float,
) -> dict[str, str]:
    response = session.get(source_url, timeout=timeout_seconds, stream=True)
    response.raise_for_status()

    headers = {key.lower(): value for key, value in response.headers.items()}
    temp_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            delete=False,
            dir=destination.parent,
            suffix=".tmp",
        ) as temp_file:
            for chunk in response.iter_content(chunk_size=65536):
                if chunk:
                    temp_file.write(chunk)
            temp_file.flush()
            os.fsync(temp_file.fileno())
            temp_path = Path(temp_file.name)

        os.replace(temp_path, destination)
    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise
    finally:
        response.close()

    return headers


def detect_extension_from_url_or_headers(source_url: str, headers: dict[str, str], media_type: str) -> str:
    parsed = urlparse(source_url)
    suffix = Path(parsed.path).suffix.lower()
    if suffix:
        return ".jpeg" if suffix == ".jpe" else suffix

    content_type = headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type:
        guessed = mimetypes.guess_extension(content_type, strict=False)
        if guessed:
            return ".jpeg" if guessed == ".jpe" else guessed.lower()

    return ".jpeg" if media_type == "photo" else ".mp4"


def sync_bot_api_call(
    session: requests.Session,
    bot_token: str,
    method: str,
    timeout_seconds: float,
    *,
    data: dict[str, Any] | None = None,
    files: dict[str, Any] | None = None,
) -> Any:
    url = f"https://api.telegram.org/bot{bot_token}/{method}"
    response = session.post(url, data=data, files=files, timeout=timeout_seconds)
    response.raise_for_status()
    payload = response.json()
    if not payload.get("ok"):
        raise TelegramBotApiError(f"Telegram Bot API error for {method}: {payload}")
    return payload.get("result")


def find_existing_media_path(
    storage: FileStorage,
    channel_username: str,
    message_id: int,
    index: int,
) -> Path | None:
    media_dir = storage.media_dir / str(channel_username)
    if not media_dir.exists():
        return None

    matches = sorted(media_dir.glob(f"{message_id}_{index}.*"))
    return matches[0] if matches else None


async def run() -> None:
    config = load_config()
    setup_logging(config.log_level)

    storage = FileStorage(config.data_dir)
    gemini_service = GeminiService(
        api_key=config.gemini_api_key,
        model=config.gemini_model,
    )
    processed_lock = asyncio.Lock()
    state_lock = asyncio.Lock()
    shutdown_event = asyncio.Event()
    processed_keys = storage.load_processed_messages()
    persisted_last_seen = storage.load_last_seen_post_numbers()
    legacy_source_channels_raw = os.getenv("SOURCE_CHANNELS", "").strip()

    if not persisted_last_seen and legacy_source_channels_raw:
        persisted_last_seen = parse_source_channels(legacy_source_channels_raw)
        storage.save_last_seen_post_numbers(persisted_last_seen)
        LOGGER.warning(
            "Migrated legacy SOURCE_CHANNELS from .env into %s",
            storage.last_seen_post_numbers_path,
        )

    if not persisted_last_seen:
        raise ValueError(
            "Channel state file is empty or missing. Fill "
            f"{storage.last_seen_post_numbers_path} with a JSON object like "
            '{"iven_driven": 16, "example_channel": 18}'
        )

    tracked_channels: list[TrackedChannel] = []
    last_seen_post_numbers: dict[str, int] = {}

    for username, persisted_message_id in sorted(persisted_last_seen.items()):
        tracked_channels.append(
            TrackedChannel(
                username=username,
                last_message_id=persisted_message_id,
            )
        )
        last_seen_post_numbers[username] = persisted_message_id

    http_session = requests.Session()
    http_session.headers.update({"User-Agent": DEFAULT_USER_AGENT})

    LOGGER.info("Starting Telegram reposter")
    LOGGER.info(
        "Configuration loaded: sources=%s target=%s data_dir=%s poll_interval=%ss",
        len(tracked_channels),
        config.target_channel,
        config.data_dir,
        config.poll_interval_seconds,
    )

    def request_shutdown(signal_name: str) -> None:
        if shutdown_event.is_set():
            return
        LOGGER.info("Received %s, shutting down", signal_name)
        shutdown_event.set()

    def register_signal_handlers() -> None:
        loop = asyncio.get_running_loop()

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, lambda current=sig: request_shutdown(current.name))
            except NotImplementedError:
                signal.signal(
                    sig,
                    lambda _signum, _frame, current=sig: loop.call_soon_threadsafe(
                        request_shutdown, current.name
                    ),
                )

    async def is_processed(processed_key: str) -> bool:
        async with processed_lock:
            return processed_key in processed_keys

    async def mark_processed(processed_key: str) -> None:
        async with processed_lock:
            processed_keys.add(processed_key)
            storage.save_processed_messages(processed_keys)

    async def update_last_seen(channel_username: str, message_id: int) -> None:
        async with state_lock:
            last_seen_post_numbers[channel_username] = message_id
            storage.save_last_seen_post_numbers(last_seen_post_numbers)

    async def fetch_public_post(post_url: str) -> ScrapedPost | None:
        username, message_id, _normalized_url = parse_public_post_url(post_url)
        fetch_url = build_post_fetch_url(username, message_id)
        html = await retry_async(
            f"fetch public post {fetch_url}",
            lambda: asyncio.to_thread(
                sync_get_text,
                http_session,
                fetch_url,
                config.request_timeout_seconds,
            ),
        )

        if html is None:
            return None

        scraped_post = scrape_post_from_html(html, post_url)
        if scraped_post is None:
            LOGGER.debug("Post HTML for %s did not contain an embeddable message", post_url)
            return None

        if not has_post_content(scraped_post):
            LOGGER.info(
                "Post exists but has no text/caption/media yet for channel=%s message=%s",
                scraped_post.source_channel_username,
                scraped_post.source_message_id,
            )
            return None

        return scraped_post

    async def download_media(
        source_channel_username: str,
        source_message_id: int,
        media_items: list[ScrapedMedia],
    ) -> list[MediaItem]:
        downloaded: list[MediaItem] = []

        for index, media in enumerate(media_items, start=1):
            existing_path = find_existing_media_path(
                storage,
                source_channel_username,
                source_message_id,
                index,
            )
            if existing_path is not None:
                downloaded.append(MediaItem(type=media.type, file_name=existing_path.name))
                continue

            fallback_extension = ".jpeg" if media.type == "photo" else ".mp4"
            provisional_path = storage.media_path(
                source_channel_username,
                source_message_id,
                index,
                fallback_extension,
            )

            LOGGER.info("Downloading %s from %s", media.type, media.url)
            headers = await retry_async(
                f"download media {source_channel_username}:{source_message_id}:{index}",
                lambda current_url=media.url, current_path=provisional_path: asyncio.to_thread(
                    sync_download_file,
                    http_session,
                    current_url,
                    current_path,
                    config.request_timeout_seconds,
                ),
            )

            extension = detect_extension_from_url_or_headers(media.url, headers, media.type)
            final_path = storage.media_path(
                source_channel_username,
                source_message_id,
                index,
                extension,
            )

            if final_path != provisional_path:
                final_path.parent.mkdir(parents=True, exist_ok=True)
                provisional_path.replace(final_path)
            downloaded.append(MediaItem(type=media.type, file_name=final_path.name))

        return downloaded


    async def send_follow_up_text_if_needed(text_to_send: str | None) -> None:
        if not text_to_send:
            return

        await retry_async(
            "send follow-up text",
            lambda: asyncio.to_thread(
                sync_bot_api_call,
                http_session,
                config.bot_token,
                "sendMessage",
                config.request_timeout_seconds,
                data={
                    "chat_id": config.target_channel,
                    "text": text_to_send,
                    "disable_web_page_preview": "false",
                },
            ),
        )

    async def publish_post(post: StoredPost) -> bool:
        media_base_dir = storage.media_dir / str(post.source_channel_id)
        media_paths = [media_base_dir / item.file_name for item in post.media]
        text_to_send = (post.moderation.final_text if post.moderation else None) or post.full_text or post.text

        if not media_paths and text_to_send:
            LOGGER.info("Sending text post to target channel")
            await retry_async(
                f"send text post {post.source_channel_id}:{post.source_message_id}",
                lambda: asyncio.to_thread(
                    sync_bot_api_call,
                    http_session,
                    config.bot_token,
                    "sendMessage",
                    config.request_timeout_seconds,
                    data={
                        "chat_id": config.target_channel,
                        "text": text_to_send,
                        "disable_web_page_preview": "false",
                    },
                ),
            )
            return True

        caption = text_to_send or ""
        inline_caption = caption if len(caption) <= 1024 else None
        follow_up_text = None if inline_caption else caption or None

        if len(media_paths) == 1:
            media_item = post.media[0]
            media_path = media_paths[0]
            method = "sendPhoto" if media_item.type == "photo" else "sendVideo"
            field_name = "photo" if media_item.type == "photo" else "video"

            LOGGER.info("Sending single media post to target channel")
            opened_file = media_path.open("rb")
            try:
                await retry_async(
                    f"send media post {post.source_channel_id}:{post.source_message_id}",
                    lambda current_file=opened_file: asyncio.to_thread(
                        sync_bot_api_call,
                        http_session,
                        config.bot_token,
                        method,
                        config.request_timeout_seconds,
                        data={
                            "chat_id": config.target_channel,
                            "caption": inline_caption or "",
                        },
                        files={field_name: current_file},
                    ),
                )
            finally:
                opened_file.close()

            await send_follow_up_text_if_needed(follow_up_text)
            return True

        if len(media_paths) > 1:
            LOGGER.info("Sending media group with %s items", len(media_paths))
            open_files: list[Any] = []

            try:
                media_payload: list[dict[str, Any]] = []
                files: dict[str, Any] = {}

                for index, (media_item, media_path) in enumerate(zip(post.media, media_paths)):
                    field_name = f"file{index}"
                    open_file = media_path.open("rb")
                    open_files.append(open_file)
                    files[field_name] = open_file

                    item_payload: dict[str, Any] = {
                        "type": media_item.type,
                        "media": f"attach://{field_name}",
                    }
                    if index == 0 and inline_caption:
                        item_payload["caption"] = inline_caption
                    media_payload.append(item_payload)

                await retry_async(
                    f"send media group {post.source_channel_id}:{post.source_message_id}",
                    lambda current_files=files, current_media=json.dumps(
                        media_payload, ensure_ascii=False
                    ): asyncio.to_thread(
                        sync_bot_api_call,
                        http_session,
                        config.bot_token,
                        "sendMediaGroup",
                        config.request_timeout_seconds,
                        data={
                            "chat_id": config.target_channel,
                            "media": current_media,
                        },
                        files=current_files,
                    ),
                )
            finally:
                for open_file in open_files:
                    open_file.close()

            await send_follow_up_text_if_needed(follow_up_text)
            return True

        LOGGER.warning(
            "Nothing to publish for channel=%s message=%s",
            post.source_channel_id,
            post.source_message_id,
        )
        return False

    async def process_scraped_post(scraped_post: ScrapedPost) -> bool:
        processed_key = f"{scraped_post.source_channel_username}:{scraped_post.source_message_id}"

        if await is_processed(processed_key):
            LOGGER.info("Skipping duplicate %s", processed_key)
            await update_last_seen(
                scraped_post.source_channel_username,
                scraped_post.source_message_id,
            )
            return True

        text = "" if scraped_post.media else scraped_post.text
        caption = scraped_post.text if scraped_post.media else ""
        full_text = build_full_text(text, caption)
        moderation_source_text = full_text or scraped_post.full_text or scraped_post.text
        moderation = await asyncio.to_thread(
            gemini_service.analyze_post,
            source_channel=scraped_post.source_channel_username,
            source_message_id=scraped_post.source_message_id,
            text=moderation_source_text,
        )

        LOGGER.info(
            "Gemini decision for %s: should_post=%s importance=%s",
            processed_key,
            moderation.should_post,
            moderation.importance,
        )

        media_items: list[MediaItem] = []
        if moderation.should_post:
            media_items = await download_media(
                scraped_post.source_channel_username,
                scraped_post.source_message_id,
                scraped_post.media,
            )

        post = StoredPost(
            source_channel_id=scraped_post.source_channel_username,
            source_channel_username=scraped_post.source_channel_username,
            source_message_id=scraped_post.source_message_id,
            source_post_url=scraped_post.source_post_url,
            published_at=scraped_post.published_at,
            received_at=to_utc_iso(datetime.now(UTC)),
            text=text,
            caption=caption,
            full_text=full_text,
            moderation=moderation,
            media=media_items,
            entities=scraped_post.entities,
        )

        post_path = storage.save_post(post)
        LOGGER.info("Stored post JSON at %s", post_path)

        if not moderation.should_post:
            await mark_processed(processed_key)
            await update_last_seen(
                scraped_post.source_channel_username,
                scraped_post.source_message_id,
            )
            LOGGER.info("Skipped publishing %s due to Gemini decision", processed_key)
            return True

        published = await publish_post(post)
        if published or (not post.full_text and not post.media):
            await mark_processed(processed_key)
            await update_last_seen(
                scraped_post.source_channel_username,
                scraped_post.source_message_id,
            )
            LOGGER.info("Marked %s as processed", processed_key)
            return True

        return False

    async def poll_channel(channel: TrackedChannel) -> None:
        processed_in_cycle = 0

        while processed_in_cycle < config.max_posts_per_cycle:
            next_message_id = channel.last_message_id + 1
            next_url = build_post_url(channel.username, next_message_id)
            LOGGER.info(
                "Checking channel=%s current=%s next=%s",
                channel.username,
                channel.last_message_id,
                next_message_id,
            )

            scraped_post = await fetch_public_post(next_url)
            if scraped_post is None:
                LOGGER.info(
                    "No next post yet for channel=%s expected=%s",
                    channel.username,
                    next_message_id,
                )
                return

            LOGGER.info(
                "Found new post channel=%s message=%s",
                channel.username,
                next_message_id,
            )

            processed = await process_scraped_post(scraped_post)
            if not processed:
                return

            channel.last_message_id = next_message_id
            processed_in_cycle += 1

        LOGGER.warning(
            "Reached MAX_POSTS_PER_CYCLE=%s for channel=%s, will continue on next poll",
            config.max_posts_per_cycle,
            channel.username,
        )

    register_signal_handlers()

    try:
        LOGGER.info("Service is running")
        while not shutdown_event.is_set():
            for channel in tracked_channels:
                try:
                    await poll_channel(channel)
                except Exception:
                    LOGGER.exception("Failed to poll channel=%s", channel.username)

            try:
                await asyncio.wait_for(
                    shutdown_event.wait(),
                    timeout=config.poll_interval_seconds,
                )
            except asyncio.TimeoutError:
                continue
    finally:
        LOGGER.info("Stopping service")
        http_session.close()
        LOGGER.info("HTTP session closed")


def main() -> None:
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        LOGGER.info("Interrupted by user")
    except Exception:
        LOGGER.exception("Fatal error in Telegram reposter")
        raise


if __name__ == "__main__":
    main()
