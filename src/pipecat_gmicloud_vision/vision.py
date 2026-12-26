# Copyright (c) 2026, Jayanng
#
# SPDX-License-Identifier: BSD-2-Clause

"""GMI Cloud vision service for Pipecat.

Sends a ``UserImageRawFrame`` to a vision-language model on GMI
Cloud's OpenAI-compatible chat completions endpoint
(``https://api.gmi-serving.com/v1``) as a base64 data URL inside an
``image_url`` content part, the request shape GMI Cloud documents for
image input, and streams the answer back as Pipecat vision frames.

The default model is ``google/gemini-3.6-flash``. GMI Cloud's model
page for it documents image input through this endpoint. Any other
GMI Cloud model that accepts image input works through the ``model``
setting; MODELS.md lists the ones checked against GMI Cloud's own
model pages.
"""

import asyncio
import base64
import codecs
import copy
import io
import json
import math
import re
import struct
import threading
import warnings
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

import aiohttp
from loguru import logger
from PIL import Image, UnidentifiedImageError
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    ServiceUpdateSettingsFrame,
    UserImageRawFrame,
    VisionFullResponseEndFrame,
    VisionFullResponseStartFrame,
    VisionTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.ai_service import AIService
from pipecat.services.settings import VisionSettings
from pipecat.services.vision_service import VisionService
from pipecat.utils.types import NOT_GIVEN, NotGiven

DEFAULT_BASE_URL = "https://api.gmi-serving.com/v1"
DEFAULT_MODEL = "google/gemini-3.6-flash"
DEFAULT_PROMPT = "Describe this image."
DEFAULT_MAX_COMPLETION_TOKENS = 1000
DEFAULT_TIMEOUT_SECS = 60.0

# Frames larger than these limits are refused before sending, so a
# wrong frame or a decompression bomb cannot turn into an unbounded
# request body or an unbounded decode at the provider.
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MAX_IMAGE_FRAMES = 100
MAX_QUESTION_CHARS = 100_000

# Bounds on provider output, so a broken or hostile endpoint cannot
# grow memory without limit inside the request timeout.
MAX_SSE_LINE_CHARS = 1024 * 1024
MAX_STREAM_BYTES = 16 * 1024 * 1024
MAX_ANSWER_CHARS = 1_000_000
MAX_ERROR_BODY_BYTES = 64 * 1024
MAX_RESPONSE_BYTES = 8 * 1024 * 1024

# Fields the service owns, plus credential-shaped fields that must
# never travel inside the request body. Compared case-insensitively.
_RESERVED_PAYLOAD_KEYS = frozenset(
    {
        "model",
        "messages",
        "stream",
        "temperature",
        "top_p",
        "max_completion_tokens",
        "n",
        "api_key",
        "apikey",
        "authorization",
        "x-api-key",
        "headers",
        "extra_headers",
    }
)
_IMAGE_DETAILS = frozenset({"auto", "low", "high"})
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_ENCODED_FORMATS = {"png": "PNG", "jpeg": "JPEG", "webp": "WEBP", "gif": "GIF"}
_PNG_MODES = frozenset({"1", "L", "LA", "P", "RGB", "RGBA", "I;16"})
# Serializes encoded-image validation, which adjusts the warnings
# filter while it runs (see _encode_image).
_IMAGE_DECODE_LOCK = threading.Lock()
_BEARER_RE = re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]+")
_CREDENTIAL_RE = re.compile(
    r"(?i)(api[_-]?key|authorization|x-api-key)(\"?\s*[:=]\s*\"?)[^\s\",}]+"
)
_DATA_URL_RE = re.compile(r"data:image/[A-Za-z0-9.+-]+;base64,[A-Za-z0-9+/=]+")


_PNG_KEEP_CHUNKS = frozenset(
    {
        b"IHDR",
        b"PLTE",
        b"tRNS",
        b"IDAT",
        b"IEND",
        b"gAMA",
        b"cHRM",
        b"sRGB",
        b"iCCP",
        b"sBIT",
        b"bKGD",
        b"hIST",
        b"pHYs",
        b"acTL",
        b"fcTL",
        b"fdAT",
    }
)


def _strip_png_metadata(raw: bytes) -> bytes:
    """Drop PNG text/EXIF/time chunks, keeping pixels and colour data."""
    out = [raw[:8]]
    pos = 8
    while pos + 8 <= len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        kind = raw[pos + 4 : pos + 8]
        end = pos + 12 + length
        if end > len(raw):
            raise ValueError("image bytes are not a valid image")
        if kind in _PNG_KEEP_CHUNKS:
            out.append(raw[pos:end])
        pos = end
        if kind == b"IEND":
            break
    else:
        raise ValueError("image bytes are not a valid image")
    return b"".join(out)


def _strip_jpeg_metadata(raw: bytes) -> bytes:
    """Drop JPEG EXIF/XMP/comment segments, keeping image data."""
    out = [raw[:2]]
    pos = 2
    while pos + 4 <= len(raw):
        if raw[pos] != 0xFF:
            raise ValueError("image bytes are not a valid image")
        marker = raw[pos + 1]
        if marker == 0xDA:  # SOS: scan data runs to end of file.
            out.append(raw[pos:])
            return b"".join(out)
        if marker in (0x01,) or 0xD0 <= marker <= 0xD9:
            out.append(raw[pos : pos + 2])
            pos += 2
            continue
        length = struct.unpack(">H", raw[pos + 2 : pos + 4])[0]
        end = pos + 2 + length
        if length < 2 or end > len(raw):
            raise ValueError("image bytes are not a valid image")
        # APP1 holds EXIF and XMP; APP12/APP13 hold camera and
        # Photoshop metadata; COM is a free-text comment.
        if marker not in (0xE1, 0xEC, 0xED, 0xFE):
            out.append(raw[pos:end])
        pos = end
    raise ValueError("image bytes are not a valid image")


def _strip_webp_metadata(raw: bytes) -> bytes:
    """Drop WebP EXIF/XMP chunks and clear their VP8X flags."""
    chunks = []
    pos = 12
    while pos + 8 <= len(raw):
        kind = raw[pos : pos + 4]
        length = struct.unpack("<I", raw[pos + 4 : pos + 8])[0]
        end = pos + 8 + length + (length % 2)
        if end > len(raw):
            raise ValueError("image bytes are not a valid image")
        if kind not in (b"EXIF", b"XMP "):
            chunk = bytearray(raw[pos:end])
            if kind == b"VP8X" and length >= 1:
                chunk[8] &= ~0x0C  # EXIF and XMP presence flags
            chunks.append(bytes(chunk))
        pos = end
    if pos != len(raw):
        raise ValueError("image bytes are not a valid image")
    body = b"WEBP" + b"".join(chunks)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _gif_subblocks(raw: bytes, pos: int) -> int:
    """End offset after a GIF data sub-block sequence."""
    while True:
        if pos >= len(raw):
            raise ValueError("image bytes are not a valid image")
        size = raw[pos]
        pos += 1 + size
        if pos > len(raw):
            raise ValueError("image bytes are not a valid image")
        if size == 0:
            return pos


def _strip_gif_metadata(raw: bytes) -> bytes:
    """Drop GIF comment/plain-text/app metadata, keeping animation."""
    if len(raw) < 13:
        raise ValueError("image bytes are not a valid image")
    pos = 13
    packed = raw[10]
    if packed & 0x80:
        pos += 3 * (2 ** ((packed & 0x07) + 1))
    out = [raw[:pos]]
    while pos < len(raw):
        introducer = raw[pos]
        if introducer == 0x3B:
            out.append(raw[pos : pos + 1])
            return b"".join(out)
        if introducer == 0x2C:  # Image descriptor plus pixel data.
            if pos + 10 > len(raw):
                raise ValueError("image bytes are not a valid image")
            end = pos + 10
            if raw[pos + 9] & 0x80:
                end += 3 * (2 ** ((raw[pos + 9] & 0x07) + 1))
            end = _gif_subblocks(raw, end + 1)  # LZW minimum code size
            out.append(raw[pos:end])
            pos = end
            continue
        if introducer == 0x21:  # Extension block.
            if pos + 2 > len(raw):
                raise ValueError("image bytes are not a valid image")
            label = raw[pos + 1]
            end = _gif_subblocks(raw, pos + 2)
            keep = label == 0xF9 or (
                label == 0xFF and raw[pos + 3 : pos + 14] == b"NETSCAPE2.0"
            )
            if keep:
                out.append(raw[pos:end])
            pos = end
            continue
        raise ValueError("image bytes are not a valid image")
    raise ValueError("image bytes are not a valid image")


def _strip_image_metadata(raw: bytes, encoded_format: str) -> bytes:
    """Encoded image bytes with metadata removed, pixels untouched.

    Camera EXIF (including GPS), XMP, PNG text chunks, and GIF
    comments never leave the pipeline; the provider receives only
    the picture. Colour-profile chunks are kept so colours render
    as authored.
    """
    stripper = {
        "png": _strip_png_metadata,
        "jpeg": _strip_jpeg_metadata,
        "webp": _strip_webp_metadata,
        "gif": _strip_gif_metadata,
    }[encoded_format]
    return stripper(raw)


@dataclass
class GmicloudVisionSettings(VisionSettings):
    """Settings for :class:`GmicloudVisionService`.

    Parameters:
        model: GMI Cloud model id that accepts image input.
        system_instruction: Optional system message sent before the
            image question. ``None`` sends no system message.
        temperature: Sampling temperature, 0 to 2. ``None`` uses
            the model default.
        top_p: Nucleus sampling probability, 0 to 1. ``None`` uses
            the model default.
        max_completion_tokens: Maximum completion tokens, including
            reasoning tokens on reasoning models. Default 1000, so a
            reasoning model cannot spend a small budget before it
            answers.
        stream: Stream the answer as it arrives. Default True. When
            False, one request returns the full answer in a single
            ``VisionTextFrame``.
        image_detail: Image detail hint (``auto``, ``low``, or
            ``high``) sent as ``image_url.detail``. ``None`` omits it,
            which is the safe choice for models that do not document
            the field.
        extra_payload: Provider-specific request fields merged into
            the request body. Fields the service owns (``model``,
            ``messages``, ``stream``, ``temperature``, ``top_p``,
            ``max_completion_tokens``, ``n``) and credential-shaped
            fields are reserved and rejected; set those through
            their own settings instead. Keys must be strings and the
            mapping must be JSON-serializable. The mapping is copied,
            so later mutation by the caller does not change
            configured requests.
    """

    system_instruction: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    temperature: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    top_p: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    max_completion_tokens: int | None | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )
    stream: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    image_detail: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    extra_payload: dict[str, Any] | NotGiven = field(default_factory=lambda: NOT_GIVEN)


def _redact(text: str, api_key: str) -> str:
    """Remove secrets and image data from provider error text."""
    if api_key:
        text = text.replace(api_key, "[redacted]")
    text = _BEARER_RE.sub("Bearer [redacted]", text)
    text = _CREDENTIAL_RE.sub(r"\1\2[redacted]", text)
    text = _DATA_URL_RE.sub("[image data redacted]", text)
    if len(text) > 500:
        text = text[:500] + "..."
    return text


def _content_text(content: Any) -> str:
    """Answer text from a message or delta ``content`` value.

    Accepts a plain string or a list of content parts, keeping only
    ``text`` parts. Reasoning fields are never read here, so reasoning
    cannot leak into the vision answer.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "refusal":
                refusal = part.get("refusal")
                raise ValueError(
                    "GMI Cloud vision model refused the request"
                    + (f": {refusal}" if isinstance(refusal, str) and refusal else "")
                )
            if part.get("type") in ("text", "output_text"):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


def _choice_text(choice: dict[str, Any]) -> str:
    """Answer text from one choice, raising on a refusal.

    Only ``content`` is read, from ``delta`` when streaming and from
    ``message`` otherwise. Reasoning fields beside it are ignored.
    """
    if choice.get("finish_reason") == "content_filter":
        raise ValueError("GMI Cloud vision answer was stopped by a content filter")
    for key in ("delta", "message"):
        part = choice.get(key)
        if isinstance(part, dict):
            refusal = part.get("refusal")
            if isinstance(refusal, str) and refusal:
                raise ValueError(
                    f"GMI Cloud vision model refused the request: {refusal}"
                )
            text = _content_text(part.get("content"))
            if text or key == "message":
                return text
    return ""


def _provider_error(data: Any) -> str | None:
    """Provider error message from a response body, if it carries one."""
    if isinstance(data, dict):
        error = data.get("error")
        if error:
            if isinstance(error, dict):
                message = error.get("message")
                return str(message) if message else str(error)
            return str(error)
    return None


class GmicloudVisionService(VisionService):
    """A Pipecat vision service for GMI Cloud vision-language models.

    Example::

        vision = GmicloudVisionService(
            api_key=os.environ["GMI_CLOUD_API_KEY"],
            aiohttp_session=session,
            settings=GmicloudVisionService.Settings(
                model="google/gemini-3.6-flash",
            ),
        )

        # Pipeline([vision, transport.output()])

    The pipeline sends a ``UserImageRawFrame`` whose ``text`` is the
    question about the image. The service yields
    ``VisionFullResponseStartFrame``, one or more ``VisionTextFrame``
    chunks, then ``VisionFullResponseEndFrame``. A failure yields
    exactly one ``ErrorFrame``; if the failure happens after streaming
    has started, the error frame is followed by
    ``VisionFullResponseEndFrame`` so downstream aggregators close.
    """

    Settings = GmicloudVisionSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str,
        aiohttp_session: aiohttp.ClientSession,
        base_url: str = DEFAULT_BASE_URL,
        timeout_secs: float = DEFAULT_TIMEOUT_SECS,
        model: str | None = None,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the GMI Cloud vision service.

        Args:
            api_key: GMI Cloud API key. Must be a non-empty string.
            aiohttp_session: Shared aiohttp session for HTTP requests.
            base_url: GMI Cloud OpenAI-compatible base URL. Must use
                HTTPS, except for a local test server on localhost.
            timeout_secs: Total request timeout in seconds. Must be
                finite and above 0. Defaults to 60.
            model: The model identifier to use. Defaults to
                ``google/gemini-3.6-flash``.

                .. deprecated:: 0.0.105
                    Use ``settings=GmicloudVisionService.Settings(model=...)``
                    instead. Will be removed in 2.0.0.

            settings: Runtime-updatable settings. When provided
                alongside deprecated parameters, ``settings`` values
                take precedence.
            **kwargs: Additional arguments passed to the parent
                VisionService.

        Raises:
            ValueError: If ``api_key``, ``base_url``,
                ``timeout_secs``, or a setting value is invalid.
            TypeError: If ``aiohttp_session`` is None or
                ``extra_payload`` is not a mapping.
        """
        if (
            not isinstance(api_key, str)
            or not api_key.strip()
            or any(char.isspace() or ord(char) < 0x20 for char in api_key)
        ):
            raise ValueError("api_key must be a non-empty string without whitespace")
        if aiohttp_session is None:
            raise TypeError("aiohttp_session is required")
        if settings is not None and not isinstance(settings, self.Settings):
            raise TypeError("settings must be GmicloudVisionService.Settings")
        parsed = urlparse(base_url) if isinstance(base_url, str) else None
        try:
            port = parsed.port if parsed is not None else None
        except ValueError:
            port = -1
        if (
            parsed is None
            or not parsed.hostname
            or port == -1
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or any(
                char.isspace() or char == "\\" or ord(char) < 0x20 for char in base_url
            )
            or (
                parsed.scheme != "https"
                and not (parsed.scheme == "http" and parsed.hostname in _LOCAL_HOSTS)
            )
        ):
            raise ValueError(
                "base_url must be an HTTPS URL without credentials, "
                "query, or fragment (HTTP is allowed only for localhost)"
            )
        if (
            isinstance(timeout_secs, bool)
            or not isinstance(timeout_secs, (int, float))
            or not math.isfinite(timeout_secs)
            or timeout_secs <= 0
        ):
            raise ValueError("timeout_secs must be finite and above 0")

        default_settings = self.Settings(
            model=DEFAULT_MODEL,
            system_instruction=None,
            temperature=None,
            top_p=None,
            max_completion_tokens=DEFAULT_MAX_COMPLETION_TOKENS,
            stream=True,
            image_detail=None,
            extra_payload={},
        )

        if model is not None:
            self._warn_init_param_moved_to_settings("model", "model")
            default_settings.model = model

        if settings is not None:
            default_settings.apply_update(settings)

        self._validate_settings(default_settings)

        extra_payload = default_settings.extra_payload
        if extra_payload is NOT_GIVEN or extra_payload is None:
            default_settings.extra_payload = {}
        elif not isinstance(extra_payload, dict):
            raise TypeError("extra_payload must be a dict")
        else:
            default_settings.extra_payload = copy.deepcopy(extra_payload)

        super().__init__(settings=default_settings, **kwargs)

        self._api_key = api_key
        self._vision_tasks: set[asyncio.Task] = set()
        self._vision_lock = asyncio.Lock()
        self._session = aiohttp_session
        self._base_url = base_url.rstrip("/")
        self._timeout_secs = float(timeout_secs)

    @staticmethod
    def _validate_settings(settings: "GmicloudVisionSettings") -> None:
        """Reject setting values that cannot produce a sane request."""
        if settings.extra:
            raise ValueError("unknown settings: " + ", ".join(sorted(settings.extra)))
        model = settings.model
        if model is not NOT_GIVEN and (
            not isinstance(model, str)
            or not model.strip()
            or any(char.isspace() or ord(char) < 0x20 for char in model)
        ):
            raise ValueError("model must be a non-empty string without whitespace")
        system = settings.system_instruction
        if system is not NOT_GIVEN and system is not None:
            if not isinstance(system, str):
                raise ValueError("system_instruction must be a string or None")
            if len(system) > MAX_QUESTION_CHARS:
                raise ValueError(
                    f"system_instruction exceeds {MAX_QUESTION_CHARS} characters"
                )
        for name, upper in (("temperature", 2), ("top_p", 1)):
            value = getattr(settings, name)
            if value is NOT_GIVEN or value is None:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value <= upper
            ):
                raise ValueError(f"{name} must be a finite number from 0 to {upper}")
        max_tokens = settings.max_completion_tokens
        if (
            max_tokens is not NOT_GIVEN
            and max_tokens is not None
            and (
                isinstance(max_tokens, bool)
                or not isinstance(max_tokens, int)
                or not 1 <= max_tokens <= 1_000_000
            )
        ):
            raise ValueError(
                "max_completion_tokens must be an integer from 1 to 1000000"
            )
        if settings.stream is not NOT_GIVEN and not isinstance(settings.stream, bool):
            raise ValueError("stream must be a bool")
        detail = settings.image_detail
        if (
            detail is not NOT_GIVEN
            and detail is not None
            and not (isinstance(detail, str) and detail in _IMAGE_DETAILS)
        ):
            raise ValueError("image_detail must be 'auto', 'low', or 'high'")
        extra = settings.extra_payload
        if extra is NOT_GIVEN or extra is None:
            return
        if not isinstance(extra, dict):
            raise TypeError("extra_payload must be a dict")
        if not all(isinstance(key, str) for key in extra):
            raise ValueError("extra_payload keys must be strings")
        reserved = sorted(key for key in extra if key.lower() in _RESERVED_PAYLOAD_KEYS)
        if reserved:
            raise ValueError(
                "extra_payload cannot set reserved fields: " + ", ".join(reserved)
            )
        try:
            json.dumps(extra, allow_nan=False)
        except (TypeError, ValueError) as e:
            raise ValueError("extra_payload must be JSON-serializable") from e

    def can_generate_metrics(self) -> bool:
        """Return True, as this service can generate processing metrics."""
        return True

    async def _update_settings(self, delta: Settings) -> dict[str, Any]:
        """Apply a settings delta after validating the result.

        The update is atomic: an invalid delta raises and leaves the
        current settings untouched, instead of corrupting them the
        way a bare ``apply_update`` would. ``extra_payload`` is
        copied, so later mutation by the caller cannot change
        configured requests or smuggle in a reserved field.
        """
        if not isinstance(delta, self.Settings):
            raise TypeError("settings delta must be GmicloudVisionService.Settings")
        delta = copy.deepcopy(delta)
        if delta.extra_payload is None:
            delta.extra_payload = {}
        candidate = self._settings.copy()
        candidate.apply_update(delta)
        if candidate.extra_payload is None:
            candidate.extra_payload = {}
        self._validate_settings(candidate)
        return await super()._update_settings(delta)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames, handling image and settings-update frames.

        An image frame is answered even when its ``text`` is empty
        (the default question is used), where the base
        ``VisionService`` would pass it downstream unanswered. A
        ``ServiceUpdateSettingsFrame`` addressed to this service is
        applied and consumed; an unaddressed one is applied and
        passed on so other services can apply it too. An invalid
        update yields one ``ErrorFrame`` and changes nothing.
        """
        if isinstance(frame, ServiceUpdateSettingsFrame):
            if frame.service is not None and frame.service is not self:
                await self.push_frame(frame, direction)
                return
            try:
                if frame.delta is not None:
                    delta = frame.delta
                elif frame.settings:
                    delta = self.Settings.from_mapping(frame.settings)
                else:
                    delta = self.Settings()
                await self._update_settings(delta)
            except (TypeError, ValueError) as e:
                await self.push_error_frame(
                    ErrorFrame(error=f"Invalid vision settings update: {e}")
                )
                return
            if frame.service is None:
                await self.push_frame(frame, direction)
            return
        if isinstance(frame, UserImageRawFrame):
            await AIService.process_frame(self, frame, direction)
            # UserImageRawFrame is a SystemFrame: awaiting the
            # request here would block the system lane, so an
            # InterruptionFrame queued behind it could never cancel
            # the in-flight request. Run it as a task instead;
            # _start_interruption cancels it. Requests serialize on
            # the lock inside the task, so answers stay in order.
            task = asyncio.create_task(self._run_vision_frame(frame))
            self._vision_tasks.add(task)
            task.add_done_callback(self._vision_tasks.discard)
            return
        await super().process_frame(frame, direction)

    async def _run_vision_frame(self, frame: UserImageRawFrame):
        """Answer one image frame, serialized against other frames."""
        async with self._vision_lock:
            await self.start_processing_metrics()
            try:
                await self.process_generator(self.run_vision(frame))
            except asyncio.CancelledError:
                logger.debug("Vision request interrupted")
                raise
            finally:
                await self.stop_processing_metrics()

    async def _cancel_vision_tasks(self):
        """Cancel in-flight and queued vision requests."""
        tasks = list(self._vision_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _start_interruption(self):
        """Cancel the in-flight vision request on interruption."""
        await self._cancel_vision_tasks()
        await super()._start_interruption()

    async def cancel(self, frame):
        """Cancel vision requests when the pipeline cancels."""
        await self._cancel_vision_tasks()
        await super().cancel(frame)

    async def cleanup(self):
        """Cancel vision requests at teardown."""
        await self._cancel_vision_tasks()
        await super().cleanup()

    @staticmethod
    def _frame_size(frame: UserImageRawFrame) -> tuple[int, int]:
        """Validated (width, height) from a frame, or raise ValueError."""
        size = frame.size
        if (
            not isinstance(size, (tuple, list))
            or len(size) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value < 1
                for value in size
            )
        ):
            raise ValueError("image frame size must be two positive integers")
        width, height = size
        if width * height > MAX_IMAGE_PIXELS:
            raise ValueError(
                f"image exceeds the {MAX_IMAGE_PIXELS}-pixel limit ({width}x{height})"
            )
        return width, height

    @staticmethod
    def _encode_image(frame: UserImageRawFrame) -> str:
        """Encode a frame as a base64 PNG/JPEG/WebP/GIF data URL.

        Pipecat image frames carry raw pixels with a size and a PIL
        mode such as ``RGB``; those are encoded to PNG, and the byte
        count must match the mode and size exactly. Bytes that
        already hold an encoded PNG, JPEG, WebP, or GIF image are
        fully decoded to validate them, then sent with metadata
        (EXIF, XMP, text chunks, comments) stripped, pixels
        untouched. When the frame format is
        a PIL mode and the byte count matches it exactly, the bytes
        are raw pixels even if they happen to start with an encoded
        image signature. Byte, pixel, and frame-count limits apply
        on both paths.
        """
        image = frame.image
        if not isinstance(image, (bytes, bytearray)) or not image:
            raise ValueError("image frame carries no image bytes")
        if len(image) > MAX_IMAGE_BYTES:
            raise ValueError(f"image exceeds the {MAX_IMAGE_BYTES}-byte limit")
        raw = bytes(image)

        encoded_format = None
        if raw.startswith(b"\x89PNG\r\n\x1a\n"):
            encoded_format = "png"
        elif raw.startswith(b"\xff\xd8\xff"):
            encoded_format = "jpeg"
        elif raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
            encoded_format = "webp"
        elif raw.startswith((b"GIF87a", b"GIF89a")):
            encoded_format = "gif"

        declared = frame.format if isinstance(frame.format, str) else None
        if declared and declared.upper() in ("PNG", "JPEG", "JPG", "WEBP", "GIF"):
            expected = "jpeg" if declared.upper() == "JPG" else declared.lower()
            if encoded_format != expected:
                raise ValueError(
                    f"image bytes do not match the declared {declared} format"
                )
            declared = None

        raw_size = None
        if declared in Image.MODES:
            try:
                width, height = GmicloudVisionService._frame_size(frame)
            except ValueError:
                if encoded_format is None:
                    raise
                # Encoded bytes with an unusable raw size: the size
                # and mode do not describe them, so send as encoded.
                declared = None
            if declared is not None:
                row_bytes = len(Image.new(declared, (width, 1)).tobytes())
                if len(raw) == row_bytes * height:
                    raw_size = (width, height)
                elif encoded_format is None:
                    raise ValueError(
                        f"raw {declared} image of {width}x{height} needs "
                        f"exactly {row_bytes * height} bytes, got {len(raw)}"
                    )

        if raw_size is not None:
            try:
                decoded = Image.frombytes(declared, raw_size, raw)
            except (ValueError, TypeError) as e:
                raise ValueError(
                    f"cannot decode raw image bytes as {declared} {raw_size}: {e}"
                ) from e
            if decoded.mode not in _PNG_MODES:
                decoded = decoded.convert(
                    "RGBA" if "A" in decoded.getbands() else "RGB"
                )
            buffer = io.BytesIO()
            try:
                decoded.save(buffer, format="PNG")
            except (OSError, ValueError) as e:
                raise ValueError(f"cannot encode raw image as PNG: {e}") from e
            payload = buffer.getvalue()
            if len(payload) > MAX_IMAGE_BYTES:
                raise ValueError(
                    f"encoded image exceeds the {MAX_IMAGE_BYTES}-byte limit"
                )
            mime = "image/png"
        elif encoded_format is not None:
            # The pixel cap below is stricter than Pillow's own
            # decompression-bomb warning threshold, so that
            # warning is silenced while validating.
            with _IMAGE_DECODE_LOCK, warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                try:
                    with Image.open(io.BytesIO(raw)) as opened:
                        if opened.format != _ENCODED_FORMATS[encoded_format]:
                            raise ValueError("image bytes are not a valid image")
                        width, height = opened.size
                        frame_count = getattr(opened, "n_frames", 1)
                        if width < 1 or height < 1:
                            raise ValueError("image size must be positive")
                        if width * height > MAX_IMAGE_PIXELS:
                            raise ValueError(
                                f"image exceeds the {MAX_IMAGE_PIXELS}-pixel limit "
                                f"({width}x{height})"
                            )
                        if frame_count > MAX_IMAGE_FRAMES or (
                            width * height * frame_count > MAX_IMAGE_PIXELS
                        ):
                            raise ValueError(
                                f"animated image exceeds the {MAX_IMAGE_FRAMES}-frame "
                                f"or {MAX_IMAGE_PIXELS}-pixel limit"
                            )
                        opened.verify()
                    # verify() leaves the image unusable; reopen and decode
                    # every frame so truncated data cannot slip through.
                    with Image.open(io.BytesIO(raw)) as opened:
                        for index in range(getattr(opened, "n_frames", 1)):
                            opened.seek(index)
                            opened.load()
                except ValueError:
                    raise
                except (
                    UnidentifiedImageError,
                    OSError,
                    Image.DecompressionBombError,
                ) as e:
                    raise ValueError("image bytes are not a valid image") from e
            payload = _strip_image_metadata(raw, encoded_format)
            mime = f"image/{encoded_format}"
        elif not declared:
            raise ValueError("image frame format is required for raw pixel bytes")
        else:
            raise ValueError(f"unsupported image frame format: {declared!r}")

        encoded = base64.b64encode(payload).decode("ascii")
        return f"data:{mime};base64,{encoded}"

    def _build_body(self, frame: UserImageRawFrame, data_url: str) -> dict[str, Any]:
        """Build the chat completions request body for one frame."""
        if frame.text is not None and not isinstance(frame.text, str):
            raise ValueError("image frame text must be a string")
        question = (frame.text or "").strip() or DEFAULT_PROMPT
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"image question exceeds {MAX_QUESTION_CHARS} characters")
        image_url: dict[str, Any] = {"url": data_url}
        detail = self._settings.image_detail
        if detail is not NOT_GIVEN and detail is not None:
            image_url["detail"] = detail

        messages: list[dict[str, Any]] = []
        system = self._settings.system_instruction
        if system is not NOT_GIVEN and system:
            messages.append({"role": "system", "content": system})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {"type": "image_url", "image_url": image_url},
                ],
            }
        )

        body: dict[str, Any] = {}
        extra = self._settings.extra_payload
        if isinstance(extra, dict):
            body.update(copy.deepcopy(extra))
        body["model"] = self._settings.model
        body["messages"] = messages
        body["stream"] = bool(self._settings.stream)
        for name in ("temperature", "top_p", "max_completion_tokens"):
            value = getattr(self._settings, name)
            if value is not NOT_GIVEN and value is not None:
                body[name] = value
        return body

    async def _stream_answer(
        self, response: aiohttp.ClientResponse
    ) -> AsyncGenerator[str, None]:
        """Yield answer text chunks from a server-sent event stream.

        Decoding is incremental, so a multi-byte character split
        across network chunks survives. Line, total-stream, and
        total-answer sizes are bounded; exceeding any of them is an
        error, not unbounded memory growth.
        """
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        buffer = ""
        stream_bytes = 0
        answer_chars = 0

        def checked(text: str) -> str:
            nonlocal answer_chars
            answer_chars += len(text)
            if answer_chars > MAX_ANSWER_CHARS:
                raise ValueError(
                    f"GMI Cloud vision answer exceeds {MAX_ANSWER_CHARS} characters"
                )
            return text

        async for chunk in response.content.iter_any():
            stream_bytes += len(chunk)
            if stream_bytes > MAX_STREAM_BYTES:
                raise ValueError(
                    f"GMI Cloud vision stream exceeds {MAX_STREAM_BYTES} bytes"
                )
            buffer += decoder.decode(chunk)
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                if len(line) > MAX_SSE_LINE_CHARS:
                    raise ValueError("GMI Cloud API returned an oversized stream chunk")
                if line.strip() == "data: [DONE]":
                    return
                text = self._sse_line_text(line)
                if text:
                    yield checked(text)
            if len(buffer) > MAX_SSE_LINE_CHARS:
                raise ValueError("GMI Cloud API returned an oversized stream chunk")
        buffer += decoder.decode(b"", final=True)
        if buffer.strip() and buffer.strip() != "data: [DONE]":
            if len(buffer) > MAX_SSE_LINE_CHARS:
                raise ValueError("GMI Cloud API returned an oversized stream chunk")
            text = self._sse_line_text(buffer)
            if text:
                yield checked(text)

    @staticmethod
    def _sse_line_text(line: str) -> str:
        """Answer text from one SSE line, or an empty string."""
        line = line.strip()
        if not line.startswith("data:"):
            return ""
        payload = line[len("data:") :].strip()
        if not payload or payload == "[DONE]":
            return ""
        try:
            data = json.loads(payload)
        except (json.JSONDecodeError, RecursionError) as e:
            raise ValueError("GMI Cloud API returned a malformed stream chunk") from e
        if not isinstance(data, dict):
            return ""
        error = _provider_error(data)
        if error:
            raise ValueError(f"GMI Cloud API error: {error}")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            return ""
        first = choices[0]
        if not isinstance(first, dict):
            return ""
        return _choice_text(first)

    @staticmethod
    async def _read_bounded(response: aiohttp.ClientResponse, limit: int) -> bytes:
        """Read at most ``limit`` bytes of a response body."""
        return await response.content.read(limit)

    async def _json_answer(self, response: aiohttp.ClientResponse) -> str:
        """Answer text from a non-streaming JSON response body."""
        raw = await self._read_bounded(response, MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise ValueError(
                f"GMI Cloud vision response exceeds {MAX_RESPONSE_BYTES} bytes"
            )
        try:
            data = json.loads(raw.decode("utf-8", errors="replace"))
        except (json.JSONDecodeError, RecursionError) as e:
            raise ValueError("GMI Cloud API returned a malformed response") from e
        error = _provider_error(data)
        if error:
            raise ValueError(f"GMI Cloud API error: {error}")
        if isinstance(data, dict):
            choices = data.get("choices")
            if isinstance(choices, list) and choices:
                first = choices[0]
                if isinstance(first, dict):
                    text = _choice_text(first)
                    if len(text) > MAX_ANSWER_CHARS:
                        raise ValueError(
                            "GMI Cloud vision answer exceeds "
                            f"{MAX_ANSWER_CHARS} characters"
                        )
                    return text
        return ""

    async def run_vision(self, frame: UserImageRawFrame) -> AsyncGenerator[Frame, None]:
        """Answer the frame's question about its image.

        Args:
            frame: The image frame. ``frame.text`` is the question;
                when it is empty, the model is asked to describe the
                image.

        Yields:
            VisionFullResponseStartFrame: Before the first answer text.
            VisionTextFrame: Answer text, streamed when
                ``settings.stream`` is True.
            VisionFullResponseEndFrame: After the answer, or after an
                error that interrupted streaming.
            ErrorFrame: Exactly one, if the request fails. No end
                frame follows an error that happened before any
                answer text, because no response was started.
        """
        started = False
        await self.start_ttfb_metrics()
        try:
            # Re-validate in case settings were mutated directly
            # after construction or a runtime update.
            self._validate_settings(self._settings)
            data_url = await asyncio.to_thread(self._encode_image, frame)
            body = self._build_body(frame, data_url)
            headers = {
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            }
            logger.debug(f"Vision request for model {self._settings.model}")
            timeout = aiohttp.ClientTimeout(total=self._timeout_secs)
            async with self._session.post(
                f"{self._base_url}/chat/completions",
                json=body,
                headers=headers,
                timeout=timeout,
                # A redirect could downgrade to HTTP or point at an
                # internal address with the request attached; the
                # configured endpoint must answer directly.
                allow_redirects=False,
            ) as response:
                if response.status != 200:
                    raw_error = await self._read_bounded(response, MAX_ERROR_BODY_BYTES)
                    error_text = raw_error.decode("utf-8", errors="replace")
                    raise ValueError(
                        f"GMI Cloud API error: HTTP {response.status} - "
                        f"{_redact(error_text, self._api_key)}"
                    )
                content_type = getattr(response, "content_type", "") or ""
                if self._settings.stream and "application/json" not in content_type:
                    async for text in self._stream_answer(response):
                        if not started:
                            started = True
                            yield VisionFullResponseStartFrame()
                            await self.stop_ttfb_metrics()
                        yield VisionTextFrame(text=text)
                else:
                    # Non-streaming, or a JSON body answering a
                    # streaming request (an error object, or a
                    # provider that ignored stream=True).
                    text = await self._json_answer(response)
                    if text:
                        started = True
                        yield VisionFullResponseStartFrame()
                        await self.stop_ttfb_metrics()
                        yield VisionTextFrame(text=text)
            if not started:
                await self.cancel_ttfb_metrics()
                yield ErrorFrame(error="GMI Cloud vision model returned no answer text")
                return
            yield VisionFullResponseEndFrame()
        except asyncio.CancelledError:
            if not started:
                await self.cancel_ttfb_metrics()
            raise
        except TimeoutError:
            if not started:
                await self.cancel_ttfb_metrics()
            yield ErrorFrame(
                error=(
                    "GMI Cloud vision request timed out after "
                    f"{self._timeout_secs:g} seconds"
                )
            )
            if started:
                yield VisionFullResponseEndFrame()
        except Exception as e:  # noqa: BLE001 - service boundary yields ErrorFrame
            if not started:
                await self.cancel_ttfb_metrics()
            yield ErrorFrame(
                error=f"GMI Cloud vision error: {_redact(str(e), self._api_key)}"
            )
            if started:
                yield VisionFullResponseEndFrame()
