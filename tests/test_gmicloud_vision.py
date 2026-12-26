# Copyright (c) 2026, Jayanng
#
# SPDX-License-Identifier: BSD-2-Clause

"""Unit tests for GmicloudVisionService with a mocked GMI endpoint."""

import asyncio
import base64
import io
import json
import struct
import zlib

import pytest
from PIL import Image
from pipecat.frames.frames import (
    ErrorFrame,
    ServiceUpdateSettingsFrame,
    UserImageRawFrame,
    VisionFullResponseEndFrame,
    VisionFullResponseStartFrame,
    VisionTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from pipecat_gmicloud_vision import GmicloudVisionService
from pipecat_gmicloud_vision.vision import (
    DEFAULT_MODEL,
    MAX_ANSWER_CHARS,
    MAX_IMAGE_BYTES,
    MAX_SSE_LINE_CHARS,
)

API_KEY = "test-key-not-real"


def _png_bytes(color="red", size=(8, 6)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def _frame(text="What colour is this?", **overrides):
    image = Image.new("RGB", (8, 6), "red")
    values = {
        "image": image.tobytes(),
        "size": image.size,
        "format": "RGB",
        "text": text,
    }
    values.update(overrides)
    return UserImageRawFrame(**values)


def _sse(*chunks):
    lines = []
    for chunk in chunks:
        lines.append("data: " + json.dumps(chunk))
    lines.append("data: [DONE]")
    return ("\n".join(lines) + "\n").encode()


def _delta(text, **extra):
    delta = {"content": text}
    delta.update(extra)
    return {"choices": [{"delta": delta}]}


class _FakeContent:
    def __init__(self, payload: bytes, split=None):
        self._payload = payload
        self._split = split

    async def iter_any(self):
        if self._split:
            for index in range(0, len(self._payload), self._split):
                yield self._payload[index : index + self._split]
        else:
            yield self._payload

    async def read(self, limit=-1):
        if limit is None or limit < 0:
            return self._payload
        return self._payload[:limit]


class _FakeResponse:
    def __init__(
        self,
        status=200,
        payload=b"",
        json_data=None,
        text_data="",
        content_type="text/event-stream",
    ):
        self.status = status
        if json_data is not None:
            payload = json.dumps(json_data).encode()
            content_type = "application/json"
        if text_data:
            payload = text_data.encode()
        self.content = _FakeContent(payload)
        self.content_type = content_type

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


class _FakeSession:
    def __init__(self, response=None, error=None):
        self._response = response
        self._error = error
        self.calls = []

    def post(self, url, json=None, headers=None, timeout=None, allow_redirects=True):
        self.calls.append(
            {
                "url": url,
                "json": json,
                "headers": headers,
                "timeout": timeout,
                "allow_redirects": allow_redirects,
            }
        )
        if self._error is not None:
            raise self._error
        return self._response


def _service(session, **kwargs):
    return GmicloudVisionService(api_key=API_KEY, aiohttp_session=session, **kwargs)


async def _collect(service, frame):
    return [item async for item in service.run_vision(frame)]


def _texts(frames):
    return [f.text for f in frames if isinstance(f, VisionTextFrame)]


# Construction and settings


def test_defaults():
    service = _service(_FakeSession())
    assert service._settings.model == DEFAULT_MODEL
    assert service._settings.stream is True
    assert service._settings.max_completion_tokens == 1000
    assert service.can_generate_metrics() is True


def test_settings_override_and_deprecated_model():
    service = _service(
        _FakeSession(),
        model="Qwen/Qwen3.8-27B",
        settings=GmicloudVisionService.Settings(model="openai/gpt-6.2-sol"),
    )
    assert service._settings.model == "openai/gpt-6.2-sol"


@pytest.mark.parametrize("api_key", ["", "  ", None, 42])
def test_invalid_api_key_rejected(api_key):
    with pytest.raises(ValueError):
        GmicloudVisionService(api_key=api_key, aiohttp_session=_FakeSession())


def test_missing_session_rejected():
    with pytest.raises(TypeError):
        GmicloudVisionService(api_key=API_KEY, aiohttp_session=None)


@pytest.mark.parametrize(
    "base_url",
    ["http://api.gmi-serving.com/v1", "ftp://example.com", "not-a-url", ""],
)
def test_non_https_base_url_rejected(base_url):
    with pytest.raises(ValueError):
        _service(_FakeSession(), base_url=base_url)


def test_localhost_http_base_url_allowed():
    service = _service(_FakeSession(), base_url="http://127.0.0.1:8443/v1/")
    assert service._base_url == "http://127.0.0.1:8443/v1"


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), True])
def test_invalid_timeout_rejected(timeout):
    with pytest.raises(ValueError):
        _service(_FakeSession(), timeout_secs=timeout)


@pytest.mark.parametrize(
    "settings",
    [
        GmicloudVisionService.Settings(model=""),
        GmicloudVisionService.Settings(temperature=-0.5),
        GmicloudVisionService.Settings(top_p=float("inf")),
        GmicloudVisionService.Settings(max_completion_tokens=0),
        GmicloudVisionService.Settings(max_completion_tokens=True),
        GmicloudVisionService.Settings(stream="yes"),
        GmicloudVisionService.Settings(image_detail="huge"),
        GmicloudVisionService.Settings(extra_payload={"model": "x"}),
        GmicloudVisionService.Settings(extra_payload={"messages": []}),
        GmicloudVisionService.Settings(extra_payload={"stream": False}),
    ],
)
def test_invalid_settings_rejected(settings):
    with pytest.raises(ValueError):
        _service(_FakeSession(), settings=settings)


def test_extra_payload_must_be_dict_and_is_copied():
    with pytest.raises(TypeError):
        _service(
            _FakeSession(),
            settings=GmicloudVisionService.Settings(extra_payload=["x"]),
        )
    extra = {"seed": 7}
    service = _service(
        _FakeSession(),
        settings=GmicloudVisionService.Settings(extra_payload=extra),
    )
    extra["seed"] = 99
    assert service._settings.extra_payload == {"seed": 7}


# Image encoding


def test_raw_pixels_encoded_as_png_data_url():
    url = GmicloudVisionService._encode_image(_frame())
    assert url.startswith("data:image/png;base64,")
    decoded = base64.b64decode(url.split(",", 1)[1])
    with Image.open(io.BytesIO(decoded)) as image:
        assert image.size == (8, 6)
        assert image.mode == "RGB"


def test_encoded_png_sent_as_is():
    png = _png_bytes()
    url = GmicloudVisionService._encode_image(
        _frame(image=png, size=(8, 6), format=None)
    )
    assert base64.b64decode(url.split(",", 1)[1]) == png


def test_encoded_jpeg_mime_type():
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), "blue").save(buffer, format="JPEG")
    url = GmicloudVisionService._encode_image(
        _frame(image=buffer.getvalue(), size=(4, 4), format=None)
    )
    assert url.startswith("data:image/jpeg;base64,")


@pytest.mark.parametrize(
    "frame",
    [
        _frame(image=b""),
        _frame(image=b"\x00" * (MAX_IMAGE_BYTES + 1)),
        _frame(image=b"\x89PNG\r\n\x1a\nnot-a-png", format=None),
        _frame(format=None),
        _frame(size=(0, 6)),
        _frame(image=b"\x01\x02\x03"),
    ],
)
def test_invalid_images_rejected(frame):
    with pytest.raises(ValueError):
        GmicloudVisionService._encode_image(frame)


# Request shape and streaming


@pytest.mark.asyncio
async def test_streaming_answer_frame_sequence_and_request():
    session = _FakeSession(
        _FakeResponse(payload=_sse(_delta("A red "), _delta("rectangle.")))
    )
    frames = await _collect(_service(session), _frame())
    assert [type(f) for f in frames] == [
        VisionFullResponseStartFrame,
        VisionTextFrame,
        VisionTextFrame,
        VisionFullResponseEndFrame,
    ]
    assert _texts(frames) == ["A red ", "rectangle."]

    call = session.calls[0]
    assert call["url"] == "https://api.gmi-serving.com/v1/chat/completions"
    assert call["headers"]["Authorization"] == f"Bearer {API_KEY}"
    body = call["json"]
    assert body["model"] == DEFAULT_MODEL
    assert body["stream"] is True
    assert body["max_completion_tokens"] == 1000
    assert "temperature" not in body
    content = body["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "What colour is this?"}
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "detail" not in content[1]["image_url"]


@pytest.mark.asyncio
async def test_stream_split_across_chunks_and_reasoning_ignored():
    payload = _sse(
        {"choices": [{"delta": {"reasoning_content": "thinking", "content": ""}}]},
        _delta("Blue."),
    )
    response = _FakeResponse(payload=payload)
    response.content = _FakeContent(payload, split=7)
    frames = await _collect(_service(_FakeSession(response)), _frame())
    assert _texts(frames) == ["Blue."]


@pytest.mark.asyncio
async def test_empty_question_uses_default_prompt_and_system_message():
    session = _FakeSession(_FakeResponse(payload=_sse(_delta("Red."))))
    service = _service(
        session,
        settings=GmicloudVisionService.Settings(
            system_instruction="Answer briefly.",
            temperature=0.2,
            image_detail="low",
            extra_payload={"seed": 3},
        ),
    )
    await _collect(service, _frame(text="  "))
    body = session.calls[0]["json"]
    assert body["messages"][0] == {
        "role": "system",
        "content": "Answer briefly.",
    }
    assert body["messages"][1]["content"][0]["text"] == "Describe this image."
    assert body["messages"][1]["content"][1]["image_url"]["detail"] == "low"
    assert body["temperature"] == 0.2
    assert body["seed"] == 3


@pytest.mark.asyncio
async def test_non_streaming_answer():
    session = _FakeSession(
        _FakeResponse(
            json_data={"choices": [{"message": {"content": "A red rectangle."}}]}
        )
    )
    service = _service(session, settings=GmicloudVisionService.Settings(stream=False))
    frames = await _collect(service, _frame())
    assert _texts(frames) == ["A red rectangle."]
    assert session.calls[0]["json"]["stream"] is False


@pytest.mark.asyncio
async def test_content_parts_answer():
    session = _FakeSession(
        _FakeResponse(
            payload=_sse(
                {
                    "choices": [
                        {
                            "delta": {
                                "content": [
                                    {"type": "text", "text": "Green "},
                                    {"type": "image_url", "image_url": {}},
                                    {"type": "text", "text": "square."},
                                ]
                            }
                        }
                    ]
                }
            )
        )
    )
    frames = await _collect(_service(session), _frame())
    assert _texts(frames) == ["Green square."]


# Errors: exactly one ErrorFrame, secrets redacted


@pytest.mark.asyncio
async def test_http_error_redacts_key_and_image():
    body = f"bad key {API_KEY} Bearer {API_KEY} data:image/png;base64,iVBORw0KGgo="
    session = _FakeSession(_FakeResponse(status=401, text_data=body))
    frames = await _collect(_service(session), _frame())
    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert "HTTP 401" in frames[0].error
    assert API_KEY not in frames[0].error
    assert "iVBORw0KGgo" not in frames[0].error


@pytest.mark.asyncio
async def test_empty_stream_is_one_error():
    session = _FakeSession(_FakeResponse(payload=_sse(_delta(""))))
    frames = await _collect(_service(session), _frame())
    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert "no answer text" in frames[0].error


@pytest.mark.asyncio
async def test_mid_stream_error_closes_response():
    payload = _sse(
        _delta("Partial "),
        {"error": {"message": "model stopped"}},
    )
    session = _FakeSession(_FakeResponse(payload=payload))
    frames = await _collect(_service(session), _frame())
    assert [type(f) for f in frames] == [
        VisionFullResponseStartFrame,
        VisionTextFrame,
        ErrorFrame,
        VisionFullResponseEndFrame,
    ]
    assert "model stopped" in frames[2].error


@pytest.mark.asyncio
async def test_malformed_stream_chunk_is_one_error():
    session = _FakeSession(_FakeResponse(payload=b"data: {not json}\n"))
    frames = await _collect(_service(session), _frame())
    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert "malformed stream chunk" in frames[0].error


@pytest.mark.asyncio
async def test_timeout_is_one_error():
    session = _FakeSession(error=TimeoutError())
    frames = await _collect(_service(session, timeout_secs=5), _frame())
    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert "timed out after 5 seconds" in frames[0].error


@pytest.mark.asyncio
async def test_invalid_image_is_one_error_without_request():
    session = _FakeSession(_FakeResponse(payload=_sse(_delta("x"))))
    frames = await _collect(_service(session), _frame(image=b""))
    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert session.calls == []


@pytest.mark.asyncio
async def test_cancellation_propagates():
    session = _FakeSession(error=asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        await _collect(_service(session), _frame())


# Hardening: settings, URLs, and runtime updates


@pytest.mark.parametrize(
    "settings",
    [
        GmicloudVisionService.Settings(temperature=2.5),
        GmicloudVisionService.Settings(top_p=1.5),
        GmicloudVisionService.Settings(system_instruction=123),
        GmicloudVisionService.Settings(image_detail=["high"]),
        GmicloudVisionService.Settings(model="bad model"),
        GmicloudVisionService.Settings(max_completion_tokens=10**9),
        GmicloudVisionService.Settings(extra_payload={"temperature": 99}),
        GmicloudVisionService.Settings(extra_payload={"n": 10}),
        GmicloudVisionService.Settings(extra_payload={"api_key": "secret"}),
        GmicloudVisionService.Settings(extra_payload={"Authorization": "x"}),
        GmicloudVisionService.Settings(extra_payload={1: "x"}),
        GmicloudVisionService.Settings(extra_payload={"x": {1, 2}}),
        GmicloudVisionService.Settings(extra_payload={"x": float("nan")}),
    ],
)
def test_more_invalid_settings_rejected(settings):
    with pytest.raises((TypeError, ValueError)):
        _service(_FakeSession(), settings=settings)


def test_unknown_setting_rejected():
    settings = GmicloudVisionService.Settings.from_mapping({"bogus": 1})
    with pytest.raises(ValueError, match="unknown settings"):
        _service(_FakeSession(), settings=settings)


@pytest.mark.parametrize(
    "base_url",
    [
        "https://user:pass@api.gmi-serving.com/v1",
        "https://api.gmi-serving.com/v1?x=1",
        "https://api.gmi-serving.com/v1#frag",
        "https://api.gmi-serving.com\\@evil.example/v1",
        "https://api.gmi-serving.com /v1",
        "https://api.gmi-serving.com:99999/v1",
        "https:///v1",
    ],
)
def test_unsafe_base_url_rejected(base_url):
    with pytest.raises(ValueError):
        _service(_FakeSession(), base_url=base_url)


def test_api_key_with_whitespace_rejected():
    with pytest.raises(ValueError):
        GmicloudVisionService(
            api_key="key\nInjected: x", aiohttp_session=_FakeSession()
        )


@pytest.mark.asyncio
async def test_runtime_update_validated_atomically_and_copied():
    service = _service(_FakeSession())
    extra = {"seed": 1}
    await service._update_settings(
        GmicloudVisionService.Settings(model="Qwen/Qwen3.8-27B", extra_payload=extra)
    )
    extra["seed"] = 99
    extra["model"] = "evil"
    assert service._settings.model == "Qwen/Qwen3.8-27B"
    assert service._settings.extra_payload == {"seed": 1}
    with pytest.raises(ValueError):
        await service._update_settings(
            GmicloudVisionService.Settings(model="", temperature=-5)
        )
    # The invalid update changed nothing.
    assert service._settings.model == "Qwen/Qwen3.8-27B"
    assert service._settings.temperature is None


@pytest.mark.asyncio
async def test_process_frame_settings_update_and_empty_text_image():
    session = _FakeSession(_FakeResponse(payload=_sse(_delta("Red."))))
    service = _service(session)
    pushed = []

    async def record(frame, direction=FrameDirection.DOWNSTREAM):
        pushed.append(frame)

    service.push_frame = record
    # Addressed update is applied and consumed.
    await service.process_frame(
        ServiceUpdateSettingsFrame(
            delta=GmicloudVisionService.Settings(temperature=0.5), service=service
        ),
        FrameDirection.DOWNSTREAM,
    )
    assert service._settings.temperature == 0.5
    assert pushed == []
    # Invalid update yields exactly one ErrorFrame and changes nothing.
    errors = []

    async def record_error(error):
        errors.append(error)

    service.push_error_frame = record_error
    await service.process_frame(
        ServiceUpdateSettingsFrame(
            delta=GmicloudVisionService.Settings(temperature=99), service=service
        ),
        FrameDirection.DOWNSTREAM,
    )
    assert len(errors) == 1
    assert isinstance(errors[0], ErrorFrame)
    assert service._settings.temperature == 0.5
    # An image frame with no question is answered with the default
    # prompt instead of passing downstream unanswered.
    await service.process_frame(_frame(text=""), FrameDirection.DOWNSTREAM)
    # Image frames run as a task so interruptions can cancel them.
    await asyncio.gather(*list(service._vision_tasks))
    assert session.calls[0]["json"]["messages"][0]["content"][0]["text"] == (
        "Describe this image."
    )
    assert any(isinstance(f, VisionTextFrame) for f in pushed)


# Hardening: image bounds


def _png_header(width, height):
    def chunk(kind, data):
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(b"\x00" * 1000))
        + chunk(b"IEND", b"")
    )


@pytest.mark.parametrize(
    "frame",
    [
        # 169 megapixels declared in a tiny PNG.
        _frame(image=_png_header(13000, 13000), format=None),
        # Raw bytes longer than the declared mode and size.
        _frame(image=Image.new("RGB", (8, 6)).tobytes() + b"EXTRA"),
        # Non-integer and wrong-arity sizes.
        _frame(size=("8", 6)),
        _frame(size=(8, 6, 1)),
        _frame(size=(True, 6)),
        # Declared encoded format does not match the bytes.
        _frame(image=_png_bytes(), format="JPEG"),
        # Unsupported declared format.
        _frame(image=b"\x00" * 10, format="TIFF"),
    ],
)
def test_more_invalid_images_rejected(frame):
    with pytest.raises(ValueError):
        GmicloudVisionService._encode_image(frame)


def test_raw_pixels_starting_with_png_signature_stay_raw():
    raw = b"\x89PNG\r\n\x1a\n" + Image.new("RGB", (8, 6), "red").tobytes()[8:]
    url = GmicloudVisionService._encode_image(_frame(image=raw, format="RGB"))
    decoded = base64.b64decode(url.split(",", 1)[1])
    with Image.open(io.BytesIO(decoded)) as image:
        assert image.size == (8, 6)


def test_cmyk_raw_pixels_converted_for_png():
    image = Image.new("CMYK", (4, 4), (0, 100, 100, 0))
    url = GmicloudVisionService._encode_image(
        _frame(image=image.tobytes(), size=(4, 4), format="CMYK")
    )
    assert url.startswith("data:image/png;base64,")


def test_animated_gif_frame_limit():
    buffer = io.BytesIO()
    frames = [Image.new("RGB", (64, 64), (i % 256, 0, 0)) for i in range(101)]
    frames[0].save(
        buffer, format="GIF", save_all=True, append_images=frames[1:], duration=10
    )
    with pytest.raises(ValueError):
        GmicloudVisionService._encode_image(
            _frame(image=buffer.getvalue(), size=(64, 64), format=None)
        )


# Hardening: provider output bounds and error shapes


@pytest.mark.asyncio
async def test_redirects_not_followed_and_3xx_is_one_error():
    session = _FakeSession(_FakeResponse(status=302, text_data="elsewhere"))
    frames = await _collect(_service(session), _frame())
    assert session.calls[0]["allow_redirects"] is False
    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert "HTTP 302" in frames[0].error


@pytest.mark.asyncio
async def test_sse_utf8_split_across_chunks():
    payload = (
        "data: "
        + json.dumps(
            {"choices": [{"delta": {"content": "café ☕"}}]}, ensure_ascii=False
        )
        + "\n"
    ).encode()
    response = _FakeResponse(payload=payload)
    response.content = _FakeContent(payload, split=1)
    frames = await _collect(_service(_FakeSession(response)), _frame())
    assert _texts(frames) == ["café ☕"]


@pytest.mark.asyncio
async def test_sse_oversized_line_is_one_error():
    payload = b"data: " + b"x" * (MAX_SSE_LINE_CHARS + 1) + b"\n"
    session = _FakeSession(_FakeResponse(payload=payload))
    frames = await _collect(_service(session), _frame())
    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert "oversized" in frames[0].error


@pytest.mark.asyncio
async def test_sse_answer_cap_is_one_error():
    payload = _sse(_delta("x" * (MAX_ANSWER_CHARS + 1)))
    session = _FakeSession(_FakeResponse(payload=payload))
    frames = await _collect(_service(session), _frame())
    assert [type(f) for f in frames] == [
        ErrorFrame,
    ]


@pytest.mark.asyncio
async def test_stream_done_stops_processing():
    payload = _sse(_delta("Done.")) + _sse({"error": {"message": "late"}})
    session = _FakeSession(_FakeResponse(payload=payload))
    frames = await _collect(_service(session), _frame())
    assert _texts(frames) == ["Done."]
    assert not any(isinstance(f, ErrorFrame) for f in frames)


@pytest.mark.asyncio
async def test_refusal_and_output_text_parts():
    session = _FakeSession(
        _FakeResponse(
            payload=_sse(
                {
                    "choices": [
                        {
                            "delta": {
                                "content": [
                                    {"type": "output_text", "text": "A square."}
                                ]
                            }
                        }
                    ]
                }
            )
        )
    )
    frames = await _collect(_service(session), _frame())
    assert _texts(frames) == ["A square."]

    session = _FakeSession(
        _FakeResponse(
            json_data={
                "choices": [{"message": {"content": "", "refusal": "cannot help"}}]
            }
        )
    )
    service = _service(session, settings=GmicloudVisionService.Settings(stream=False))
    frames = await _collect(service, _frame())
    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert "refused" in frames[0].error
    assert "cannot help" in frames[0].error


@pytest.mark.asyncio
async def test_json_error_body_on_streaming_request():
    session = _FakeSession(
        _FakeResponse(json_data={"error": {"message": "model not found"}})
    )
    frames = await _collect(_service(session), _frame())
    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert "model not found" in frames[0].error


@pytest.mark.asyncio
async def test_non_stream_error_object_and_malformed_json():
    session = _FakeSession(
        _FakeResponse(json_data={"error": {"message": "quota exceeded"}})
    )
    service = _service(session, settings=GmicloudVisionService.Settings(stream=False))
    frames = await _collect(service, _frame())
    assert len(frames) == 1
    assert "quota exceeded" in frames[0].error

    session = _FakeSession(
        _FakeResponse(payload=b"{not json", content_type="application/json")
    )
    service = _service(session, settings=GmicloudVisionService.Settings(stream=False))
    frames = await _collect(service, _frame())
    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert "malformed" in frames[0].error


@pytest.mark.asyncio
async def test_http_error_redacts_credential_fields():
    body = (
        '{"api_key": "other-secret-value", '
        '"authorization": "Bearer abc.def~ghi+jkl/mno="}'
    )
    session = _FakeSession(_FakeResponse(status=401, text_data=body))
    frames = await _collect(_service(session), _frame())
    assert len(frames) == 1
    assert "other-secret-value" not in frames[0].error
    assert "abc.def" not in frames[0].error
    assert "jkl/mno" not in frames[0].error


@pytest.mark.asyncio
async def test_mutated_settings_revalidated_before_request():
    session = _FakeSession(_FakeResponse(payload=_sse(_delta("x"))))
    service = _service(session)
    service._settings.temperature = -5
    frames = await _collect(service, _frame())
    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert session.calls == []


@pytest.mark.asyncio
async def test_ttfb_metrics_start_stop_and_cancel():
    session = _FakeSession(_FakeResponse(payload=_sse(_delta("Red."))))
    service = _service(session)
    calls = []

    async def record(name):
        calls.append(name)

    service.start_ttfb_metrics = lambda: record("start")
    service.stop_ttfb_metrics = lambda: record("stop")
    service.cancel_ttfb_metrics = lambda: record("cancel")
    frames = await _collect(service, _frame())
    assert _texts(frames) == ["Red."]
    assert calls == ["start", "stop"]

    session = _FakeSession(_FakeResponse(status=500, text_data="boom"))
    service = _service(session)
    calls.clear()
    service.start_ttfb_metrics = lambda: record("start")
    service.stop_ttfb_metrics = lambda: record("stop")
    service.cancel_ttfb_metrics = lambda: record("cancel")
    frames = await _collect(service, _frame())
    assert len(frames) == 1
    assert calls == ["start", "cancel"]


# Metadata stripping and pipeline interruption


def _payload_bytes(frame):
    url = GmicloudVisionService._encode_image(frame)
    return base64.b64decode(url.split(",", 1)[1])


def test_png_metadata_stripped_pixels_kept():
    from PIL.PngImagePlugin import PngInfo

    info = PngInfo()
    info.add_text("Comment", "secret-location-note")
    buffer = io.BytesIO()
    Image.new("RGB", (8, 6), "red").save(buffer, format="PNG", pnginfo=info)
    payload = _payload_bytes(_frame(image=buffer.getvalue(), format="PNG"))
    assert b"secret-location-note" not in payload
    assert b"tEXt" not in payload
    with Image.open(io.BytesIO(payload)) as image:
        assert image.size == (8, 6)
        assert image.getpixel((0, 0)) == (255, 0, 0)


def test_jpeg_exif_and_comment_stripped():
    buffer = io.BytesIO()
    image = Image.new("RGB", (8, 6), "blue")
    exif = Image.Exif()
    exif[0x010F] = "SecretCamera"
    image.save(buffer, format="JPEG", exif=exif, comment=b"secret-note")
    payload = _payload_bytes(_frame(image=buffer.getvalue(), format="JPEG"))
    assert b"SecretCamera" not in payload
    assert b"secret-note" not in payload
    with Image.open(io.BytesIO(payload)) as decoded:
        assert decoded.size == (8, 6)


def test_webp_metadata_stripped():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 6), "green").save(
        buffer,
        format="WEBP",
        exif=b"Exif\x00\x00secret-exif",
        xmp=b"<x:xmpmeta>secret</x:xmpmeta>",
    )
    payload = _payload_bytes(_frame(image=buffer.getvalue(), format="WEBP"))
    assert b"secret-exif" not in payload
    assert b"secret</x:xmpmeta>" not in payload
    with Image.open(io.BytesIO(payload)) as decoded:
        assert decoded.size == (8, 6)


def test_gif_comment_stripped_animation_kept():
    buffer = io.BytesIO()
    frames = [Image.new("RGB", (8, 6), color) for color in ("red", "blue")]
    frames[0].save(
        buffer,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0,
        comment=b"secret-gif-note",
    )
    payload = _payload_bytes(_frame(image=buffer.getvalue(), format="GIF"))
    assert b"secret-gif-note" not in payload
    with Image.open(io.BytesIO(payload)) as decoded:
        assert getattr(decoded, "n_frames", 1) == 2


class _BlockingContent:
    """Stream one chunk, then block until cancelled."""

    def __init__(self, first_chunk, started):
        self._first_chunk = first_chunk
        self._started = started
        self.cancelled = False

    async def iter_any(self):
        yield self._first_chunk
        self._started.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        yield b"data: [DONE]\n"

    async def read(self, limit=-1):
        return b""


class _QueueSession:
    """Fake session returning queued responses in order."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def post(self, url, json=None, headers=None, timeout=None, allow_redirects=True):
        self.calls.append(url)
        return self._responses.pop(0)


@pytest.mark.asyncio
async def test_interruption_cancels_request_and_service_recovers():
    """InterruptionFrame through a real pipeline cancels the request.

    The first answer streams one chunk then blocks. Interrupting
    must cancel the in-flight request with no ErrorFrame, and the
    same service must answer the next image frame normally.
    """
    from pipecat.frames.frames import EndFrame, InterruptionFrame
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.worker import PipelineWorker
    from pipecat.processors.frame_processor import FrameProcessor
    from pipecat.workers.runner import WorkerRunner

    streaming_started = asyncio.Event()
    blocking = _FakeResponse()
    blocking.content = _BlockingContent(
        ("data: " + json.dumps(_delta("Partial ")) + "\n").encode(),
        streaming_started,
    )
    session = _QueueSession(
        [blocking, _FakeResponse(payload=_sse(_delta("Blue square.")))]
    )
    service = _service(session)

    received = []
    second_done = asyncio.Event()

    class _Sink(FrameProcessor):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            received.append(frame)
            if isinstance(frame, VisionTextFrame) and frame.text == "Blue square.":
                second_done.set()
            await self.push_frame(frame, direction)

    worker = PipelineWorker(Pipeline([service, _Sink()]), cancel_on_idle_timeout=False)
    runner = WorkerRunner()
    await runner.add_workers(worker)
    started = asyncio.Event()

    @worker.event_handler("on_pipeline_started")
    async def _on_started(worker, frame):
        started.set()

    async def drive():
        await started.wait()
        await worker.queue_frame(_frame())
        await asyncio.wait_for(streaming_started.wait(), timeout=10)
        await worker.queue_frame(InterruptionFrame())
        # Give the interruption a moment to cancel the request,
        # then prove the service answers the next frame.
        await asyncio.sleep(0.5)
        assert blocking.content.cancelled
        await worker.queue_frame(_frame())
        await asyncio.wait_for(second_done.wait(), timeout=10)
        await worker.queue_frame(EndFrame())

    task = asyncio.create_task(drive())
    await asyncio.wait_for(runner.run(), timeout=30)
    await asyncio.wait_for(task, timeout=30)

    texts = [f.text for f in received if isinstance(f, VisionTextFrame)]
    assert texts == ["Partial ", "Blue square."]
    assert not [f for f in received if isinstance(f, ErrorFrame)]
    assert len(session.calls) == 2
