# pipecat-gmicloud-vision

A [Pipecat](https://github.com/pipecat-ai/pipecat) vision service for
[GMI Cloud](https://www.gmicloud.ai) vision-language models.
Community-maintained by [@Jayanng](https://github.com/Jayanng) (GMI
Cloud Ambassador). This is not an official GMI Cloud or Pipecat
project.

Send a `UserImageRawFrame` with a question, and the service asks a
GMI Cloud vision model about the image through the OpenAI-compatible
chat completions endpoint, streaming the answer back as Pipecat
vision frames. Put it next to
[`pipecat-gmicloud`](https://github.com/Jayanng/pipecat-gmicloud)
(TTS), [`pipecat-gmicloud-llm`](https://github.com/Jayanng/pipecat-gmicloud-llm)
(LLM), and
[`pipecat-gmicloud-image`](https://github.com/Jayanng/pipecat-gmicloud-image)
(image generation) for a voice agent that sees, thinks, speaks, and
draws on one GMI Cloud key.

## Models

The default model is `google/gemini-3.6-flash`. GMI Cloud's model
page for it documents image input through this endpoint. Any GMI
Cloud model that accepts image input works through the `model`
setting. [MODELS.md](MODELS.md) lists the image-input models checked
against GMI Cloud's own model pages, including `Qwen/Qwen3.8-27B`,
`Qwen/Qwen4-Max`, `openai/gpt-6.2-sol`, and
`deepseek-ai/deepseek-v4.1-flash-1214`.

## Installation

```bash
uv add pipecat-gmicloud-vision
```

Requires a GMI Cloud API key
([get one here](https://console.gmicloud.ai/)).

## Usage

```python
import os

import aiohttp
from pipecat.frames.frames import UserImageRawFrame
from pipecat.pipeline.pipeline import Pipeline

from pipecat_gmicloud_vision import GmicloudVisionService

async with aiohttp.ClientSession() as session:
    vision = GmicloudVisionService(
        api_key=os.environ["GMI_CLOUD_API_KEY"],
        aiohttp_session=session,
        settings=GmicloudVisionService.Settings(
            model="google/gemini-3.6-flash",
        ),
    )

    pipeline = Pipeline([vision, transport.output()])
    # Queue a UserImageRawFrame(image=raw_pixels, size=(width, height),
    # format="RGB", text="What is in this image?") and read the
    # VisionTextFrame answer downstream.
```

The frame's `text` is the question; an empty question asks the
model to describe the image. Raw pixel bytes with a size and a PIL
mode such as `RGB` are encoded to PNG before sending, and the byte
count must match the mode and size exactly. Bytes that already hold
an encoded PNG, JPEG, WebP, or GIF image are fully decoded to
validate them, then sent with metadata stripped: EXIF (including
GPS), XMP, PNG text chunks, and GIF comments never leave the
pipeline, and pixels and animation are untouched. Images are limited
to 20 MiB and 40 megapixels (animated images also to 100 frames).
Either way the image travels as a base64 data URL in an `image_url`
content part, the shape GMI Cloud documents for image input.

Answers arrive as `VisionFullResponseStartFrame`, one or more
`VisionTextFrame` chunks, then `VisionFullResponseEndFrame`. A
failure yields exactly one `ErrorFrame` with the API key and image
data redacted from the provider message. If streaming fails after
text has started, the error frame is followed by
`VisionFullResponseEndFrame` so downstream aggregators close.

### Constructor parameters

| Parameter | Default | Description |
|---|---|---|
| `api_key` | required | GMI Cloud API key |
| `aiohttp_session` | required | Shared aiohttp session |
| `base_url` | `https://api.gmi-serving.com/v1` | GMI Cloud OpenAI-compatible base URL (HTTPS; HTTP only for localhost) |
| `timeout_secs` | `60.0` | Total request timeout in seconds |
| `model` | deprecated | Use `settings=GmicloudVisionService.Settings(model=...)` instead |
| `settings` | unset | `GmicloudVisionService.Settings`, runtime-updatable, see below |

### Settings (runtime-updatable)

| Setting | Default | Description |
|---|---|---|
| `model` | `google/gemini-3.6-flash` | Any GMI Cloud model id that accepts image input |
| `system_instruction` | unset | Optional system message sent before the question |
| `temperature` | model default | Sampling temperature, 0 to 2 |
| `top_p` | model default | Nucleus sampling probability, 0 to 1 |
| `max_completion_tokens` | `1000` | Maximum completion tokens, including reasoning tokens |
| `stream` | `True` | Stream answer chunks; `False` returns one frame |
| `image_detail` | unset | `auto`, `low`, or `high`, sent as `image_url.detail` |
| `extra_payload` | `{}` | Provider-specific request fields; fields the service owns and credential-shaped fields are reserved |

Settings can be changed while the pipeline runs by queueing a
`ServiceUpdateSettingsFrame` with a
`GmicloudVisionService.Settings` delta addressed to the service.
An invalid update yields one `ErrorFrame` and changes nothing.

Reasoning models count reasoning tokens against
`max_completion_tokens`, so the default budget is 1000: a small
budget can be spent entirely on reasoning and return an empty
answer. Reasoning text is never yielded as vision text.

## Running the example

`examples/describe-one-image-gmicloud.py` draws a small test image,
asks the default model what is in it through a real Pipecat pipeline,
and prints the streamed answer. No transport is needed. Pass an
image path and a question to ask about your own image instead.

```bash
uv pip install pipecat-gmicloud-vision
export GMI_CLOUD_API_KEY="your-gmi-cloud-api-key"
python3 examples/describe-one-image-gmicloud.py
python3 examples/describe-one-image-gmicloud.py photo.jpg "What colour is the car?"
```

## Tests

```bash
python -m pytest tests/test_gmicloud_vision.py -q
```

The unit tests mock the GMI Cloud endpoint, so they spend no credit.
Live tests run only with `GMI_CLOUD_LIVE=1` and spend one vision
request per test on the live API.

## Live verification

Verified live on 2026-12-26 through a real Pipecat pipeline with a
480x300 test image (red circle, blue square) sent as a base64 data
URL. Every model in [MODELS.md](MODELS.md) answered correctly:

| Model | First text | Total |
|---|---|---|
| `google/gemini-3.6-flash` (default) | 2.4s | 2.43s |
| `Qwen/Qwen3.8-27B` | 3.49s | 3.76s |
| `Qwen/Qwen4-Max` | 3.08s | 3.19s |
| `openai/gpt-6.2-sol` | 4.4s | 4.69s |
| `deepseek-ai/deepseek-v4.1-flash-1214` | 1.77s | 1.77s |

An `InterruptionFrame` during a streamed answer cancels the
in-flight request, and the service answers the next image frame
normally; this is covered by a pipeline test in the unit suite.

## Pipecat compatibility

Built against Pipecat `VisionService` and `VisionSettings`
(`pipecat-ai>=1.17,<2`). Unit tests pass with Pipecat v1.17.0,
v1.18.0, and v1.19.0.

## Notes

- The service follows Pipecat's community integration conventions
  (`VisionService`, `run_vision` returning an async generator,
  `VisionFullResponseStartFrame` / `VisionTextFrame` /
  `VisionFullResponseEndFrame`, runtime-updatable `Settings`,
  processing metrics).
- Attribution: this is a community-maintained integration by a GMI
  Cloud Ambassador. GMI Cloud is the service provider; this package
  is not maintained by the Pipecat team or by GMI Cloud.

## License

BSD-2-Clause, same spirit as Pipecat. See [LICENSE](LICENSE).
