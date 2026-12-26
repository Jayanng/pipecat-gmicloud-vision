# Models

`GmicloudVisionService` sends the image and question to GMI Cloud's
OpenAI-compatible chat completions endpoint
(`https://api.gmi-serving.com/v1/chat/completions`) as an `image_url`
content part holding a base64 data URL. That is the image-input
request shape GMI Cloud documents on its model pages.

Any GMI Cloud model that accepts image input works through the
`model` setting. The models below were checked against GMI Cloud's
own model pages and blog, which document image input for each one,
and every one was verified live through this service on 2026-12-26
with a base64 data URL image. The catalog changes, so check the
model page before relying on a specific model id. Note the exact
DeepSeek id is lowercase, as documented by GMI Cloud.

| Model id | Image input evidence | Live verified |
|---|---|---|
| `google/gemini-3.6-flash` (default) | GMI Cloud model page documents a vision (image input) example through this endpoint; accepts text, code, images, audio, video, and PDF input | 2026-12-26, correct answer, 2.43s total |
| `Qwen/Qwen3.8-27B` | GMI Cloud model page: native vision-language model, native multimodal input (text, image, video), text-only output | 2026-12-26, correct answer, 3.76s total |
| `Qwen/Qwen4-Max` | GMI Cloud blog: input is text, images and video; vision is built into the model | 2026-12-26, correct answer, 3.19s total |
| `openai/gpt-6.2-sol` | GMI Cloud model page: accepts both text and image inputs, with an image input example through this endpoint | 2026-12-26, correct answer, 4.69s total |
| `deepseek-ai/deepseek-v4.1-flash-1214` | GMI Cloud model page: native multimodal visual understanding, with an image input example through this endpoint | 2026-12-26, correct answer, 1.77s total |

Switching models is one setting:

```python
settings=GmicloudVisionService.Settings(model="Qwen/Qwen3.8-27B")
```

Notes:

- A model that does not accept image input returns an API error,
  which the service yields as one `ErrorFrame` with the provider
  message, the API key redacted.
- Reasoning models count reasoning tokens against
  `max_completion_tokens`. The service defaults it to 1000 so a small
  budget cannot be spent before the answer starts. Reasoning text is
  never yielded as vision text.
- `image_detail` is omitted unless you set it, because not every
  model documents the `image_url.detail` field.
