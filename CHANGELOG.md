# Changelog

## 0.1.0

- Initial release: `GmicloudVisionService` (Pipecat `VisionService`)
  for GMI Cloud vision-language models through the OpenAI-compatible
  chat completions endpoint.
- Default model `google/gemini-3.6-flash`, whose GMI Cloud model page
  documents image input through this endpoint. MODELS.md lists the
  other image-input models checked against GMI Cloud's own pages.
- Raw pixel frames are encoded to PNG; encoded PNG, JPEG, WebP, and
  GIF bytes are validated, stripped of metadata (EXIF, XMP, text
  chunks, comments), and sent as a base64 data URL
  in an `image_url` content part.
- Answers stream as `VisionTextFrame` chunks between
  `VisionFullResponseStartFrame` and `VisionFullResponseEndFrame`;
  `stream=False` returns the full answer in one frame. Failures yield
  exactly one `ErrorFrame` with the API key and image data redacted.
- Settings are validated at construction and on runtime updates,
  images are bounded by bytes, pixels, and frame count, redirects
  are not followed, provider output is size-bounded, and an
  interruption cancels the in-flight request.
