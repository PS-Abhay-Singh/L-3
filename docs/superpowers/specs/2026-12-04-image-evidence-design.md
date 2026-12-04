# Image evidence (screenshots) - design

Status: approved by the user on 2026-12-04 ("approved"), after the trade-off below was stated.

## Why
Some checklist items ask for a screenshot (for example "Screenshot of the report library results").
The evidence uploader only took `.log`, `.txt`, `.json`, `.csv`, so the user could not provide it.

## Goals
- Accept `.png`, `.jpg`, `.jpeg` (up to 5 MB, at most 5 images per check) in the evidence uploader.
- Turn each image into text with a vision model, then run the existing redaction and AI review.
- Say clearly which provider read the images, and when a fallback happened.

## Non-goals / anti-goals
- No rule checks on images (no time window or example-id check on pixels).
- Must never silently treat an unreadable image as good evidence.
- No image storage: images live only in the request.

## Approaches
1. **Transcribe, then review (chosen).** One vision call per image gives text (visible text plus a
   one-line description); that text goes through the normal redaction and review. Reuses the whole
   text path and the provider fallback.
2. Attach only, "needs human review", no AI. Safest for privacy, no feedback. Rejected by the user.
3. Send the image straight into the review call. Needs every provider to be vision-capable and
   makes the structured review less reliable. Rejected.

## Design
- `EvidenceItem` gains `image_b64` and `image_mime` (`image/png` or `image/jpeg`). Validated: mime,
  valid base64, file signature matches the mime, size cap; at most 5 images per request.
- Providers: `OpenAIProvider.read_image` uses the same model as everything else (gpt-4o-mini reads
  images). `NvidiaProvider` reads images only if `NVIDIA_VISION_MODEL` is set, because its default
  model is text-only. `ProviderChain.transcribe_image` runs the same fallback loop over the
  vision-capable providers only.
- `EvidenceChecker` transcribes images first (concurrently). Image items get `detected_format`
  `image` and skip the log rules. Result is `needs_more` (never silently ok) when: no provider can
  read images, every provider fails, or the transcript is empty. These do not fail the whole check.
- The transcript is redacted like any evidence. `EvidenceCheck.vision_llm` says who read the images.
- Privacy (stated to and accepted by the user): the image itself cannot be masked, so a secret
  visible in a screenshot goes unmasked to OpenAI, or to the NVIDIA vision model after a fallback.
  The UI says so next to the uploader.
- UI timeout raised to 240 s: image reading adds up to two 30 s attempts before the review.

## Left to the builder
Prompt wording for transcription; the exact UI copy.
