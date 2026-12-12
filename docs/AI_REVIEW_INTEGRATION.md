# AI video review integration (Driftbound Studio)

Goal: let Claude in Chrome do a complete, critical review of a project's preview (and optionally apply fixes) with one copied prompt, and give it the API surface it needs to measure, compare and suggest new moving parts without guessing.

Background: a manual review of `midnight-alpine-express` on 2026-12-12 found four real problems (keyframe pulse from moving grain, snow reading as dots, reflection reading as grey haze, stacked bright ridges). All were found with ad-hoc JavaScript in the page. This spec turns those workarounds into Studio features.

Put this file in `docs/AI_REVIEW_INTEGRATION.md` and the prompt template in `docs/prompts/video_review.md`.

Estimates are for Claude Code working in this repo, building on existing parts.

---

## 1. Review prompt served by the Studio (priority 1, ~2 h)

- Template file: `docs/prompts/video_review.md` (delivered with this spec). Placeholders: `{{project_id}}`, `{{mode}}`, `{{project_facts}}`, `{{review_history}}`.
- `GET /api/projects/{pid}/review-prompt?mode=review|apply` returns `{ "prompt": "<text>" }` with placeholders filled:
  - `project_facts`: brief (name, category, primary and secondary keywords, search intent), render size/fps/loop, list of effects with type, mask and current params, mask names, newest preview path, approved image path, publisher, and the "not supported" notes from the effect catalog (section 2).
  - `review_history`: the last 3 entries from section 7, short form.
- UI: on the project page (Preview step) a button "Copy AI review prompt" with a Review / Apply toggle. Copies to clipboard and shows a toast.
- Acceptance: pasting the copied prompt into Claude in Chrome on the Studio tab needs no edits.

## 2. Effect catalog (priority 1, ~3 h)

- `GET /api/effects` returns every effect type the renderer supports:
  ```json
  { "type": "glass_reflection", "description": "...", "needs_mask": true,
    "params": { "opacity": {"type": "number", "default": 0.1, "min": 0, "max": 1, "unit": "alpha", "description": "..."},
                "radius":  {"type": "number", "default": 0.025, "unit": "frac", "description": "..."} },
    "not_supported": ["colour tint", "cabin ghost layer"] }
  ```
- Also include top-level animation keys (`grain`, `fit`, `focus`) and the render/encoder keys (section 6).
- Single source of truth: define the param schema next to each effect implementation and build the endpoint from it.
- `PUT /api/projects/{pid}/config`: validate `animation.effects[*].params` against the catalog. Unknown keys or out-of-range values return 422 with a clear message. Today unknown keys are silently accepted, so a typo looks like a fix but does nothing.

## 3. Frame preview with overrides, crops and full resolution (priority 1, ~2 h)

- Keep the current `GET /frame-preview?t=` as is.
- Add `POST /api/projects/{pid}/frame-preview`:
  ```json
  { "t": 60, "overrides": { "effects": { "snow": { "streak": 2.0 } }, "grain": 0 },
    "crop": [0.11, 0.08, 0.67, 0.60], "scale": 1.0, "format": "png" }
  ```
  - `overrides` is deep-merged into `data.animation` for this render only. Nothing is saved.
  - `crop` in frame fractions, `scale` 1.0 means full output resolution (2560 wide).
  - Returns the image.
- Acceptance: an A/B of two snow settings needs two POST calls and no config writes.

## 4. Keep earlier previews (priority 2, ~1 h)

- A new preview build must not replace the previous file. Keep the last 3 previews per project.
- `data.previews`: list of `{ path, built_at, config_hash, animation_snapshot, parts, qa_summary }`, newest first. Keep `data.preview_*` fields pointing at the newest for backward compatibility.
- Delete older files beyond 3 (respect disk).

## 5. Measurements in qa_auto (priority 2, ~5 h)

Add these items to `qa_auto.items` (same shape: group, check, status, measured, target, detail, blocking, effect). Run on the preview mp4 at full resolution.

| Check | Method | Target |
|---|---|---|
| Pan speed per `pan_layer` | 5 times (10%, 30%, 50%, 70%, 90% of loop), frame t vs t+5 s; column profile per row band inside the layer's visible area using a trimmed median per column (10th to 60th percentile, ignores particles), high-pass (41 px mean), sub-pixel cross-correlation | expected = strip width in output px x tiles_per_loop / loop_seconds; each sample within 5%, spread under 5% |
| Loop seam vs keyframes | seam step (last frame vs t=0) compared with steps at 3 keyframes inside the loop and 3 normal steps, per band | seam step at most 1.2x the median keyframe step |
| Keyframe pulse | static region (outside all masks, largest calm area), mean abs diff frame to frame for the first 11 s | no periodic jumps above 0.3 |
| Static outside masks | frame at 5% vs 55% of loop, outside every effect mask plus a 0.6% margin | mean under 0.3, no pixel above 12 |
| Particle shape per `particles` effect | high-pass (19 px box blur), threshold +12, connected components, second moments: length, aspect, angle, count | report only, plus warn when median aspect under 1.5 for streak at or above 2 |
| Overlay lift (`glass_reflection`) | median luminance and R/B lift vs the approved base image per quadrant of its mask | warn when any quadrant lifts more than +6 luminance over the mask median |
| Fade bands of pan layers | row profile through each layer's top fade; look for a second-derivative spike | no spike above 2 levels |

Reference implementations exist as browser JavaScript from the 2026-12-12 review; port them to Python/numpy (or OpenCV) in the QA module.

## 6. Encoder settings per project (priority 2, ~1 h)

- `data.render.encoder = { crf, preset, keyint, tune }`, each optional; fall back to global `settings.render`.
- Pass `keyint` (and `-tune grain` when set) to ffmpeg for both preview and final, so the preview shows what the final will look like.
- Expose in the effect catalog response (section 2).

## 7. Review notes (priority 2, ~1.5 h)

- `GET /api/projects/{pid}/review` and `POST /api/projects/{pid}/review` (append only).
- Entry: `{ at, source: "claude-in-chrome" | "rick", mode, preview_path, summary, findings: [{rank, title, measured, fix, status}], changes: [{path, from, to}], rejected: [{idea, reason}] }`.
- Show the entries on the project page under the preview.
- Included in the review prompt (section 1) so the next pass knows what was already tried or rejected.

## 8. Config history and one-click revert (priority 2, ~1 h)

- Every successful `PUT /config` stores the previous `animation/audio/scene/render` in `data.config_history` (last 10, with timestamp and a short diff).
- `POST /api/projects/{pid}/config/revert { "index": 0 }`.
- Makes apply mode safe without localStorage backups.

## 9. Licence evidence per asset (priority 3, ~1 h)

- `PATCH /api/assets/{aid}/license { commercial_ok, source, tool, evidence_text, evidence_url }` and re-run the evaluation.
- Example: strips made in ChatGPT get `tool: "ChatGPT"`, `commercial_ok: true`, evidence text.
- Assets derived from another asset (`license.derived_from_asset`) inherit the evidence unless overridden.

## 10. Motion candidates view (priority 3, ~1.5 h)

- Extend `mask-preview`: `GET /api/projects/{pid}/mask-preview?overlay=all` returns the approved image with every mask outlined and labelled with its effect id, plus a JSON sidecar of mask bounding boxes in frame fractions.
- The review uses this to see which regions have no motion (lamp, wreath, bed, door) and to propose new masks with exact coordinates.

---

## Order

1, 2, 3 first (about 7 h together): they make the copy-paste review work well. Then 8, 4, 7. Then 5 and 6. Then 9 and 10.

## Out of scope

- Claude approving, rendering finals, exporting, uploading or publishing. The prompt forbids it and the Studio should keep requiring a human click for those.
