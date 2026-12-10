# Implementation plan & status

Status legend: ✅ implemented and tested · 🟡 implemented, not verified live (needs credentials/hardware) ·
🔑 needs your credentials · 🖥️ limited by local hardware · ⛔ blocked by platform rules · 🔜 future.

Build environment used for development and tests: Linux container, 4-thread Xeon CPU, 15.7 GB RAM, **no GPU**,
FFmpeg with libx264 (NVENC/QSV listed by FFmpeg but **not functional** there, so they are correctly rejected).
Your own machine's assessment comes from **Settings → Scan this computer**.

## Phase 1: Foundation ✅
| Task | Status | Acceptance |
|---|---|---|
| Hardware detection + suitability classes (Win/macOS/Linux/WSL2) | ✅ | runs without GPU; encoders tested by real encode |
| FastAPI + SQLAlchemy + SQLite WAL + Alembic migrations | ✅ | `migrate()` on start |
| Persistent job queue + separate worker, heartbeat, crash recovery, cancel, retry | ✅ | `test_job_recovery_after_crash` |
| Workspace layout, hashing, path-traversal protection | ✅ | `test_secret_redaction_and_path_traversal` |
| Central brand/app settings (DB, editable) | ✅ | |
| Paid-provider blocking + budget reservation/duplicate protection | ✅ | `test_paid_provider_blocked_by_default`, `test_budget_enforcement_and_duplicates` |
| React/TS/Vite/Tailwind dashboard (10 sections, SSE job stream) | ✅ | `npm run build` passes |

## Phase 2: Research & concepts ✅ (live API 🔑)
| Task | Status |
|---|---|
| Seed keyword clusters (32 keywords) and 15 seed concepts with template briefs | ✅ |
| CSV imports (vidIQ/TubeBuddy/Trends/Studio search terms) with data-kind labels | ✅ |
| Weighted opportunity scoring, renormalized for missing inputs, confidence, evidence | ✅ |
| YouTube Data API research: cache, quota tracking, batching, backoff, retention purge | ✅ with mock transport · 🔑 live |
| Competitor metrics: lifetime vs measured views/day, views/sub, vs channel median, small-channel outperformers | ✅ |
| Ollama structured outputs + bounded retries + template fallback | 🟡 (no Ollama in build env; fallback tested) |

## Phase 3: First complete local production ✅
| Task | Status |
|---|---|
| Image import (license capture), crop/pad without stretching, procedural scene painter | ✅ |
| Procedural effects: rain, snow, embers, dust, bubbles, stars, fog/clouds, fire/candle/ambient glow, caustics, water shimmer / sway, window droplets | ✅ all loop-validated |
| Region masks: polygons, PNG, rect, invert, feather, preview overlay, click-to-draw UI | ✅ |
| Sound generators: white/pink/brown, hum, ventilation, wind, ocean, drone, rain, fire, rhythmic, thunder, underwater | ✅ |
| Mixer: per-layer gain/pan/EQ/variation, mute/solo, seeded, chunked, loudness targeting, limiter, fades | ✅ |
| Visual master + loop-boundary check + preview mux | ✅ |
| Long render: stream-copied master loop + streamed audio | ✅ 5 min test, 1 h and 8 h demo (see bottom) |
| Technical QA (codecs, duration, sync, loudness, peaks, silence, black/freeze) | ✅ |
| Thumbnails (3 variants, size previews), metadata (limits, no medical claims) | ✅ |

## Phase 4: Advanced local production (partial)
| Task | Status |
|---|---|
| ComfyUI image provider (documented /prompt, /history, /view) | 🟡 🖥️ |
| Licensed sound import with provenance + crossfaded loop layer | ✅ |
| Local upscaling (Real-ESRGAN) | 🔜 (OpenCV Lanczos used in fit) |
| Local AI video (Wan via ComfyUI) | 🔜 🖥️ needs ≥16 GB VRAM |
| Layered parallax effect | 🔜 (deliberately skipped: camera stays still) |
| Painted masks in UI / segmentation models | 🔜 (PNG import covers painted masks) |

## Phase 5: Creative & SEO ✅
Briefs, approvals with config hashes and downstream invalidation, thumbnails, metadata revisions, originality checks
(pHash, SHA-256), creative QA, production manifest.

## Phase 6: Publishing 🟡
| Task | Status |
|---|---|
| Manual upload package (MP4 hard link, thumbnail, texts, manifest, checklist) | ✅ |
| Mock publisher, duplicate-upload protection, audience confirmation gate | ✅ |
| OAuth (google-auth-oauthlib) + resumable upload + thumbnail + playlist + scheduling | 🟡 🔑 |

## Phase 7: Analytics & business (partial)
| Task | Status |
|---|---|
| Studio CSV import, manual snapshots, YPP progress, cost dashboard, forecast calculator | ✅ |
| YouTube Analytics API pull | 🔜 🔑 (scope + token flow ready in `scripts/youtube_auth.py analytics`) |
| Experiments: data model + API | ✅ (no dedicated UI yet 🔜) |
| LLM performance recommendations | 🔜 (needs real performance data first) |

## Phase 8: Hardening (ongoing)
21 automated tests pass. Known gaps: no auth on the API (it binds to localhost only), single-user design.

## Phase 9: Paid integrations ⛔ by design
OpenAI / Runway / ElevenLabs exist as interfaces only. Revisit only after the free workflow is validated.

## Known risks
- **YouTube "inauthentic/repetitive content" policy.** Procedural scenes must stay visibly distinct per video. Use the originality checks and keep the catalogue small and varied.
- **Procedural painter quality.** Fine for space skies, too weak for interiors. Cabins, libraries and gardens need ComfyUI (GPU) or imported art.
- **Synthetic fire, birds and streams** sound less real than recordings. Use licensed CC0 recordings for those layers.
- **CPU rendering speed.** About 5–6 fps for 1080p masters on 4 threads (a 60 s master takes ~6 min). Final assembly is fast.
- **API policies and limits** (quota costs, YPP thresholds, upload limits) change. They are marked "verify" in code and docs.

## Long-duration validation log
Run 2026-11-25, build container (4-thread Xeon CPU, no GPU, libx264), project "Sleeping Near Saturn", 1080p30,
60 s procedural master (stars + clouds + ambient glow), 4 synthesized audio layers:

| Duration | Render time | Size | Result |
|---|---|---|---|
| 60 s preview (incl. 1080p master) | 342 s | – | loop seamless (boundary ratio 0.96), −20.4 LUFS |
| 10 min | 47 s | 83 MB | technical + creative QA pass |
| **8 h** | **35.5 min (~13.5× realtime)** | **3.96 GB** | **QA pass**: duration 28800.07 s, A/V aligned, −20.4 LUFS, LRA 2.3, true peak −4.5 dBTP, no silence/black/frozen frames |

Memory stayed flat during the 8 h assembly (worker ≈170 MB RSS, FFmpeg ≈66 MB).

## Backlog: improvements from the first two productions (Saturn, Snowed-In Forest Retreat)

Prioritized after real use on a Windows laptop (i7-11370H, 4 cores, no dedicated GPU). Not started yet.

### High impact
1. ✅ **Done (quality round 1)** — **Faster preview builds** (~1 h). A 60 s 1080p master takes 25–30 min on the laptop. Render frames in parallel
   across all CPU cores (~3x), and add a "quick preview" (10 s at half resolution, ~1 min) to check effects before
   building the full 60 s master.
2. **Clean stop/restart** (~30 min). Ctrl+C needed twice (uvicorn waits for the dashboard's SSE connection),
   jobs got interrupted, a cancelled job resumed after restart (fixed in 75d133d). Add a Stop button in the app,
   a start script that shuts down cleanly, and a warning when stopping while a job runs.
3. **Windows CI** (~30 min). WinError 32 (file locks) only happens on Windows; run the test suite on a GitHub
   Actions Windows runner after every push.

### Medium impact
4. **Mask editor** (~1 h). Subtract shapes (e.g. sky minus planet), undo last point, drag points to move them.
5. **Forms instead of JSON** (~1 h) for common settings: made_for_kids, target loudness, brand fields.
6. **Comparable layer levels** (~30 min). Imported recordings are auto-leveled to -20 LUFS (646d03b); synthetic
   layers are not, so the same gain_db means different loudness per generator type.
7. **Exact loudness after limiting** (~15 min). The true-peak limiter takes ~1.5 dB off on peaky material
   (-24.1 instead of -23 LUFS); compensate in the master-gain calculation.

### Smaller
8. **Scene presets from experience**: fireplace = imported recording + no synthetic fire/air layer; space with a
   planet in the window = stars count 0 (new stars land on the planet) and no space_clouds.
9. **Mock upload button**: label "Test mode: nothing is uploaded" or hide it until YouTube OAuth is connected.
10. **Weekly competitor snapshots** so "measured recent views/day" fills in instead of lifetime averages only.


## Quality round 1 (done)
- Parallel master rendering (ProcessPoolExecutor, bounded in-flight frames, worker start-up errors surfaced):
  bit-identical to serial; 2.2x faster at 1080p with 3 workers on the 4-core build machine.
- Quick check: 10 s at half resolution, no state change.
- Output resolution per project (1080p / 1440p default for new projects / 4K); changing it after a preview was
  built requires a rebuild before approval or rendering.
- "Upscale to 4K": Real-ESRGAN ncnn (if installed in tools/) or Lanczos fallback; result is a new candidate
  image with provenance (upscaled_from, method).
- Coarse anti-banding grain per project (default 0.002 for new projects; measured file-size impact in
  docs/PRODUCTION_GUIDE.md) and per-resolution peak-bitrate caps on masters.
- Next (round 2): light that follows the fire clip, particle depth layers, clip/sound library, multi-recording
  shuffle, 2–5 min visual loops. Round 3: hiss/rumble/repetition audio checks, banding/motion visual checks,
  review screen.


## Automatic preview QA, phase 1 (done)
qa_auto runs after every build_preview on pre-encode frames: loop seam per effect region, visibility per effect,
containment, plume attachment/fade, real shimmer displacement, window_lights count, static areas, mask shape
counts, brightness pumping; audio adds stereo balance, layer roles (bed/texture/accent) and accent event
detection. Results in data.qa_auto with zoom crops; approve_preview is blocked on blocking failures.
Next: phase 2 (scene block: shared wind direction/strength, light sync groups, mask roles, scene-logic rules)
and phase 3 (quick check before build + bounded auto-fix loop). Gust sync between audio and visuals: decide
between sharing direction/strength only, or also a longer (e.g. 5 min) visual loop.
