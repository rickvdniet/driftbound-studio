import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np
import pytest

from app.db import session
from app.models import Job, Keyword, Project
from app.services import budget, settings_store
from app.services import state_machine as sm


# ---------------------------------------------------------------- budget / paid providers

def test_paid_provider_blocked_by_default():
    from app.providers.registry import RunwayProvider
    with session() as db:
        with pytest.raises(budget.PaidProviderBlocked, match="disabled"):
            RunwayProvider().submit(db, {}, project_id=None, request_key="k1", user_approved=True)


def test_budget_enforcement_and_duplicates():
    with session() as db:
        settings_store.put(db, "budget", {"paid_api_enabled": True, "allowed_paid_providers": ["openai"],
                                          "monthly_api_budget_eur": 1.0, "per_project_api_budget_eur": 1.0})
        kw = dict(provider="openai", model="m", project_id="p", user_approved=True)
        with pytest.raises(budget.PaidProviderBlocked, match="approval"):
            budget.reserve(db, **{**kw, "user_approved": False}, estimated_eur=0.1, request_key="a")
        with pytest.raises(budget.PaidProviderBlocked, match="unknown"):
            budget.reserve(db, **kw, estimated_eur=None, request_key="a")
        e = budget.reserve(db, **kw, estimated_eur=0.6, request_key="a")
        with pytest.raises(budget.PaidProviderBlocked, match="duplicate"):
            budget.reserve(db, **kw, estimated_eur=0.1, request_key="a")
        with pytest.raises(budget.PaidProviderBlocked, match="budget"):
            budget.reserve(db, **kw, estimated_eur=0.6, request_key="b")
        budget.release(db, e)
        db.rollback()
        settings_store.put(db, "budget", {"paid_api_enabled": False, "allowed_paid_providers": []})


def test_enabling_paid_requires_explicit_confirmation(client):
    r = client.put("/api/settings/budget", json={"paid_api_enabled": True})
    assert r.status_code == 400


# ---------------------------------------------------------------- state machine

def test_state_machine_gates():
    with session() as db:
        p = Project(id="sm-test", name="x", state="IMAGE_REVIEW", data={})
        db.add(p)
        db.flush()
        with pytest.raises(sm.TransitionError):
            sm.transition(db, p, "IMAGE_APPROVED", actor="system")  # human-only
        sm.transition(db, p, "IMAGE_APPROVED", actor="user")
        sm.approve(db, p, "image", "approved", None, "1")
        sm.approve(db, p, "preview", "approved", None, "h")
        p.state = "PREVIEW_APPROVED"
        sm.invalidate_from(db, p, "preview", "config changed")
        assert sm.valid_approval(db, p, "preview") is None
        assert sm.valid_approval(db, p, "image") is not None
        assert p.state == "IMAGE_APPROVED"


def test_job_recovery_after_crash():
    from app.workers.queue import enqueue, recover_stale
    with session() as db:
        j = enqueue(db, "noop", None)
        j.status, j.attempts, j.heartbeat_at = "running", 1, datetime.now(timezone.utc) - timedelta(minutes=10)
        jid = j.id
    assert recover_stale() >= 1
    with session() as db:
        assert db.get(Job, jid).status == "queued"
        db.get(Job, jid).status = "cancelled"
    with session() as db:
        j = enqueue(db, "noop", None)
        j.status, j.attempts, j.cancel_requested = "running", 1, True
        j.heartbeat_at = datetime.now(timezone.utc) - timedelta(minutes=10)
        jid = j.id
    recover_stale()
    with session() as db:
        assert db.get(Job, jid).status == "cancelled"  # a cancelled job is not resumed after a restart


# ---------------------------------------------------------------- research

def test_scoring_reweights_missing_inputs_and_never_invents():
    from app.research.scoring import score
    k = Keyword(keyword="x", cluster="sleep")
    w = {"demand": .25, "competition": .2, "small_channel": .15, "evergreen": .15, "differentiation": .15, "feasibility": .1}
    r = score(k, w)
    assert set(r["breakdown"]) == {"evergreen"} and "demand" in r["missing"] and r["confidence"] < 0.1
    k.est_monthly_volume, k.volume_kind, k.volume_source = 50_000, "third_party_estimate", "vidiq"
    r2 = score(k, w)
    assert r2["breakdown"]["demand"]["kind"] == "third_party_estimate" and r2["confidence"] > r["confidence"]


def test_keyword_csv_relative_interest(client):
    csv = "Query,Interest\nlibrary ambience,63\n"
    client.post("/api/keywords/import", files={"file": ("t.csv", csv)}, data={"source": "google_trends_youtube", "kind": "relative_interest"})
    k = next(k for k in client.get("/api/keywords").json() if k["keyword"] == "library ambience")
    assert k["trend_interest"] == 63 and k["est_monthly_volume"] is None  # relative interest is never a volume


def test_youtube_research_cache_quota_and_competitors():
    from app.providers.keyword_research.youtube_data_api import YouTubeResearch, units_today
    from app.research import service
    now = datetime.now(timezone.utc)
    calls = []

    def handler(req: httpx.Request):
        calls.append(req.url.path)
        if req.url.path.endswith("/search"):
            return httpx.Response(200, json={"items": [{"id": {"videoId": "v1"}}, {"id": {"videoId": "v2"}}]})
        if req.url.path.endswith("/videos"):
            mk = lambda i, ch, views, days: {"id": i, "snippet": {"channelId": ch, "title": f"t{i}", "publishedAt": (now - timedelta(days=days)).isoformat().replace("+00:00", "Z")},
                                             "statistics": {"viewCount": str(views)}, "contentDetails": {"duration": "PT8H"}}
            return httpx.Response(200, json={"items": [mk("v1", "c1", 500_000, 100), mk("v2", "c2", 10_000, 50)]})
        return httpx.Response(200, json={"items": [
            {"id": "c1", "snippet": {"title": "Small"}, "statistics": {"subscriberCount": "20000", "viewCount": "1", "videoCount": "3"}},
            {"id": "c2", "snippet": {"title": "Hidden"}, "statistics": {"hiddenSubscriberCount": True, "viewCount": "1", "videoCount": "3"}}]})

    with session() as db:
        yt = YouTubeResearch(db, "dummy", daily_limit=1000, transport=httpx.MockTransport(handler))
        ids = yt.search_videos("rain sounds for sleeping")
        yt.search_videos("rain sounds for sleeping")  # cached
        vids, chans = yt.videos(ids), yt.channels(["c1", "c2"])
        assert calls.count("/youtube/v3/search") == 1 and units_today(db) == 102
        service.ingest_api_items(db, "rain sounds for sleeping", "sleep", vids, chans)
        k = db.query(Keyword).filter_by(keyword="rain sounds for sleeping").one()
        service.update_keyword_from_competitors(db, k)
        rows = {r["video_id"]: r for r in service.video_table(db, "rain sounds for sleeping")}
        assert rows["v1"]["views_per_subscriber"] == 25.0 and rows["v1"]["outperformer"] and rows["v1"]["small_channel"]
        assert rows["v2"]["subscribers"] is None  # hidden count respected
        assert rows["v1"]["measured_recent_views_per_day"] is None  # one snapshot: no measured growth claimed
        assert k.small_channel_success == 0.5 and k.opportunity_score is not None


# ---------------------------------------------------------------- audio

def test_audio_determinism_and_chunking():
    from app.media.mixing.mixer import stream
    cfg = {"seed": 3, "layers": [{"id": "r", "type": "rain"}, {"id": "o", "type": "ocean"}, {"id": "t", "type": "rhythm"}]}
    a = np.concatenate(list(stream(cfg, 5)))
    b = np.concatenate(list(stream(cfg, 12)))[: len(a)]
    # identical except the fade-out region of the shorter render
    assert np.allclose(a[:48000 * 1], b[:48000 * 1])
    assert a.shape == (5 * 48000, 2) and np.isfinite(a).all()


def test_mute_solo_and_limiter():
    from app.media.mixing.mixer import safety_limit, stream
    cfg = {"seed": 1, "layers": [{"id": "a", "type": "hum"}, {"id": "b", "type": "wind", "mute": True}]}
    only = np.concatenate(list(stream(cfg, 2)))
    cfg2 = {"seed": 1, "layers": [{"id": "a", "type": "hum", "solo": True}, {"id": "b", "type": "wind"}]}
    assert np.allclose(only, np.concatenate(list(stream(cfg2, 2))))
    x = np.linspace(-3, 3, 1000)[:, None]
    assert np.abs(safety_limit(x, -2)).max() <= 10 ** (-2 / 20) + 1e-6


def test_loop_layer_crossfade(ws):
    from scipy.io import wavfile
    from app.media.mixing.mixer import FileLoopLayer
    p = ws / "tone.wav"
    t = np.arange(48000 * 3) / 48000
    wavfile.write(p, 48000, np.stack([np.sin(2 * np.pi * 220 * t)] * 2, 1).astype(np.float32) * 0.5)
    layer = FileLoopLayer(sr=48000, seed=1, path=str(p), crossfade_s=0.5)
    y = np.concatenate([layer.render(48000) for _ in range(8)])
    assert np.abs(np.diff(y[:, 0])).max() < 0.1  # no clicks at loop points


# ---------------------------------------------------------------- animation, masks, rendering

def test_masks_polygon_invert_feather():
    from app.media.animation.masks import build_mask
    m = build_mask({"polygons": [[[0, 0], [0.5, 0], [0.5, 1], [0, 1]]], "feather": 0.02}, 200, 100)
    assert m[50, 10] > 0.99 and m[50, 190] < 0.01 and 0.1 < m[50, 100] < 0.9
    assert build_mask({"rect": [0, 0, 1, 0.5], "invert": True, "feather": 0}, 10, 10)[9, 5] == 1


def test_every_effect_loops_seamlessly(ws):
    import cv2
    from app.media.animation.effects import EFFECTS
    from app.media.rendering.render import loop_check
    img = ws / "base.png"
    cv2.imwrite(str(img), (np.random.default_rng(1).uniform(0, 255, (90, 160, 3))).astype(np.uint8))
    for t in EFFECTS:
        if t in ("video_overlay", "smoke", "steam"):  # need a clip / a source point; covered by their own tests
            continue
        params = {"kind": "rain", "speed": [300, 600]} if t == "particles" else {}
        if t == "pan_layer":
            params = {"path": _pan_strip(ws), "tiles_per_loop": 2, "direction": 1}
        anim = {"effects": [{"type": t, "params": params}]}
        if t == "lightning":  # flashes come from a scene event schedule; one sits right before the loop end
            anim["_scene"] = {"loop_seconds": 4, "events": {"lightning": {"per_loop": 2, "seed": 3, "margin_s": 0.2,
                                                                          "tail_s": 0.1, "delay_s": 0}}}
        r = loop_check(None, img, anim, 160, 90, 12, 4, ws)
        assert r["seamless"], (t, r)


def test_render_master_and_long_assembly(ws):
    """Extended rendering check: stream-copied visual loop + streamed audio, duration/sync validated (5 min)."""
    import cv2
    from app.media.rendering import ffmpeg as ff
    from app.media.rendering.render import render_final, render_master
    img = ws / "base2.png"
    cv2.imwrite(str(img), np.full((180, 320, 3), 60, np.uint8))
    master = ws / "m.mp4"
    render_master(img, {"effects": [{"type": "particles", "params": {"kind": "snow", "count": 50}}]}, master,
                  w=320, h=180, fps=24, loop_s=4, workspace=ws)
    out = ws / "long.mp4"
    render_final(master, {"seed": 1, "layers": [{"id": "w", "type": "wind"}]}, 300, out)
    info = ff.probe(out)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = next(s for s in info["streams"] if s["codec_type"] == "audio")
    assert abs(float(info["format"]["duration"]) - 300) < 0.5
    assert abs(float(v["duration"]) - float(a["duration"])) < 0.5
    assert int(v["nb_frames"]) in range(300 * 24 - 2, 300 * 24 + 3)  # monotonic, complete timestamps


# ---------------------------------------------------------------- metadata, licensing, security, analytics

def test_metadata_limits_and_medical_claims():
    from app.publishing.metadata import Metadata, fit_tags, validate
    m = Metadata(primary_keyword="k", title_candidates=["a"], title="x" * 101, description="This cures insomnia <b>", tags=[])
    errs = " ".join(validate(m))
    assert "1–100" in errs and "<" in errs and "medical" in errs
    assert sum(len(t) for t in fit_tags([f"tag number {i}" for i in range(100)])) <= 500


def test_license_evaluation():
    from app.licensing.licenses import evaluate
    assert not evaluate({})["ok"]
    assert not evaluate({"name": "CC-BY-NC-4.0", "creator": "x"})["ok"]
    assert not evaluate({"name": "CC-BY-4.0"})["ok"]  # attribution needs creator
    ok = evaluate({"name": "CC-BY-4.0", "creator": "Jane", "title": "Rain", "source_url": "https://freesound.org/s/1"})
    assert ok["ok"] and "Jane" in ok["attribution_text"]
    assert evaluate({"name": "CC0-1.0"})["ok"]


def test_secret_redaction_and_path_traversal(client):
    from app.logging_setup import redact
    assert "abc123secret" not in redact("GET /x?key=abc123secret&q=1")
    for path in ("/api/files/..%2F..%2F..%2F..%2Fetc%2Fpasswd", "/api/files/%2Fetc%2Fpasswd"):
        r = client.get(path)
        assert r.status_code in (403, 404) and "root:" not in r.text, path
    assert client.get("/api/settings").text.find("youtube_api_key") == -1  # credentials never sent to frontend


def test_forecast_handles_zero_costs():
    from app.analytics.business import forecast
    f = forecast({"monthly_operating_cost_eur": 0, "production_cost_per_video_eur": 0, "months": 6, "monetization_month": 3})
    assert f["base"]["break_even_monthly_views"] == 0 and f["base"]["payback_month"] == "no costs to recover"
    assert f["base"]["rows"][0]["revenue_eur"] == 0  # no ad revenue before monetization


def test_studio_csv_import_and_no_mock_analytics(client):
    assert client.get("/api/analytics").json()["ypp"]["tiers"]["full_ads"]["subscribers"]["current"] is None
    csv = "Content,Video title,Views,Watch time (hours),Subscribers\nTotal,,100,20,3\nabc123,Saturn,100,20,3\n"
    r = client.post("/api/analytics/import", files={"file": ("s.csv", csv)}, data={"period_start": "2026-11-01", "period_end": "2026-11-24"})
    assert r.json()["rows"] == 2


def test_hardware_detection_runs():
    from app.hardware.detect import detect
    info = detect(test_encoders=False)
    assert info["cpu_threads"] >= 1 and "assessment" in info and info["assessment"]["procedural_animation"]["level"]


def test_video_overlay_loops_seamlessly_and_imports(client, ws):
    """Real-footage overlay: decoded, placed in the mask box, looped seamlessly; import adds asset + effect."""
    import cv2
    from app.media.rendering import ffmpeg as ff
    from app.media.rendering.render import loop_check
    clip = ws / "fire_clip.mp4"
    ff.run(["-y", "-f", "lavfi", "-i", "cellauto=s=160x120:rate=12,format=yuv420p", "-t", "7", "-c:v", "libx264", str(clip)])
    img = ws / "base3.png"
    cv2.imwrite(str(img), np.full((90, 160, 3), 40, np.uint8))
    anim = {"effects": [{"type": "video_overlay", "mask": {"rect": [0.1, 0.4, 0.5, 0.9], "feather": 0.01},
                         "params": {"path": "fire_clip.mp4", "crossfade_s": 1.0}}]}
    r = loop_check(None, img, anim, 160, 90, 12, 4, ws)
    assert r["seamless"], r
    # import endpoint
    c = next(x for x in client.get("/api/concepts").json() if x["name"] == "Underwater Sanctuary")
    client.post(f"/api/concepts/{c['id']}/status", json={"status": "approved"})
    pid = client.post(f"/api/concepts/{c['id']}/to-project").json()["id"]
    lic = json.dumps({"name": "pexels-license", "creator": "Someone", "source_url": "https://www.pexels.com/video/1/"})
    res = client.post(f"/api/projects/{pid}/video/import", files={"file": ("fire.mp4", clip.read_bytes())},
                      data={"license": lic, "mask": "flames"})
    assert res.status_code == 200, res.text
    assert res.json()["evaluation"]["ok"]
    fx = client.get(f"/api/projects/{pid}").json()["data"]["animation"]["effects"]
    assert fx[-1]["type"] == "video_overlay" and fx[-1]["mask"] == "flames"


def test_imported_recording_is_auto_leveled(ws):
    """A very quiet recording (sparse crackles) is brought to the reference level before its gain applies."""
    from scipy.io import wavfile
    from app.media.mixing.mixer import REFERENCE_LUFS
    from app.media.rendering import ffmpeg as ff
    rng = np.random.default_rng(3)
    sr, n = 48000, 48000 * 30
    x = rng.standard_normal(n) * 0.0005  # quiet noise floor
    for s in rng.integers(0, n - 300, 400):  # sparse crackles
        x[s:s + 200] += rng.standard_normal(200) * np.exp(-np.arange(200) / 30) * 0.05
    p = ws / "quiet_fire.wav"
    wavfile.write(p, sr, np.stack([x, x], 1).astype(np.float32))
    raw = ff.loudness(p)["integrated_lufs"]
    from app.media.mixing.mixer import stream
    cfg = {"seed": 1, "fade_in_s": 0, "fade_out_s": 0,
           "layers": [{"id": "rec", "type": "file", "gain_db": 0, "variation_db": 0, "params": {"path": str(p)}}]}
    out = ws / "lev.wav"
    wavfile.write(out, sr, np.concatenate(list(stream(cfg, 20, sr))))
    lev = ff.loudness(out)["integrated_lufs"]
    assert raw < REFERENCE_LUFS - 10 and abs(lev - REFERENCE_LUFS) < 3, (raw, lev)


def test_true_peak_limiter_handles_pops_without_clipping(ws):
    """Loud pops are turned down smoothly: true peak under the ceiling, no flat-topped (clipped) samples,
    same length, and the result does not depend on chunking."""
    from scipy.io import wavfile
    from app.media.mixing.mixer import limited
    from app.media.rendering import ffmpeg as ff
    rng = np.random.default_rng(5)
    sr, n = 48000, 48000 * 6
    x = rng.standard_normal((n, 2)) * 0.02
    for s in rng.integers(0, n - 500, 40):
        x[s:s + 400] += (rng.standard_normal((400, 1)) * np.exp(-np.arange(400) / 40)[:, None]) * 3.0  # pops far over 0 dBFS
    chunks = [x[i:i + sr] for i in range(0, n, sr)]
    y = np.concatenate(list(limited(chunks, -2.5, sr)))
    y2 = np.concatenate(list(limited([x[i:i + 7000] for i in range(0, n, 7000)], -2.5, sr)))
    assert y.shape == x.shape
    assert np.allclose(y, y2, atol=1e-6)  # chunk-size independent
    p = ws / "lim.wav"
    wavfile.write(p, sr, y.astype(np.float32))
    tp = ff.loudness(p)["true_peak_db"]
    assert tp <= -2.0, tp
    c = 10 ** (-2.5 / 20)
    flat = np.sum(np.isclose(np.abs(y), c, atol=1e-4))
    assert flat < 20, flat  # not cut flat at the ceiling


def test_audio_check_flags_drowned_main_and_short_recording(ws):
    """A background noise louder than the main recording is an error; a short recording is a warning;
    a clean, well-leveled mix with a long recording is 'ready'."""
    from scipy.io import wavfile
    from app.quality.audio_check import check
    sr = 48000
    t = np.arange(sr * 20) / sr
    rng = np.random.default_rng(1)
    def w(name, x):
        p = ws / name
        wavfile.write(p, sr, np.stack([x, x], 1).astype(np.float32))
        return p
    main = 0.08 * np.sin(2 * np.pi * 300 * t) * (1 + 0.1 * rng.standard_normal(len(t)))
    loud_bg = 0.2 * rng.standard_normal(len(t))
    mix = w("mixA.wav", main + loud_bg)
    prof = {"target_lufs": -20.0, "true_peak_db": -2.0}
    r = check(mix, [({"id": "rec", "type": "file"}, w("s1.wav", main), 1.0),
                    ({"id": "air", "type": "noise"}, w("s2.wav", loud_bg), 1.0)], prof, {"rec": 120}, fade_in_s=0)
    assert r["verdict"] == "fix"
    assert any("LOUDER" in (i["detail"] or "") for i in r["items"])
    assert any(i["level"] == "warn" and "rec" in i["check"] for i in r["items"])
    assert next(l for l in r["layers"] if l["id"] == "rec").get("main")


def test_overlay_missing_mask_and_failed_rebuild_state(client, ws):
    """A footage overlay pointing at an undrawn mask fails with a clear message (not a full-frame clip),
    and a failed rebuild returns to PREVIEW_READY when the earlier preview still matches the config."""
    from app.workers.queue import claim_next
    from app.workers.worker import run_one
    from app.media.rendering import ffmpeg as ff
    from app.models import Job, Project
    c = next(x for x in client.get("/api/concepts").json() if x["name"] == "Desert Observatory")
    client.post(f"/api/concepts/{c['id']}/status", json={"status": "approved"})
    pid = client.post(f"/api/concepts/{c['id']}/to-project").json()["id"]
    client.put(f"/api/projects/{pid}/config", json={"render": {"width": 320, "height": 180, "loop_seconds": 4, "fps": 12}})
    client.post(f"/api/projects/{pid}/images/generate", json={"provider": "procedural", "count": 1})
    run_one(claim_next())
    img = next(a for a in client.get(f"/api/projects/{pid}").json()["assets"] if a["kind"] == "image")
    client.post(f"/api/projects/{pid}/images/{img['id']}/approve")
    client.post(f"/api/projects/{pid}/preview", json={"seconds": 5})
    assert run_one(claim_next()) == "done"
    assert client.get(f"/api/projects/{pid}").json()["state"] == "PREVIEW_READY"
    # simulate a rebuild that fails without config change -> back to PREVIEW_READY with a clear error
    clip = ws / "c2.mp4"
    ff.run(["-y", "-f", "lavfi", "-i", "cellauto=s=160x120:rate=12,format=yuv420p", "-t", "6", "-c:v", "libx264", str(clip)])
    with session() as db:
        p = db.get(Project, pid)
        anim = dict(p.data["animation"])
        anim["effects"] = anim["effects"] + [{"type": "video_overlay", "mask": "flames", "params": {"path": "c2.mp4"}}]
        p.data = {**p.data, "animation": anim}
    client.post(f"/api/projects/{pid}/preview", json={"parts": ["visual"], "seconds": 5})
    jid = claim_next()
    assert run_one(jid) == "failed"
    with session() as db:
        assert "isn't drawn in this project" in db.get(Job, jid).error
    proj = client.get(f"/api/projects/{pid}").json()
    assert "isn't drawn" in proj["data"]["last_error"]["error"]
    assert proj["state"] == "IMAGE_APPROVED"  # config changed (overlay added), so the old preview is stale


def test_failed_rebuild_without_config_change_keeps_preview(client, monkeypatch):
    from app.services import pipeline
    from app.workers.queue import claim_next
    from app.workers.worker import run_one
    pid = next(p["id"] for p in client.get("/api/projects").json() if p["name"] == "Desert Observatory")
    assert client.get(f"/api/projects/{pid}").json()["state"] == "IMAGE_APPROVED"
    # bring it back to a valid preview first (remove the overlay from the previous test)
    p = client.get(f"/api/projects/{pid}").json()
    anim = dict(p["data"]["animation"])
    anim["effects"] = [e for e in anim["effects"] if e["type"] != "video_overlay"]
    client.put(f"/api/projects/{pid}/config", json={"animation": anim})
    client.post(f"/api/projects/{pid}/preview", json={"seconds": 5})
    assert run_one(claim_next()) == "done"

    def boom(*a, **k):
        raise MemoryError("Unable to allocate 13.9 GiB")
    monkeypatch.setattr(pipeline.rnd, "render_master", boom)
    client.post(f"/api/projects/{pid}/preview", json={"parts": ["visual"], "seconds": 5})
    assert run_one(claim_next()) == "failed"
    proj = client.get(f"/api/projects/{pid}").json()
    assert proj["state"] == "PREVIEW_READY"
    assert proj["data"]["last_error"]["error"].startswith("Not enough memory (RAM)")


# ---------------------------------------------------------------- quality round 1

def test_parallel_render_equals_serial_with_grain_and_loops(ws):
    import cv2
    from app.media.rendering.render import frame_iter, iter_frames_parallel, loop_check
    img = ws / "q1.png"
    cv2.imwrite(str(img), (np.random.default_rng(4).uniform(0, 255, (180, 320, 3))).astype(np.uint8))
    anim = {"grain": 0.008, "effects": [{"type": "particles", "params": {"kind": "snow", "count": 80}},
                                        {"type": "glow", "params": {"kind": "fire"}}]}
    a = np.stack(list(frame_iter(img, anim, 320, 180, 12, 3, ws)))
    b = np.stack(list(iter_frames_parallel(img, anim, 320, 180, 12, 3, ws, workers=2, batch=5)))
    assert np.array_equal(a, b)
    assert loop_check(None, img, anim, 320, 180, 12, 3, ws)["seamless"]
    # grain is reproducible and actually present
    c = np.stack(list(frame_iter(img, {**anim, "grain": 0.0}, 320, 180, 12, 3, ws)))
    assert np.array_equal(a, np.stack(list(frame_iter(img, anim, 320, 180, 12, 3, ws))))
    assert 0.3 < np.abs(a.astype(int) - c).mean() < 4


def test_bitrate_caps_by_resolution():
    from app.media.rendering.ffmpeg import video_encoder_args
    args = video_encoder_args("libx264", 18, "medium", 30, 2160)
    assert args[args.index("-maxrate") + 1] == "20000k"
    args = video_encoder_args("libx264", 18, "medium", 30, 1440)
    assert args[args.index("-maxrate") + 1] == "12000k"


def test_upscale_fallback_and_realesrgan_command(ws, tmp_path):
    import cv2
    import stat
    from app.config.settings import get_settings
    from app.media import upscale
    src = ws / "small.png"
    cv2.imwrite(str(src), (np.random.default_rng(6).uniform(0, 255, (90, 160, 3))).astype(np.uint8))
    info = upscale.upscale(src, ws / "big.png", 640)
    assert cv2.imread(str(ws / "big.png")).shape[:2] == (360, 640) and info["method"].startswith("lanczos")
    # fake Real-ESRGAN binary: verifies the command line and produces a 4x image
    fake = tmp_path / "realesrgan-ncnn-vulkan"
    fake.write_text("#!" + __import__("sys").executable + "\n"
                    "import sys, cv2\na = sys.argv\ni, o = a[a.index('-i') + 1], a[a.index('-o') + 1]\n"
                    "assert a[a.index('-n') + 1] == 'realesrgan-x4plus' and a[a.index('-s') + 1] == '4'\n"
                    "im = cv2.imread(i); cv2.imwrite(o, cv2.resize(im, (im.shape[1] * 4, im.shape[0] * 4)))\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    s = get_settings()
    old = s.realesrgan
    s.realesrgan = str(fake)
    try:
        info = upscale.upscale(src, ws / "big2.png", 480)
    finally:
        s.realesrgan = old
    assert info["method"].startswith("realesrgan-x4plus") and cv2.imread(str(ws / "big2.png")).shape[:2] == (270, 480)


def test_quick_preview_upscale_job_and_resolution_guard(client):
    from app.workers.queue import claim_next
    from app.workers.worker import run_one
    pid = next(p["id"] for p in client.get("/api/projects").json() if p["name"] == "Desert Observatory")
    proj = client.get(f"/api/projects/{pid}").json()
    state_before = proj["state"]
    assert client.post(f"/api/projects/{pid}/quick-preview").status_code == 200
    assert run_one(claim_next()) == "done"
    proj = client.get(f"/api/projects/{pid}").json()
    q = [a for a in proj["assets"] if a["kind"] == "quick_preview"]
    assert len(q) == 1 and q[0]["duration_s"] == 10 and proj["state"] == state_before
    # "Check now": the visual checks on the current settings, without a build; state, approvals and files stay
    hash_before, approvals = proj["data"].get("preview_hash"), len(proj["approvals"])
    assert client.post(f"/api/projects/{pid}/qa-check").status_code == 200
    assert run_one(claim_next()) == "done"
    proj = client.get(f"/api/projects/{pid}").json()
    chk = proj["data"]["qa_check"]
    assert proj["qa_check_current"] and any(i["check"].startswith("Seamless loop") or i["group"] == "visibility" for i in chk["items"])
    assert proj["state"] == state_before and proj["data"].get("preview_hash") == hash_before and len(proj["approvals"]) == approvals
    assert not [a for a in proj["assets"] if a["kind"] in ("preview", "visual_master")] or state_before != "IMAGE_APPROVED"
    # upscale job creates a new candidate with provenance
    img = next(a for a in proj["assets"] if a["kind"] == "image" and a["role"] == "approved")
    client.post(f"/api/projects/{pid}/images/{img['id']}/upscale", json={"target_width": 3840})
    assert run_one(claim_next()) == "done"
    up = [a for a in client.get(f"/api/projects/{pid}").json()["assets"] if (a["meta"] or {}).get("upscaled_from") == img["id"]]
    assert up and up[0]["width"] == 3840 and up[0]["role"] == "candidate"
    # changing the resolution after a preview was built blocks approval until rebuilt
    if proj["state"] == "PREVIEW_READY":
        client.put(f"/api/projects/{pid}/config", json={"render": {"width": 384, "height": 216}})
        r = client.post(f"/api/projects/{pid}/preview/approve")
        assert r.status_code == 400 and "Resolution" in r.text


def test_video_overlay_native_loop_uses_whole_clip(ws):
    """crossfade_s 0 + a clip as long as the loop: every loop frame comes straight from the clip (no stitch,
    no 30 s cap). Previously a 60 s overlay was cut to its first 30 s and crossfaded."""
    import cv2
    from app.media.rendering import ffmpeg as ff
    from app.media.rendering.render import frame_iter
    clip = ws / "native.mp4"
    # 40 s at 6 fps = 240 frames; each frame's brightness encodes its index (ramp 0..239)
    ff.run(["-y", "-f", "lavfi", "-i", "color=c=black:s=64x36:r=6:d=40", "-vf",
            "geq=lum='N':cb=128:cr=128,format=yuv420p", "-c:v", "libx264", "-qp", "0", str(clip)])
    img = ws / "black.png"
    cv2.imwrite(str(img), np.zeros((36, 64, 3), np.uint8))
    anim = {"effects": [{"type": "video_overlay", "mask": {"rect": [0, 0, 1, 1], "feather": 0},
                         "params": {"path": "native.mp4", "crossfade_s": 0, "black_point": 0, "suppress": 0}}]}
    T = 240  # loop of 40 s at 6 fps
    fr = list(frame_iter(img, anim, 64, 36, 6, 40, ws, frames=[0, 120, 200, 239]))
    lum = [int(f[18, 32].mean()) for f in fr]
    exp = [min(255, max(0, round((n - 16) * 255 / 219))) for n in (0, 120, 200, 239)]  # limited -> full range
    assert all(abs(a - b) <= 3 for a, b in zip(lum, exp)), (lum, exp)  # frame i comes from clip frame i: no 30 s cut, no stitch


def test_smoke_and_steam_are_anchored_and_seamless(ws):
    import cv2
    from app.media.animation.effects import Smoke, Steam
    from app.media.rendering.render import loop_check
    W, H, fps, T = 320, 180, 12, 48
    img = ws / "night.png"
    cv2.imwrite(str(img), np.full((H, W, 3), 20, np.uint8))
    for t, src in (("smoke", [0.3, 0.6]), ("steam", [0.6, 0.7])):
        r = loop_check(None, img, {"effects": [{"type": t, "params": {"source": src}}]}, W, H, fps, T / fps, ws)
        assert r["seamless"], (t, r)
    e = Smoke(W, H, T, fps, {"source": [0.3, 0.6]}, np.ones((H, W), np.float32), 3, np.zeros((H, W, 3), np.float32))
    x0, y0, _, _ = e.roi
    cy, cx = int(0.6 * H) - y0, int(0.3 * W) - x0
    near_cap = [e.density(f)[cy - 4:cy - 1, cx - 2:cx + 3].max() for f in range(T)]
    assert min(near_cap) > 0.15  # never detaches from the source
    assert e.density(T // 3)[0:2, :].max() < 0.01  # faded out at its height
    with __import__("pytest").raises(ValueError, match="source"):
        Steam(W, H, T, fps, {}, np.ones((H, W), np.float32), 1, np.zeros((H, W, 3), np.float32))


def test_window_lights_staggered_irregular_and_seamless():
    from app.media.animation.effects import WindowLights
    from app.media.animation.masks import build_mask
    W, H, fps, T = 640, 360, 10, 600
    polys = [[[0.05 + 0.07 * i, 0.4], [0.08 + 0.07 * i, 0.4], [0.08 + 0.07 * i, 0.45], [0.05 + 0.07 * i, 0.45]]
             for i in range(13)]
    e = WindowLights(W, H, T, fps, {}, build_mask({"polygons": polys, "feather": 0.002}, W, H), 5,
                     np.zeros((H, W, 3), np.float32))
    assert e.n == 13
    L = np.stack([e.levels(f) for f in range(T)])
    assert (L > 0.8).sum(axis=1).max() <= 13 // 2  # never (nearly) all at once
    starts = np.sort([s for ev in e.events for s, _ in ev])
    gaps = np.diff(starts)
    assert gaps.std() > 0.2  # no fixed rhythm
    assert np.abs(L[-1] - L[0]).max() <= np.abs(np.diff(L, axis=0)).max() + 1e-6  # seamless loop
    # rise ~3 s: from first light to full brightness of one event
    i = int(np.argmax(L.max(axis=0)))
    col = L[:, i]
    on = np.nonzero(col > 0.02)[0]
    assert len(on) > 0


# ---------------------------------------------------------------- automatic preview QA (phase 1)

def _qa_scene(ws, name="qa_base.png"):
    import cv2
    img = ws / name
    rng = np.random.default_rng(9)
    im = (cv2.GaussianBlur(rng.uniform(0, 255, (360, 640, 3)).astype(np.float32), (0, 0), 3) * 0.5 + 30)
    cv2.imwrite(str(img), im.clip(0, 255).astype(np.uint8))
    return img


def _qa(ws, effects, masks=None, tmpname="qa"):
    from app.quality import qa_auto
    anim = {"effects": effects, "masks": masks or {}}
    render = {"width": 640, "height": 360, "fps": 10, "loop_seconds": 6}
    polys = {k: len(v.get("polygons", [])) for k, v in (masks or {}).items()}
    return qa_auto.run(_qa_scene(ws), anim, render, ws, ws / tmpname, polys)


def _find(res, prefix):
    return [i for i in res["items"] if i["check"].startswith(prefix)]


def test_qa_detects_loop_pop_leak_and_static_change(ws, monkeypatch):
    from app.media.animation import effects as eff

    class BadLoop(eff.Effect):  # brightness ramps over the loop: pops at the loop point
        def __call__(self, frame, f):
            return frame + (f / self.T) * 0.3 * self.m3

    class Leaky(eff.Effect):  # ignores its mask: changes the whole frame
        def __call__(self, frame, f):
            return frame + 0.05 * np.sin(f)

    monkeypatch.setitem(eff.EFFECTS, "badloop", BadLoop)
    monkeypatch.setitem(eff.EFFECTS, "leaky", Leaky)
    box = {"rect": [0.1, 0.1, 0.3, 0.3], "feather": 0}
    res = _qa(ws, [{"type": "badloop", "id": "bad", "mask": box}, {"type": "leaky", "id": "leak", "mask": box}])
    assert _find(res, "Seamless loop: bad")[0]["status"] == "fail" and _find(res, "Seamless loop: bad")[0]["blocking"]
    assert _find(res, "Stays inside its mask: leak")[0]["status"] == "fail"
    assert _find(res, "Areas without effects stay still")[0]["status"] == "fail"
    assert len([c for c in res["crops"] if not c["effect"].startswith("static")]) == 2
    assert any(c["effect"] == "static: worst area" for c in res["crops"])  # the static failure shows where


def test_qa_invisible_and_detached_plume(ws):
    # steam clipped by a mask far away from its source never shows: must fail "Visible"
    res = _qa(ws, [{"type": "steam", "id": "steam", "mask": {"rect": [0.8, 0.8, 0.95, 0.95], "feather": 0},
                    "params": {"source": [0.3, 0.5]}}])
    assert _find(res, "Visible: steam")[0]["status"] == "fail"
    # a very faint smoke is "detached" (too thin at its source)
    res = _qa(ws, [{"type": "smoke", "id": "smoke", "params": {"source": [0.3, 0.7], "opacity": 0.05}}], tmpname="qa2")
    assert _find(res, "Plume attached to its source")[0]["status"] == "fail"
    res = _qa(ws, [{"type": "smoke", "id": "smoke", "params": {"source": [0.3, 0.7]}}], tmpname="qa3")
    assert _find(res, "Plume attached to its source")[0]["status"] == "pass"
    assert _find(res, "Plume fades out")[0]["status"] == "pass"
    assert _find(res, "Seamless loop: smoke")[0]["status"] == "pass"


def test_qa_window_lights_and_mask_merging(ws):
    polys = [[[0.1 + 0.1 * i, 0.3], [0.15 + 0.1 * i, 0.3], [0.15 + 0.1 * i, 0.4], [0.1 + 0.1 * i, 0.4]] for i in range(6)]
    short = {"hold_s": [0.3, 0.6], "rise_s": 0.4, "fade_s": 0.5}  # scaled to the 6 s test loop
    ok = _qa(ws, [{"type": "window_lights", "id": "wl", "mask": "wins", "params": short}],
             {"wins": {"polygons": polys, "feather": 0.002}})
    assert _find(ok, "Lit windows")[0]["status"] in ("pass", "warn")
    assert _find(ok, "Mask 'wins' shapes stay separate")[0]["status"] == "pass"
    # all windows lit at once (very long holds) must fail
    allon = _qa(ws, [{"type": "window_lights", "id": "wl", "mask": "wins", "params": {"hold_s": [5.9, 5.9], "rise_s": 0.01,
                                                                                     "fade_s": 0.01}}],
                {"wins": {"polygons": polys, "feather": 0.002}}, tmpname="qa4")
    assert _find(allon, "Lit windows")[0]["status"] == "fail"
    # feather merging neighbouring windows must fail for window_lights
    touching = [[[0.1 + 0.05 * i, 0.3], [0.148 + 0.05 * i, 0.3], [0.148 + 0.05 * i, 0.4], [0.1 + 0.05 * i, 0.4]] for i in range(4)]
    merged = _qa(ws, [{"type": "window_lights", "id": "wl", "mask": "wins"}], {"wins": {"polygons": touching, "feather": 0.02}},
                 tmpname="qa5")
    assert _find(merged, "Mask 'wins' shapes stay separate")[0]["status"] == "fail"


def test_qa_measures_real_shimmer_displacement(ws):
    res = _qa(ws, [{"type": "shimmer", "id": "flame", "mask": {"rect": [0.3, 0.3, 0.6, 0.7], "feather": 0},
                    "params": {"amplitude": 3, "scale": 2, "speed": 20}}])
    it = _find(res, "Real displacement: flame")[0]
    px = float(it["measured"].split()[0])
    assert 0.3 <= px <= 8, it
    tiny = _qa(ws, [{"type": "shimmer", "id": "flame", "mask": {"rect": [0.3, 0.3, 0.6, 0.7], "feather": 0},
                     "params": {"amplitude": 0.02}}], tmpname="qa6")
    assert _find(tiny, "Real displacement: flame")[0]["status"] == "warn"


def test_audio_stereo_balance_roles_and_accent_events(ws):
    from scipy.io import wavfile
    from app.quality.audio_check import accent_events, check
    sr = 48000
    rng = np.random.default_rng(2)
    n = sr * 20
    bed = rng.standard_normal(n) * 0.05
    mix = ws / "unbal.wav"
    wavfile.write(mix, sr, np.stack([bed * 1.5, bed], 1).astype(np.float32))  # left 3.5 dB louder
    r = check(mix, [], {"target_lufs": -20, "true_peak_db": -2}, {}, fade_in_s=0)
    assert r["metrics"]["stereo_imbalance_db"] > 3 and any("Stereo" in i["check"] and i["level"] == "warn" for i in r["items"])
    # roles: a loud accent is not an error, a loud texture is a warning
    def w(name, x):
        p = ws / name
        wavfile.write(p, sr, np.stack([x, x], 1).astype(np.float32))
        return p
    wind, bells, hush = bed, rng.standard_normal(n) * 0.2, rng.standard_normal(n) * 0.15
    r = check(w("mixR.wav", wind + bells + hush),
              [({"id": "wind", "type": "wind", "role": "bed"}, w("w.wav", wind), 1.0),
               ({"id": "bells", "type": "file", "role": "accent"}, w("b.wav", bells), 1.0),
               ({"id": "hush", "type": "noise", "role": "texture"}, w("h.wav", hush), 1.0)],
              {"target_lufs": -20, "true_peak_db": -2}, {}, fade_in_s=0)
    assert not any(i["level"] == "error" for i in r["items"] if "bells" in i["check"])
    assert any(i["level"] == "warn" and "Texture 'hush'" in i["check"] for i in r["items"])
    # accent recording: 60 s of near-silence with 3 bell bursts; events found and placed in the preview
    x = rng.standard_normal(sr * 60) * 0.001
    for t0 in (12, 30, 47):
        x[t0 * sr:t0 * sr + sr] += np.sin(2 * np.pi * 880 * np.arange(sr) / sr) * np.exp(-np.arange(sr) / (0.3 * sr)) * 0.5
    bell = w("bell.wav", x)
    ev = accent_events({"id": "bells", "type": "file", "role": "accent", "seed": 0, "params": {"path": str(bell)}},
                       {"seed": 1}, 60, 4)
    assert "3 events" in ev["summary"], ev


def test_approve_preview_blocked_by_blocking_qa(client):
    from app.models import Project
    from app.workers.queue import claim_next
    from app.workers.worker import run_one
    c = next(x for x in client.get("/api/concepts").json() if x["name"] == "Arctic Research Station")
    client.post(f"/api/concepts/{c['id']}/status", json={"status": "approved"})
    pid = client.post(f"/api/concepts/{c['id']}/to-project").json()["id"]
    client.put(f"/api/projects/{pid}/config", json={"render": {"width": 320, "height": 180, "loop_seconds": 4, "fps": 12}})
    client.post(f"/api/projects/{pid}/images/generate", json={"provider": "procedural", "count": 1})
    run_one(claim_next())
    img = next(a for a in client.get(f"/api/projects/{pid}").json()["assets"] if a["kind"] == "image")
    client.post(f"/api/projects/{pid}/images/{img['id']}/approve")
    client.post(f"/api/projects/{pid}/preview", json={"seconds": 5})
    assert run_one(claim_next()) == "done"
    proj = client.get(f"/api/projects/{pid}").json()
    qa = proj["data"]["qa_auto"]
    assert qa["items"] and qa["preview_hash"] == proj["data"]["preview_hash"]
    with session() as db:  # simulate a blocking failure in this build's QA
        p = db.get(Project, pid)
        bad = dict(qa, blocking=True, items=qa["items"] + [{"check": "Seamless loop: test", "status": "fail", "blocking": True}])
        p.data = {**p.data, "qa_auto": bad}
    r = client.post(f"/api/projects/{pid}/preview/approve")
    assert r.status_code == 400 and "blocking QA" in r.text


# ---------------------------------------------------------------- resolution-independent shimmer

def test_shimmer_motion_is_resolution_independent(ws):
    """The displacement field, as a fraction of frame width, is the same at every render width."""
    from app.media.animation.effects import Shimmer
    p = {"amplitude": 4 / 1920, "speed": 10 / 1920, "units": "frac"}
    res = []
    for width in (480, 960, 1920):
        h = width * 9 // 16
        e = Shimmer(width, h, 120, 12, p, np.ones((h, width), np.float32), 4, np.zeros((h, width, 3), np.float32))
        assert abs(e.amp - p["amplitude"] * width) < 1e-9  # amplitude scales exactly with the frame
        mags = [np.hypot(*e.displacement(f)) for f in (0, 30, 60, 90)]
        res.append(float(np.mean([np.percentile(m, 95) for m in mags])) / width)
    assert max(res) / min(res) < 1.15, res  # noise pattern differs slightly per field size; scale does not
    # legacy pixel values are read as pixels of a 1920-wide frame (not of the frame being rendered)
    e1 = Shimmer(960, 540, 120, 12, {"amplitude": 4}, np.ones((540, 960), np.float32), 4, np.zeros((540, 960, 3), np.float32))
    assert abs(e1.amp - 2.0) < 1e-9


def test_shimmer_migration_keeps_render_identical_and_approval_valid():
    from app.media.animation.effects import Shimmer
    from app.services import state_machine as sm
    from app.services.data_migrations import shimmer_to_fractions, shimmer_to_pixels
    anim = {"effects": [{"type": "shimmer", "id": "flame", "mask": "flames", "params": {"amplitude": 2.0, "speed": 6}},
                        {"type": "snow", "id": "snow"}]}
    data = {"approved_image_asset_id": 7, "animation": anim, "audio": {"layers": []},
            "render": {"width": 2560, "height": 1440, "fps": 30, "loop_seconds": 60}}

    class P:  # minimal stand-in for a Project row
        def __init__(self, d):
            self.data = d
    data["preview_hash"] = sm.preview_hash(P(data))
    new, hashes = shimmer_to_fractions(data)
    prm = new["animation"]["effects"][0]["params"]
    assert prm["units"] == "frac" and abs(prm["amplitude"] * 2560 - 2.0) < 1e-9 and abs(prm["speed"] * 2560 - 6) < 1e-9
    assert new["animation"]["effects"][1] == anim["effects"][1]  # other effects untouched
    assert new["preview_hash"] == sm.preview_hash(P(new)) and hashes[data["preview_hash"]] == new["preview_hash"]
    amp_f, sp_f = Shimmer.fractions(prm)
    assert abs(amp_f * 2560 - 2.0) < 1e-9  # same pixels as before at the project's render width
    again, h2 = shimmer_to_fractions(new)
    assert again is new and h2 == {}  # idempotent
    back, _ = shimmer_to_pixels(new)
    assert back["animation"]["effects"][0]["params"]["amplitude"] == 2.0


def test_shimmer_migration_runs_via_alembic(ws):
    """Upgrade path on a real database: a legacy project and its preview approval are converted."""
    from alembic import command
    from alembic.config import Config
    from pathlib import Path
    from sqlalchemy import create_engine, text
    root = Path(__file__).resolve().parents[1]
    url = f"sqlite:///{(ws / 'mig.db').as_posix()}"
    cfg = Config(str(root / "alembic.ini"))
    cfg.set_main_option("script_location", str(root / "migrations"))
    cfg.set_main_option("sqlalchemy.url", url)
    command.upgrade(cfg, "4e15636012dd")
    from app.services import state_machine as sm
    data = {"approved_image_asset_id": 1, "audio": {}, "render": {"width": 1920, "height": 1080, "fps": 30, "loop_seconds": 60},
            "animation": {"effects": [{"type": "shimmer", "params": {"amplitude": 3.0}}]}}

    class P:
        def __init__(self, d):
            self.data = d
    h = sm.preview_hash(P(data))
    data["preview_hash"] = h
    eng = create_engine(url)
    import json as _j
    with eng.begin() as c:
        c.execute(text("INSERT INTO projects (id, name, state, data, created_at, updated_at) VALUES "
                       "('legacy', 'L', 'PREVIEW_APPROVED', :d, '2026-01-01', '2026-01-01')"), {"d": _j.dumps(data)})
        c.execute(text("INSERT INTO approvals (project_id, stage, decision, config_hash, valid, at) VALUES "
                       "('legacy', 'preview', 'approved', :h, 1, '2026-01-01')"), {"h": h})
    command.upgrade(cfg, "head")
    with eng.begin() as c:
        new = _j.loads(c.execute(text("SELECT data FROM projects WHERE id='legacy'")).scalar())
        appr = c.execute(text("SELECT config_hash FROM approvals WHERE project_id='legacy'")).scalar()
    prm = new["animation"]["effects"][0]["params"]
    assert prm["units"] == "frac" and abs(prm["amplitude"] - 3.0 / 1920) < 1e-12
    assert appr == new["preview_hash"] == sm.preview_hash(P(new))  # approval still valid


# ---------------------------------------------------------------- resolution-independent particles/fog/stars/droplets

def _fx(cls, width, params, T=120, fps=12, seed=3):
    h = width * 9 // 16
    return cls(width, h, T, fps, params, np.ones((h, width), np.float32), seed, np.zeros((h, width, 3), np.float32))


def test_effect_lengths_scale_with_frame_width(ws):
    from app.media.animation.effects import Caustics, Fog, Particles, Stars, WindowDroplets
    pp = {"kind": "snow", "count": 60, "speed": [0.01, 0.04], "size": [0.001, 0.002], "sway": 0.004, "wind": 0.01,
          "units": "frac"}
    a, b = _fx(Particles, 960, pp), _fx(Particles, 1920, pp)
    assert (a.k == b.k).all() and (a.wind_k == b.wind_k).all()  # same number of wraps per loop
    for f in (0, 37, 90):
        (xa, ya), (xb, yb) = a.positions(f), b.positions(f)
        assert np.allclose(xa / 960, xb / 1920, atol=2e-3) and np.allclose(ya / 960, yb / 1920, atol=2e-3)
    assert np.allclose(a.size * 2, b.size)
    for cls in (Fog, Caustics):
        lo, hi = _fx(cls, 960, {"speed": 0.004, "units": "frac"}), _fx(cls, 1920, {"speed": 0.004, "units": "frac"})
        assert abs(getattr(lo, "vx", None) or lo.va[0]) * 2 == pytest.approx(abs(getattr(hi, "vx", None) or hi.va[0]))
    s1, s2 = _fx(Stars, 960, {"units": "frac"}), _fx(Stars, 1920, {"units": "frac"})
    assert np.allclose(s1.r * 2, s2.r)
    d1, d2 = _fx(WindowDroplets, 960, {"count": 5}), _fx(WindowDroplets, 1920, {"count": 5})
    assert (d1.sk == d2.sk).all() and np.allclose(d1.sr * 2, d2.sr)
    # legacy pixel values are px @1920: unchanged at 1920, halved at 960
    legacy = {"kind": "snow", "count": 10, "speed": [20, 80], "size": [1, 4]}
    assert np.allclose(_fx(Particles, 1920, legacy).size, _fx(Particles, 960, legacy).size * 2)
    assert _fx(Fog, 1920, {"speed": 6}).vx == pytest.approx(6 / 12 / 4)


def test_effect_lengths_migration_keeps_final_render():
    from app.services.data_migrations import effect_lengths_to_fractions, effect_lengths_to_pixels
    from app.media.animation.effects import Particles, Stars
    from app.services.state_machine import config_hash
    anim = {"effects": [
        {"type": "particles", "id": "snow", "params": {"kind": "snow", "count": 30, "speed": [15, 70], "sway": 8}},
        {"type": "stars", "id": "stars", "params": {"count": 50}},
        {"type": "glow", "id": "g", "params": {"radius": 0.03}}]}
    data = {"approved_image_asset_id": "img", "audio": {"layers": []}, "animation": anim, "render": {"width": 2560}}
    data["preview_hash"] = config_hash("img", anim, data["audio"])
    new, hashes = effect_lengths_to_fractions(data)
    pp, sp = new["animation"]["effects"][0]["params"], new["animation"]["effects"][1]["params"]
    assert pp["units"] == "frac" and sp["units"] == "frac" and "units" not in new["animation"]["effects"][2]["params"]
    # the final render (2560 wide) sees exactly the old pixel values, defaults included
    W, h = 2560, 1440
    old_like = _fx(Particles, W, {**pp})
    assert np.allclose(old_like.length("speed"), (15, 70)) and np.allclose(old_like.length("size"), (1, 4))
    assert old_like.length("sway") == pytest.approx(8) and old_like.length("wind") == 0
    assert np.allclose(_fx(Stars, W, sp).length("radius"), (0.4, 1.4))
    assert new["preview_hash"] == config_hash("img", new["animation"], data["audio"]) == hashes[data["preview_hash"]]
    assert effect_lengths_to_fractions(new) == (new, {})  # idempotent
    back, _ = effect_lengths_to_pixels(new)
    assert np.allclose(back["animation"]["effects"][0]["params"]["speed"], [15, 70])


# ---------------------------------------------------------------- sway (trees in the wind) + shared gust signal

def _tree(W=640, H=360):
    """A textured conical crown on the right, its trunk base at (0.91, 0.62)."""
    import cv2
    rng = np.random.default_rng(5)
    tex = cv2.GaussianBlur(rng.uniform(0, 1, (H, W)).astype(np.float32), (0, 0), 1.5)
    mask = np.zeros((H, W), np.float32)
    pts = (np.array([[0.91, 0.62], [0.85, 0.45], [0.91, 0.12], [0.97, 0.45]]) * [W, H]).astype(np.int32)
    cv2.fillPoly(mask, [pts], 1)
    mask = cv2.GaussianBlur(mask, (0, 0), 1.5)
    img = np.full((H, W, 3), 0.12, np.float32) * (1 - mask[..., None]) + (0.3 + 0.6 * tex)[..., None] * mask[..., None]
    return img, mask


WIND_SCENE = {"wind": {"direction": [1, 0], "strength": 0.0275, "gusts": {"rate": 0.12, "seed": 3}}, "loop_seconds": 12}


def _sway(W, H, params, fps=10, loop=12):
    from app.media.animation.effects import Sway
    img, mask = _tree(W, H)
    return Sway(W, H, fps * loop, fps, {"pivot": [0.91, 0.62], "units": "frac", **params}, mask, 11, img), img, mask


def test_gust_signal_is_periodic_and_shared_with_audio():
    from app.media.mixing.mixer import Channel
    from app.media.wind import GustSignal, gust_for
    g = GustSignal(60, 0.12, 3)
    t = np.linspace(0, 60, 601)
    assert np.allclose(g(t), g(t + 60)) and 0 <= g(t).min() and g(t).max() <= 1 and g(t).std() > 0.1
    scene = {**WIND_SCENE, "loop_seconds": 60}
    ch = Channel({"id": "window_gusts", "type": "wind", "params": {"gust_source": "scene"}}, 8000, 1, scene)
    ctrl = ch.layer.gust(8000 * 3)  # the audio layer's gust control over 3 s
    assert np.allclose(ctrl, 2 * gust_for(scene, 60)(np.arange(8000 * 3) / 8000) - 1, atol=1e-6)
    plain = Channel({"id": "w", "type": "wind", "params": {}}, 8000, 1, scene)  # not opted in: random gusts as before
    assert type(plain.layer.gust).__name__ == "SmoothRandom"


def test_sway_moves_as_one_piece_seamlessly_inside_its_mask():
    e, img, mask = _sway(640, 360, {"_scene": WIND_SCENE})
    assert np.abs(e(img.copy(), 0) - e(img.copy(), e.T)).max() == 0  # frame T == frame 0
    moved = max(float(np.abs(e(img.copy(), f) - img).max(axis=2)[mask < 1e-3].max()) for f in range(0, e.T, 7))
    assert moved == 0  # nothing outside the mask moves
    from app.quality.qa_auto import sway_report
    r = sway_report(e, {"width": 1920, "fps": 10}, 640)
    assert min(r["corr"][2:]) > 0.8 and min(r["peak"][4:6]) > max(r["peak"][0:2])  # coherent, tips move most
    # trunk (at the pivot) stays still; displacement grows with the distance from the pivot
    dx, _ = e.displacement(int(np.argmax(np.abs(e.D))))
    x0, y0, _, _ = e.roi
    py, px = int(0.60 * 360) - y0, int(0.91 * 640) - x0
    ty, tx = int(0.20 * 360) - y0, int(0.91 * 640) - x0
    assert abs(dx[py, px]) < 0.15 * abs(dx[ty, tx])


def test_sway_leans_with_the_wind_and_follows_its_strength():
    from app.quality.qa_auto import sway_report
    right, _, _ = _sway(640, 360, {"_scene": WIND_SCENE})
    left, _, _ = _sway(640, 360, {"_scene": {**WIND_SCENE, "wind": {**WIND_SCENE["wind"], "direction": [-1, 0]}}})
    calm, _, _ = _sway(640, 360, {})
    assert right.D.mean() > 0.1 and right.D.max() > 2 * -right.D.min()  # more downwind than upwind
    assert left.D.mean() < -0.1
    assert abs(calm.D.mean()) < 0.05 and calm.D.max() == pytest.approx(-calm.D.min(), rel=0.35)  # symmetric
    strong, _, _ = _sway(640, 360, {"_scene": {**WIND_SCENE, "wind": {**WIND_SCENE["wind"], "strength": 0.05}}})
    assert strong.force > right.force * 1.5
    r = sway_report(right, {"width": 1920, "fps": 10}, 640)
    assert r["has_wind"] and r["tip_mean_1920"] > 0
    # gusts you see are the gusts you hear: the bend follows the shared gust signal
    t = np.arange(right.T) / right.fps
    assert np.corrcoef(right.D, right.gust(t))[0, 1] > 0.5


def test_sway_is_resolution_independent():
    a, _, _ = _sway(640, 360, {"_scene": WIND_SCENE})
    b, _, _ = _sway(1280, 720, {"_scene": WIND_SCENE})
    for f in (0, 17, 60):
        assert a.bend(f) / 640 == pytest.approx(b.bend(f) / 1280, rel=1e-6)
    assert a.amp == pytest.approx(2.5 / 1920 * 640)


def test_qa_tells_coherent_sway_from_a_twisting_warp(ws, monkeypatch):
    from app.media.animation import effects as eff
    from app.quality.qa_auto import sway_report

    class Twisting(eff.Sway):  # same area and pivot, but the old shimmer warp: opposite directions at once
        def displacement(self, f):
            dx, dy = super().displacement(f)
            x0, _, x1, _ = self.roi
            side = np.sign(self.gx - self.pivot[0])
            return np.abs(dx) * side * np.sin(eff.TAU * f / self.T * 3), dy

    img, mask = _tree()
    tw = Twisting(640, 360, 120, 10, {"pivot": [0.91, 0.62], "units": "frac", "amplitude": 0.004}, mask, 11, img)
    r = sway_report(tw, {"width": 1920, "fps": 10}, 640)
    assert min(r["corr"][2:]) < 0.8


def test_qa_reports_sway_checks(ws):
    masks = {"tree": {"polygons": [[[0.85, 0.12], [0.97, 0.12], [0.97, 0.6], [0.85, 0.6]]], "feather": 0.004}}
    eff = [{"type": "sway", "id": "sway_11", "mask": "tree",
            "params": {"pivot": [0.91, 0.62], "units": "frac", "amplitude": 0.002}}]
    res = _qa(ws, eff, masks, "qa_sway")
    coh, wind, disp = _find(res, "Sway is coherent"), _find(res, "Sway follows the wind"), _find(res, "Real displacement")
    assert coh and coh[0]["status"] == "pass", coh
    assert wind and wind[0]["status"] == "n/a"  # no scene wind in this config
    assert disp and "px @1920" in disp[0]["measured"]
    assert _find(res, "Stays inside its mask: sway_11")[0]["status"] == "pass"


def test_sparse_particles_are_visible_per_flake(ws):
    eff = [{"type": "particles", "id": "snow_near", "mask": None,
            "params": {"kind": "snow", "count": 12, "size": [2, 3], "speed": [20, 40], "opacity": 0.9}}]
    res = _qa(ws, eff, None, "qa_flakes")
    vis = _find(res, "Visible: snow_near")[0]
    assert vis["status"] == "pass", vis
    assert "per particle" in vis["measured"]


def test_scene_wind_changes_hashes_only_when_present():
    from app.media.wind import with_scene
    anim = {"effects": []}
    assert with_scene(anim, {"render": {"loop_seconds": 60}}) is anim
    out = with_scene(anim, {"scene": {"wind": {"strength": 0.027}}, "render": {"loop_seconds": 60}})
    assert out["_scene"]["loop_seconds"] == 60 and out is not anim


def test_sway_setup_tool_replaces_tree_shimmer_and_measures(ws, monkeypatch, capsys):
    import cv2
    from app.db import session
    from app.models import Project
    from app.services import workspace as wsp
    from app.cli import sway_setup
    img, _ = _tree(640, 360)
    pdir = wsp.project_dir("xmas-test")
    path = pdir / "image.png"
    cv2.imwrite(str(path), (img * 255).astype(np.uint8))
    tree = {"polygons": [[[0.85, 0.45], [0.91, 0.12], [0.97, 0.45], [0.91, 0.6]]], "feather": 0.003}
    with session() as db:
        a = wsp.register(db, path, kind="image", project_id=None, role="approved")
        db.add(Project(id="xmas-test", name="Snowy test", state="PREVIEW_READY", data={
            "approved_image_asset_id": a.id,
            "render": {"width": 1280, "height": 720, "fps": 10, "loop_seconds": 12},
            "animation": {"masks": {"tree_branches": tree, "candle": {"rect": [0.1, 0.6, 0.14, 0.7]}}, "effects": [
                {"type": "shimmer", "id": "shimmer_10", "mask": "candle", "params": {"amplitude": 0.001, "units": "frac"}},
                {"type": "shimmer", "id": "shimmer_11", "mask": "tree_branches", "seed": 11,
                 "params": {"amplitude": 0.0015, "units": "frac"}},
                {"type": "particles", "id": "snow_near", "params": {"kind": "snow", "count": 80, "wind": 0.028,
                                                                     "units": "frac"}}]},
            "audio": {"layers": [{"id": "window_gusts", "type": "wind", "gain_db": -20, "params": {"gust_rate": 0.1}}]}}))
    monkeypatch.setattr("sys.argv", ["sway_setup", "xmas-test", "--no-full-qa"])
    sway_setup.main()
    out = capsys.readouterr().out
    assert "Shift per block over time" in out and "top right" in out and "leans downwind" in out
    with session() as db:
        d = db.get(Project, "xmas-test").data
    fx = {e["id"]: e for e in d["animation"]["effects"]}
    assert "shimmer_11" not in fx and fx["sway_11"]["type"] == "sway" and fx["sway_11"]["mask"] == "tree_branches"
    assert fx["shimmer_10"]["type"] == "shimmer"  # the candle flame keeps its shimmer
    assert d["scene"]["wind"]["direction"] == [1.0, 0.0] and d["scene"]["wind"]["strength"] == pytest.approx(0.028)
    assert d["audio"]["layers"][0]["params"]["gust_source"] == "scene"
    assert d["scene"]["wind"]["gusts"]["rate"] == 0.1


# ---------------------------------------------------------------- production-run fixes (Dec 2026)

def _small_project(client, concept_name):
    from app.workers.queue import claim_next
    from app.workers.worker import run_one
    c = next(x for x in client.get("/api/concepts").json() if x["name"] == concept_name)
    client.post(f"/api/concepts/{c['id']}/status", json={"status": "approved"})
    pid = client.post(f"/api/concepts/{c['id']}/to-project").json()["id"]
    client.put(f"/api/projects/{pid}/config", json={"render": {"width": 320, "height": 180, "loop_seconds": 4, "fps": 12}})
    client.post(f"/api/projects/{pid}/images/generate", json={"provider": "procedural", "count": 1})
    run_one(claim_next())
    img = next(a for a in client.get(f"/api/projects/{pid}").json()["assets"] if a["kind"] == "image")
    client.post(f"/api/projects/{pid}/images/{img['id']}/approve")
    return pid


def test_partial_builds_keep_each_master_and_a_second_build_can_wait(client):
    from app.models import Job
    from app.workers.queue import claim_next
    from app.workers.worker import run_one
    pid = _small_project(client, "Rainy Mountain Cabin")
    client.post(f"/api/projects/{pid}/preview", json={"parts": ["visual"], "seconds": 4})
    first = claim_next()  # now running
    r = client.post(f"/api/projects/{pid}/preview", json={"parts": ["audio"], "seconds": 4})
    assert r.status_code == 200 and r.json()["queued_after"] == first  # waits behind the running build
    assert client.post(f"/api/projects/{pid}/preview", json={}).status_code == 409  # only one may wait
    assert run_one(first) == "done"
    proj = client.get(f"/api/projects/{pid}").json()
    with session() as db:
        res = db.get(Job, first).result
    assert res["partial"] and "audio" in res["missing"] and proj["state"] == "IMAGE_APPROVED"
    assert [a for a in proj["assets"] if a["kind"] == "visual_master"]  # the rendered master was kept
    assert run_one(claim_next()) == "done"  # the audio build now finds the kept master and makes the preview
    proj = client.get(f"/api/projects/{pid}").json()
    assert proj["state"] == "PREVIEW_READY" and [a for a in proj["assets"] if a["kind"] == "preview"]


def test_text_files_are_written_as_utf8():
    from pathlib import Path
    import ast
    bad = []
    for f in Path("app").rglob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            kws = {k.arg for k in node.keywords}
            text_mode = name == "open" and any(isinstance(a, ast.Constant) and isinstance(a.value, str) and "w" in a.value
                                               and "b" not in a.value for a in node.args[1:2])
            if (name in ("write_text", "read_text") or text_mode) and "encoding" not in kws:
                bad.append(f"{f}:{node.lineno}")
    assert not bad, bad  # Windows defaults to cp1252: emoji in a description crashed the export


def test_unexpected_errors_return_a_readable_message():
    from fastapi.testclient import TestClient
    from app.main import app

    def boom():
        raise RuntimeError("emoji 🔥 broke something")
    app.add_api_route("/api/_boom_test", boom)
    app.router.routes.insert(0, app.router.routes.pop())  # before the SPA catch-all
    r = TestClient(app, raise_server_exceptions=False).get("/api/_boom_test")
    assert r.status_code == 500 and "RuntimeError: emoji 🔥 broke something" in r.json()["detail"]


def test_file_layer_segments_speed_ride_and_recording_issues():
    from app.media.mixing.mixer import _resample_speed, join_segments, level_ride
    from app.quality.audio_check import recording_issues
    sr = 8000
    rng = np.random.default_rng(1)
    y = rng.normal(0, 0.1, 60 * sr)
    for t in (10.0, 20.0):  # clunks
        y[int(t * sr):int(t * sr) + 160] += 1.5
    y[30 * sr:35 * sr] *= 0.05  # quiet stretch
    y[50 * sr:] *= np.linspace(1, 0.01, 10 * sr)  # fade-out at the end
    iss = recording_issues(y, sr)
    assert [round(t) for t in iss["transients"]] == [10, 20], iss
    assert iss["quiet"] and 29.5 <= iss["quiet"][0][0] <= 31 and 34 <= iss["quiet"][0][1] <= 35.5
    assert iss["fade_out"] is not None
    clean = recording_issues(y, sr, segments=[[0, 9], [11, 19], [36, 48]])
    assert clean == {"transients": [], "quiet": [], "fade_out": None}
    st = np.stack([y, y], axis=1)
    j = join_segments(st, sr, [[0, 9], [11, 19, 1.02]], crossfade_s=0.5)
    assert abs(len(j) - (9 * sr + 8 * sr / 1.02 - 0.5 * sr)) < 50
    assert len(_resample_speed(st[:sr], 0.98)) == pytest.approx(sr / 0.98, abs=2)
    loud = np.concatenate([st[:10 * sr] * 0.2, st[:10 * sr]])
    ridden = level_ride(loud, sr, 3.0)
    g = ridden[np.abs(loud) > 1e-6] / loud[np.abs(loud) > 1e-6]
    assert g.max() <= 10 ** (3 / 20) + 1e-6 and g.min() >= 10 ** (-3 / 20) - 1e-6


def test_static_check_points_at_the_worst_area_and_ambient_glow_stays_in_its_mask(ws, monkeypatch):
    from app.media.animation import effects as eff

    class Stray(eff.Effect):  # flickers a small patch far outside its mask
        def __call__(self, frame, f):
            out = frame.copy()
            h, w = out.shape[:2]
            out[int(h * 0.83):int(h * 0.92), int(w * 0.87):int(w * 0.94)] += 0.05 * np.sin(eff.TAU * f / self.T)
            return out

    monkeypatch.setitem(eff.EFFECTS, "stray", Stray)
    res = _qa(ws, [{"type": "stray", "id": "stray", "mask": {"rect": [0.05, 0.05, 0.2, 0.2], "feather": 0}}],
              tmpname="qa_static")
    st = _find(res, "Areas without effects stay still")[0]
    assert st["status"] == "fail" and "worst area x 0.8" in st["detail"] and "y 0.8" in st["detail"], st
    assert any(c["effect"] == "static: worst area" and c["path"].exists() for c in res["crops"])
    # a masked ambient glow changes nothing outside its mask, and is checked like any other effect
    res = _qa(ws, [{"type": "glow", "id": "room", "mask": {"rect": [0.3, 0.3, 0.6, 0.7], "feather": 0},
                    "params": {"kind": "ambient", "amount": 0.2}}], tmpname="qa_amb")
    assert _find(res, "Stays inside its mask: room")[0]["status"] == "pass"
    assert _find(res, "Areas without effects stay still")[0]["status"] == "pass"


def test_particles_follow_the_scene_wind_direction():
    from app.media.animation.effects import Particles
    h, w = 180, 320
    mk = lambda p: Particles(w, h, 120, 10, p, np.ones((h, w), np.float32), 3, np.zeros((h, w, 3), np.float32))
    p = {"kind": "snow", "count": 40, "wind": 0.3, "units": "frac"}
    assert mk(p).wind_k.max() > 0  # + = to the right
    left = {"_scene": {"wind": {"direction": [-1, 0], "strength": 0.03}}}
    assert mk({**p, **left}).wind_k.max() <= 0 and mk({**p, **left}).wind_k.min() < 0
    assert mk({**p, **left, "wind_source": "own"}).wind_k.max() > 0


def test_upscale_gives_exact_16_9_sizes():
    import cv2
    from app.media.upscale import _resize_to_width, target_size
    assert target_size(1920, 1080, 3840) == (3840, 2160)
    assert target_size(1376, 768, 3840) == (3840, 2160)  # 1.7917: would round to 3840x2143
    img = np.zeros((768, 1376, 3), np.uint8)
    assert _resize_to_width(img, 3840).shape[:2] == (2160, 3840)
    assert target_size(1000, 1000, 2000) == (2000, 2000)
    assert cv2 is not None


def test_eta_comes_from_the_measured_rate():
    from app.media.rendering.render import RateMeter
    m = RateMeter(window_s=120)
    m.add(1, now=0)  # slow start-up frame
    assert m.status(100) == "measuring speed…"
    for i in range(1, 60):
        m.add(1 + i * 2, now=100 + i * 6)  # then 20 frames/min
    assert "20 frames/min" in m.status(200) and "10 min left" in m.status(200)


def test_metadata_change_after_final_approval_needs_confirmation(client, monkeypatch):
    from app.models import Project
    from app.services import pipeline
    from app.services import state_machine as sm
    c = next(x for x in client.get("/api/concepts").json() if x["name"] == "Medieval Castle Library")
    client.post(f"/api/concepts/{c['id']}/status", json={"status": "approved"})
    pid = client.post(f"/api/concepts/{c['id']}/to-project").json()["id"]
    with session() as db:
        p = db.get(Project, pid)
        p.data = {**p.data, "metadata": {"title": "Calm night", "description": "Snow 🔥🌲🪐🔔", "tags": ["snow"],
                                          "primary_keyword": "snow", "title_candidates": ["Calm night"]}}
    monkeypatch.setattr(sm, "valid_approval", lambda db, p, stage, h=None: stage == "final")
    monkeypatch.setattr(pipeline, "run_creative_qa", lambda db, p: None)
    unchanged = client.get(f"/api/projects/{pid}").json()["data"]["metadata"]
    assert client.put(f"/api/projects/{pid}/metadata", json=unchanged).status_code == 200  # no change: no reset
    r = client.put(f"/api/projects/{pid}/metadata", json={"title": "Calm snowy night"})
    assert r.status_code == 409 and "reopens the final review" in r.json()["detail"]
    assert client.get(f"/api/projects/{pid}").json()["data"]["metadata"]["title"] == "Calm night"


def test_playlist_is_only_suggested_when_it_exists_on_the_channel():
    from app.publishing.metadata import template_metadata
    from app.services.settings_store import DEFAULTS
    concept = {"primary_keyword": "snow ambience", "name": "Snowy Village", "environment": "A village", "category": "relaxation"}
    brand = DEFAULTS["brand"]
    assert template_metadata(concept, 8, brand, [], {}).playlist is None
    real = {**brand, "playlists": [{**brand["playlists"][2], "youtube_id": "PL123"}]}
    assert template_metadata(concept, 8, real, [], {}).playlist == "Relaxing Escapes"


def test_thumbnail_text_avoids_busy_areas_and_animated_masks():
    from PIL import Image
    from app.publishing.thumbnails import H, W, text_position
    rng = np.random.default_rng(2)
    a = np.full((H, W, 3), 40, np.uint8)
    a[H // 2:, W // 2:] = rng.integers(0, 255, (H - H // 2, W - W // 2, 3))  # busy bottom-right
    img = Image.fromarray(a)
    pos, scores = text_position(img, 400, 86)
    assert not pos.endswith("right") or pos.startswith("top"), scores
    avoid = np.zeros((H, W), np.float32)
    avoid[:H // 2, :] = 1  # candles and mug along the top
    avoid[H // 2:, :W // 3] = 1
    pos2, _ = text_position(img, 400, 86, avoid)
    assert pos2 == "bottom-center"


# ---------------------------------------------------------------- pan layer (parallax in window views)

def _pan_strip(ws, name="pan_strip.png", w=800, h=200):
    import cv2
    x = np.arange(w)
    ridge = (100 + 40 * np.sin(2 * np.pi * x / w * 2) + 15 * np.sin(2 * np.pi * x / w * 5)).astype(int)
    rng = np.random.default_rng(3)
    tex = cv2.GaussianBlur(rng.uniform(0, 255, (h, w)).astype(np.float32), (0, 0), 2)
    img = np.zeros((h, w, 4), np.uint8)
    for i in range(w):
        img[ridge[i]:, i, :3] = np.clip(tex[ridge[i]:, i, None] * 0.6 + [40, 70, 50], 0, 255)
        img[ridge[i]:, i, 3] = 255
    cv2.imwrite(str(ws / name), img)
    return name


def _pan_cfg(path, **kw):
    p = {"path": path, "tiles_per_loop": 1, "direction": -1, "y_offset": 0.3, "scale": 0.45, "opacity": 1.0}
    p.update(kw)
    return {"type": "pan_layer", "id": "valley", "mask": {"rect": [0.25, 0.2, 0.75, 0.75], "feather": 0}, "params": p}


def test_pan_layer_loops_seamlessly_and_moves_at_the_derived_speed(ws):
    from app.media.rendering.render import build_effects, compose_frame
    path = _pan_strip(ws)
    for tiles, d in [(1, -1), (2, 1)]:
        anim = {"effects": [_pan_cfg(path, tiles_per_loop=tiles, direction=d)]}
        base = np.full((270, 480, 3), 0.4, np.float32)
        T = 120
        (pan,) = build_effects(base, anim, 480, 270, T, 20, ws)
        assert np.array_equal(compose_frame(base, [pan], 0, T, anim), compose_frame(base, [pan], T, T, anim))
        assert abs(pan.offset(T // 2) - d * tiles * pan.ws / 2) < 1e-9  # travel per loop = tiles x strip width
    # sub-pixel: a slow layer (1/4 px per frame) changes every frame instead of jumping 1 px every 4 frames
    anim = {"effects": [_pan_cfg(path)]}
    (pan,) = build_effects(np.zeros((270, 480, 3), np.float32), anim, 480, 270, 10_000, 20, ws)
    T = int(round(4 * pan.ws))
    (pan,) = build_effects(np.zeros((270, 480, 3), np.float32), anim, 480, 270, T, 20, ws)
    base = np.full((270, 480, 3), 0.4, np.float32)
    fr = [pan(base, f) for f in range(5)]
    assert all(np.abs(fr[i + 1] - fr[i]).max() > 0.01 for i in range(4))


def test_pan_layer_motion_is_the_same_at_preview_and_final_resolution(ws):
    from app.media.rendering.render import build_effects
    path = _pan_strip(ws)
    anim = {"effects": [_pan_cfg(path)]}
    sp = []
    for w, h in [(960, 540), (1920, 1080)]:
        (pan,) = build_effects(np.zeros((h, w, 3), np.float32), anim, w, h, 600, 30, ws)
        sp.append(pan.speed_1920())
        assert pan.roi[1] >= round(0.3 * h) and pan.roi[3] <= round(0.75 * h)  # clipped to strip rows ∩ mask
    assert sp[0] < 0 and abs(sp[0] - sp[1]) / abs(sp[1]) < 0.005


def test_pan_layer_rejects_fractional_tiles_and_bad_direction(ws):
    from app.media.rendering.render import build_effects
    path = _pan_strip(ws)
    base = np.zeros((90, 160, 3), np.float32)
    for kw in ({"tiles_per_loop": 1.5}, {"tiles_per_loop": 0}, {"direction": 0.5}):
        with pytest.raises(ValueError):
            build_effects(base, {"effects": [_pan_cfg(path, **kw)]}, 160, 90, 60, 10, ws)


def test_pan_layer_draws_first_and_carries_attached_effects(ws):
    from app.media.rendering.render import build_effects
    path = _pan_strip(ws)
    win = {"polygons": [[[0.10, 0.80], [0.12, 0.80], [0.12, 0.88], [0.10, 0.88]],
                        [[0.60, 0.85], [0.62, 0.85], [0.62, 0.93], [0.60, 0.93]]], "feather": 0}
    anim = {"effects": [
        {"type": "glow", "id": "lamp", "mask": {"rect": [0.0, 0.0, 0.1, 0.1], "feather": 0}, "params": {"kind": "ambient"}},
        {"type": "window_lights", "id": "far_houses", "attach_to": "valley", "mask": win, "params": {"min_area_px": 4}},
        _pan_cfg(path, z=1), {**_pan_cfg(path, z=0), "id": "far"}]}
    eff = build_effects(np.zeros((270, 480, 3), np.float32), anim, 480, 270, 120, 20, ws)
    assert [e.cfg["id"] for e in eff] == ["far", "valley", "lamp"]  # pan layers first, lower z first
    valley = eff[1]
    assert [c.cfg["id"] for c in valley.children] == ["far_houses"] and valley.children[0].n == 2
    # the attached lights live on the strip: lit pixels move with it
    lw = valley.children[0]
    f = next(f for f in range(120) if lw.levels(f).max() > 0.9)
    lit, plain = valley.strip_at(f)[0], valley.prem
    assert np.abs(lit - plain).max() > 0.05
    with pytest.raises(ValueError):
        build_effects(np.zeros((90, 160, 3), np.float32),
                      {"effects": [{"type": "glow", "attach_to": "nope", "params": {}}]}, 160, 90, 60, 10, ws)


def test_qa_reports_pan_layer_loop_speed_and_keeps_the_static_check(ws):
    path = _pan_strip(ws)
    res = _qa(ws, [_pan_cfg(path, tiles_per_loop=1, direction=1)], tmpname="qa_pan")
    assert _find(res, "Seamless loop: valley")[0]["status"] == "pass"
    disp = _find(res, "Real displacement: valley")[0]
    assert disp["status"] == "pass", disp
    assert disp["measured"].startswith("+")  # moves to the right
    # the pan layer's window is excluded; the rest of the frame stays still
    assert _find(res, "Areas without effects stay still")[0]["status"] == "pass"


def test_pan_strip_import_adds_layer_and_flags_a_bad_wrap(client, ws):
    import cv2
    c = client.get("/api/concepts").json()[0]
    client.post(f"/api/concepts/{c['id']}/status", json={"status": "approved"})
    pid = client.post(f"/api/concepts/{c['id']}/to-project").json()["id"]
    lic = json.dumps({"name": "user-owned", "creator": "Owner"})
    good = cv2.imencode(".png", cv2.imread(str(ws / _pan_strip(ws)), cv2.IMREAD_UNCHANGED))[1].tobytes()
    res = client.post(f"/api/projects/{pid}/pan-layer/import", files={"file": ("valley.png", good)},
                      data={"license": lic, "mask": "window", "layer_id": "valley", "tiles_per_loop": "2"})
    assert res.status_code == 200, res.text
    assert res.json()["seam"]["ok"] and not res.json()["warnings"]
    fx = client.get(f"/api/projects/{pid}").json()["data"]["animation"]["effects"][-1]
    assert fx["type"] == "pan_layer" and fx["id"] == "valley" and fx["mask"] == "window"
    assert fx["params"]["tiles_per_loop"] == 2 and fx["params"]["strip_aspect"] == 4.0
    # a strip whose ends don't match is accepted, with a warning; ids stay unique
    bad = np.zeros((100, 400, 4), np.uint8)
    bad[:, :, 3] = 255
    bad[:, :, 1] = np.linspace(0, 255, 400).astype(np.uint8)[None, :]
    res = client.post(f"/api/projects/{pid}/pan-layer/import", files={"file": ("ramp.png", cv2.imencode(".png", bad)[1].tobytes())},
                      data={"license": lic, "layer_id": "valley"})
    assert res.status_code == 200 and not res.json()["seam"]["ok"]
    assert any("seam" in w for w in res.json()["warnings"]) and res.json()["effect_id"] == "valley_2"
    assert client.post(f"/api/projects/{pid}/pan-layer/import", files={"file": ("x.png", good)},
                       data={"license": lic, "direction": "2"}).status_code == 400


# ---------------------------------------------------------------- configurable loop length

def test_loop_length_drives_preview_masters_and_qa_samples(client):
    from sqlalchemy import select
    from app.models import Asset, Project
    from app.quality.qa_auto import sample_frames
    from app.services import pipeline
    from app.workers.queue import claim_next
    from app.workers.worker import run_one
    pid = _small_project(client, "Rainy Mountain Cabin")
    # validation: a whole number of frames, within limits
    assert client.put(f"/api/projects/{pid}/config", json={"render": {"loop_seconds": 1000}}).status_code == 400
    assert client.put(f"/api/projects/{pid}/config", json={"render": {"loop_seconds": 6.04}}).status_code == 400
    assert client.put(f"/api/projects/{pid}/config", json={"render": {"loop_seconds": 6}}).status_code == 200
    client.post(f"/api/projects/{pid}/preview", json={"parts": ["visual", "audio"]})  # no seconds: one full loop
    assert run_one(claim_next()) == "done"
    with session() as db:
        p = db.get(Project, pid)
        kinds = {a.kind: a for a in db.scalars(select(Asset).where(Asset.project_id == pid))}
        assert kinds["visual_master"].duration_s == 6 and kinds["preview"].duration_s == 6
        assert kinds["audio_mix"].duration_s == 6
        assert p.data["preview_render"]["loop_seconds"] == 6 and p.data["audio_gain"]["measure_s"] == 60
        assert p.data["qa_auto"]["items"]
    # changing the loop length makes the old master unusable (a visual rebuild is needed, audio is long enough)
    client.put(f"/api/projects/{pid}/config", json={"render": {"loop_seconds": 3}})
    with session() as db:
        p = db.get(Project, pid)
        miss = pipeline._missing_masters(pid, pipeline.anim_cfg(p), pipeline.audio_cfg_of(p), None, 3.0, 3.0)
    assert "visual" in miss and "6 s loop" in miss and "audio" not in miss.split("visual")[0]
    # QA samples spread over the whole loop
    assert sample_frames(60 * 30, 30, 60) == [0, 150, 450, 900, 1350, 1740, 1799]
    assert sample_frames(180 * 30, 30, 180) == [0, 450, 1350, 2700, 4050, 5220, 5399]


def test_gain_is_measured_over_a_long_loop(client):
    from app.models import Project
    from app.services import pipeline
    pid = _small_project(client, "Rainy Mountain Cabin")
    with session() as db:
        p = db.get(Project, pid)
        assert pipeline.gain_measure_seconds(p) == 60
        p.data = {**p.data, "render": {**p.data["render"], "loop_seconds": 180}}
        assert pipeline.gain_measure_seconds(p) == 180
        assert pipeline.preview_seconds(p.data["render"]) == 180 and pipeline.preview_seconds(p.data["render"], {"seconds": 600}) == 600


def test_two_pan_layers_on_one_mask_draw_in_z_order(ws):
    import cv2
    from app.media.rendering.render import build_effects, compose_frame
    for name, color in (("far.png", (255, 0, 0)), ("near.png", (0, 0, 255))):
        img = np.zeros((100, 400, 4), np.uint8)
        img[:, :, :3] = color
        img[50 if name == "near.png" else 0:, :, 3] = 255  # near: lower half opaque; far: fully opaque
        cv2.imwrite(str(ws / name), img)
    win = {"rect": [0.2, 0.2, 0.8, 0.8], "feather": 0}
    far = {"type": "pan_layer", "id": "far", "mask": "window", "params": {"path": "far.png", "y_offset": 0.2, "scale": 0.6, "z": 0}}
    near = {"type": "pan_layer", "id": "near", "mask": "window",
            "params": {"path": "near.png", "y_offset": 0.2, "scale": 0.6, "z": 1, "tiles_per_loop": 2, "direction": 1}}
    base = np.full((180, 320, 3), 0.5, np.float32)
    for order in ([near, far], [far, near]):  # list order must not matter: z decides
        anim = {"effects": order, "masks": {"window": win}}
        eff = build_effects(base, anim, 320, 180, 60, 10, ws)
        assert [e.cfg["id"] for e in eff] == ["far", "near"]
        fr = compose_frame(base, eff, 7, 60, anim).astype(int)
        assert abs(fr[60, 160, 0] - 255) <= 2 and fr[60, 160, 2] <= 2    # top of the window: far layer (blue in BGR)
        assert abs(fr[130, 160, 2] - 255) <= 2 and fr[130, 160, 0] <= 2  # lower half: near layer in front
        assert eff[0].speed_1920() != eff[1].speed_1920()                # each has its own derived speed
    # swapping z puts the far layer in front everywhere
    anim = {"effects": [far | {"params": far["params"] | {"z": 2}}, near], "masks": {"window": win}}
    eff = build_effects(base, anim, 320, 180, 60, 10, ws)
    assert [e.cfg["id"] for e in eff] == ["near", "far"]
    assert abs(compose_frame(base, eff, 7, 60, anim).astype(int)[130, 160, 0] - 255) <= 2


# ---------------------------------------------------------------- glass reflection + particle streaks

def _glass_base(w=480, h=270):
    x = np.linspace(0, 1, w, dtype=np.float32)
    base = np.zeros((h, w, 3), np.float32)
    base[:] = (0.1 + 0.8 * (x > 0.75))[None, :, None]  # bright lamp on the far right of the room
    return base


def test_glass_reflection_is_a_static_flipped_blurred_screen_on_top(ws):
    from app.media.rendering.render import build_effects, compose_frame
    path = _pan_strip(ws)
    base = _glass_base()
    win = {"rect": [0.1, 0.2, 0.5, 0.8], "feather": 0}
    anim = {"masks": {"window": win}, "effects": [
        {"type": "glass_reflection", "id": "glass", "mask": "window", "params": {"tint": "#FFB070"}},
        {"type": "particles", "id": "snow", "mask": "window", "params": {"kind": "snow", "count": 60}},
        {**_pan_cfg(path), "mask": "window"}]}
    eff = build_effects(base, anim, 480, 270, 60, 10, ws)
    assert [e.cfg["id"] for e in eff] == ["valley", "snow", "glass"]  # on top of pan layers and particles
    g = eff[-1]
    # static: the same contribution every frame, cached once
    c0 = g.contrib.copy()
    a, b = g(base.copy(), 0), g(base.copy(), 37)
    assert np.array_equal(a, b) and np.array_equal(g.contrib, c0)
    # flipped: the lamp on the right of the room shows on the LEFT of the glass; screen only brightens
    assert c0[135, 60].mean() > c0[135, 230].mean()
    assert (a >= base - 1e-6).all() and np.abs(a - base)[:, 250:].max() < 1e-6  # nothing outside the mask
    assert c0.max() <= 0.10 + 1e-6                                              # default opacity 0.10
    assert c0[135, 60, 2] > c0[135, 60, 0]                                      # warm tint: more red than blue
    # moving layers behind it still move; the reflection over them does not
    fr = [compose_frame(base, eff, f, 60, anim) for f in (0, 30)]
    assert np.abs(fr[0].astype(int) - fr[1]).max() > 0
    with pytest.raises(ValueError):
        build_effects(base, {"effects": [{**_pan_cfg(path)}, {"type": "glass_reflection", "attach_to": "valley"}]},
                      480, 270, 60, 10, ws)


def test_glass_reflection_blur_is_resolution_independent():
    from app.media.animation.effects import EFFECTS
    prof = []
    for w, h in [(480, 270), (960, 540)]:
        base = _glass_base(w, h)
        e = EFFECTS["glass_reflection"](w, h, 60, 10, {"opacity": 1.0}, np.ones((h, w), np.float32), 1, base)
        row = e.contrib[h // 2, :, 0]
        prof.append(np.interp(np.linspace(0, 1, 200), np.linspace(0, 1, w), row))
    assert np.abs(prof[0] - prof[1]).max() < 0.02


def _one_flake(streak, wind=0.0):
    from app.media.animation.effects import EFFECTS
    w, h = 400, 400
    p = {"kind": "snow", "count": 1, "size": [3, 3], "speed": [120, 120], "sway": 0, "wind": wind, "opacity": 1.0,
         "depth_blur": 0, "streak": streak}
    return EFFECTS["particles"](w, h, 120, 12, p, np.ones((h, w), np.float32), 5, np.zeros((h, w, 3), np.float32))


def test_particle_streak_stretches_along_velocity_and_fades():
    e0, e = _one_flake(0), _one_flake(2.0)
    assert e0.tail_pad == 0 and e.tail_pad > 0
    f = next(f for f in range(120) if 150 < e.positions(f)[1][0] < 350)
    x, y = (float(v[0]) for v in e.positions(f))
    vx, vy = (float(v[0]) for v in e.velocities(f))
    assert abs(vx) < 1e-9 and vy > 0  # falling straight down
    L = 2.0 * vy
    img = e(np.zeros((400, 400, 3), np.float32), f)[..., 0]
    ys, xs = np.nonzero(img > 0.02)
    assert ys.min() < y - 0.7 * L and ys.max() < y + 8     # tail reaches up behind the flake, not ahead
    assert xs.max() - xs.min() < 16                        # only stretched along the velocity
    head, mid, end = (img[int(round(y - t * L)), int(round(x))] for t in (0.0, 0.5, 0.9))
    assert head > mid > end                                # alpha falls off along the streak
    round_ = e0(np.zeros((400, 400, 3), np.float32), f)[..., 0]
    assert (round_ > 0.02).sum() < (img > 0.02).sum()


def test_particle_streak_follows_wind_and_loops_seamlessly(ws):
    import cv2
    from app.media.rendering.render import loop_check
    e = _one_flake(3.0, wind=4000)
    vx, vy = e.velocities(10)
    assert vx[0] > 0 and vy[0] > 0  # tail points up-left, against the motion
    img = ws / "base_streak.png"
    cv2.imwrite(str(img), np.full((90, 160, 3), 30, np.uint8))
    for kind in ("snow", "embers"):
        r = loop_check(None, img, {"effects": [{"type": "particles", "params": {"kind": kind, "streak": 2, "wind": 30}}]},
                       160, 90, 12, 4, ws)
        assert r["seamless"], (kind, r)


def test_qa_treats_glass_reflection_as_static_but_visible(ws):
    res = _qa(ws, [{"type": "glass_reflection", "id": "glass", "mask": {"rect": [0.1, 0.1, 0.5, 0.6], "feather": 0},
                    "params": {"opacity": 0.3}}], tmpname="qa_glass")
    assert _find(res, "Visible: glass")[0]["status"] == "pass"
    assert _find(res, "Seamless loop: glass")[0]["status"] == "pass"
    assert _find(res, "Stays inside its mask: glass")[0]["status"] == "pass"
    assert _find(res, "Areas without effects stay still")[0]["status"] == "pass"  # its area is checked too


# ---------------------------------------------------------------- AI review integration (sections 1-3)

def _params_read_by_code() -> dict:
    """Every params key each effect class reads (p.get / p[...] / self.length), straight from the source."""
    import ast
    from pathlib import Path
    tree = ast.parse(Path("app/media/animation/effects.py").read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        keys = set()
        for n in ast.walk(node):
            target, key = None, None
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.args and isinstance(n.args[0], ast.Constant):
                if n.func.attr == "get":
                    target, key = n.func.value, n.args[0].value
                elif n.func.attr == "length":
                    keys.add(n.args[0].value)
            elif isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant):
                target, key = n.value, n.slice.value
            if target is not None and ((isinstance(target, ast.Name) and target.id in ("p", "params"))
                                       or (isinstance(target, ast.Attribute) and target.attr == "p")):
                keys.add(key)
        out[node.name] = {k for k in keys if isinstance(k, str) and not k.startswith("_")}
    return out


def test_effect_catalog_lists_every_param_the_renderer_reads(client):
    from app.media.animation import effects as fx
    from app.media.animation.catalog import COMMON_PARAMS
    read = _params_read_by_code()
    for t, cls in fx.EFFECTS.items():
        schema = set(cls.PARAMS) | set(COMMON_PARAMS)
        used = set().union(*(read.get(c.__name__, set()) for c in cls.__mro__ if c.__name__ != "object"))
        assert used - {"units"} <= schema, (t, sorted(used - schema))
        assert ("units" in cls.PARAMS) == (t in fx.LENGTH_PARAMS), t  # "units" only where lengths can be px or frac
    cat = client.get("/api/effects").json()
    types = {e["type"]: e for e in cat["effects"]}
    assert set(types) == set(fx.EFFECTS)
    g = types["glass_reflection"]
    assert g["needs_mask"] and g["params"]["opacity"]["default"] == 0.1 and g["params"]["radius"]["unit"] == "frac"
    assert g["not_supported"] and "intensity" in g["params"]
    assert {"grain", "fit", "focus"} <= set(cat["animation"]) and "loop_seconds" in cat["render"]


def test_every_preset_and_default_config_passes_validation():
    from app.media.animation.catalog import validate_animation
    from app.services import scenes
    from app.services.concepts import SEED, default_project_config, template_concept
    assert validate_animation({"effects": [dict(v, id=k) for k, v in scenes.FX.items()]}) == []
    for row in SEED:
        cfg = default_project_config(template_concept(row))
        assert validate_animation(cfg["animation"]) == [], row[0]


def test_config_put_rejects_new_typos_and_bad_values_but_keeps_stored_ones(client):
    from app.models import Project
    pid = _small_project(client, "Rainy Mountain Cabin")
    anim = client.get(f"/api/projects/{pid}").json()["data"]["animation"]
    assert client.put(f"/api/projects/{pid}/config", json={"animation": anim}).status_code == 200  # today's config saves
    eff = anim["effects"][0]
    bad = {**anim, "effects": [{**eff, "params": {**(eff.get("params") or {}), "opactiy": 0.5}}] + anim["effects"][1:]}
    r = client.put(f"/api/projects/{pid}/config", json={"animation": bad})
    assert r.status_code == 422 and "opactiy" in r.json()["detail"] and "/api/effects" in r.json()["detail"]
    snow = {"type": "particles", "id": "snow", "params": {"kind": "snow", "opacity": 3}}
    r = client.put(f"/api/projects/{pid}/config", json={"animation": {**anim, "effects": anim["effects"] + [snow]}})
    assert r.status_code == 422 and "snow.opacity: must be at most 1" in r.json()["detail"]
    r = client.put(f"/api/projects/{pid}/config", json={"animation": {**anim, "effects": anim["effects"] + [{"type": "lava"}]}})
    assert r.status_code == 422 and "unknown effect type 'lava'" in r.json()["detail"]
    # a problem already stored (e.g. from before validation existed) does not block saving; it is reported
    legacy = {**anim, "effects": anim["effects"] + [{"type": "fog", "id": "mist", "params": {"softness": 0.4}}]}
    with session() as db:
        p = db.get(Project, pid)
        p.data = {**p.data, "animation": legacy}
        db.commit()
    r = client.put(f"/api/projects/{pid}/config", json={"animation": legacy})
    assert r.status_code == 200 and r.json()["config_warnings"][0]["param"] == "softness"
    r = client.put(f"/api/projects/{pid}/config", json={"animation": {**legacy, "grain": 0.001}})
    assert r.status_code == 200
    worse = {**legacy, "effects": legacy["effects"][:-1] + [{"type": "fog", "id": "mist", "params": {"softness": 0.4, "density": 9}}]}
    assert client.put(f"/api/projects/{pid}/config", json={"animation": worse}).status_code == 422


def test_frame_preview_post_overrides_crop_scale_without_saving(client):
    import cv2
    pid = _small_project(client, "Rainy Mountain Cabin")
    before = client.get(f"/api/projects/{pid}").json()["data"]
    fx_ids = [e["id"] for e in before["animation"]["effects"]]
    url = f"/api/projects/{pid}/frame-preview"
    dec = lambda r: cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    a = client.post(url, json={"t": 1})
    assert a.status_code == 200 and a.headers["content-type"] == "image/png" and a.headers["x-render-size"] == "320x180"
    full = client.post(url, json={"t": 1, "scale": 1.0, "crop": [0.25, 0.5, 0.75, 1.0], "format": "jpg"})
    assert full.status_code == 200 and dec(full).shape[:2] == (90, 160) and full.headers["content-type"] == "image/jpeg"
    off = client.post(url, json={"t": 1, "overrides": {"effects": {fx_ids[0]: {"enabled": False}}, "grain": 0}})
    add = client.post(url, json={"t": 1, "overrides": {"add_effects": [{"type": "glass_reflection", "id": "glass",
                                                                         "params": {"opacity": 0.5}}]}})
    assert off.status_code == add.status_code == 200
    assert np.abs(dec(a).astype(int) - dec(add)).max() > 0
    assert client.get(f"/api/projects/{pid}").json()["data"] == before  # nothing saved
    assert client.get(f"{url}?t=1").status_code == 200                  # GET unchanged
    bad = [{"t": 1, "overrides": {"effects": {"nope": {"opacity": 1}}}},
           {"t": 1, "overrides": {"effects": {fx_ids[0]: {"opactiy": 1}}}},
           {"t": 1, "overrides": {"speed": 3}},
           {"t": 1, "crop": [0.5, 0.5, 0.4, 0.9]}, {"t": 1, "scale": 2}, {"t": 1, "format": "gif"}]
    for body in bad:
        r = client.post(url, json=body)
        assert r.status_code == 422, (body, r.text)


def test_review_prompt_fills_the_template(client):
    pid = _small_project(client, "Rainy Mountain Cabin")
    r = client.get(f"/api/projects/{pid}/review-prompt?mode=apply")
    assert r.status_code == 200
    text = r.json()["prompt"]
    assert "{{" not in text and f"Project id: {pid}." in text and "MODE: APPLY" in text
    proj = client.get(f"/api/projects/{pid}").json()
    for e in proj["data"]["animation"]["effects"]:
        assert e["id"] in text
    assert "loop 4 s" in text and "Not available yet" in text and "No earlier reviews" in text
    assert "MODE: REVIEW" in client.get(f"/api/projects/{pid}/review-prompt").json()["prompt"]
    assert client.get(f"/api/projects/{pid}/review-prompt?mode=publish").status_code == 422


# ---------------------------------------------------------------- licence evidence per asset (section 9)

def test_license_evidence_patch_fixes_rights_and_refreshes_only_creative_qa(client, ws):
    import cv2
    from app.models import Project
    from app.services import pipeline
    from app.services import workspace as wsp
    pid = _small_project(client, "Rainy Mountain Cabin")
    strip = wsp.project_dir(pid) / "animations" / "strips" / "valley.png"
    strip.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(strip), np.zeros((20, 80, 4), np.uint8))
    with session() as db:
        a = wsp.register(db, strip, kind="pan_strip", project_id=pid, role="selected", provider="licensed_import",
                         license={"name": "custom", "title": "valley.png"}, commercial_ok=None)
        aid = a.id
        p = db.get(Project, pid)
        pipeline.run_creative_qa(db, p)  # as if the final QA had run
        db.commit()
    check = f"Usage rights established: pan_strip #{aid}"
    before = client.get(f"/api/projects/{pid}").json()
    assert any(e["check"] == check for e in before["data"]["qa_creative"]["errors"])

    body = {"tool": "ChatGPT", "source": "user-generated", "commercial_ok": True,
            "evidence_text": "Generated in ChatGPT. OpenAI Terms of Use: the user owns the Output.",
            "evidence_url": "https://openai.com/policies/eu-terms-of-use/"}
    r = client.patch(f"/api/assets/{aid}/license", json=body)
    assert r.status_code == 200, r.text
    res = r.json()
    assert res["evaluation"]["ok"] and res["evaluation"]["commercial"] is True
    assert res["asset"]["commercial_ok"] is True
    lic = res["asset"]["license"]
    assert lic["tool"] == "ChatGPT" and lic["source"] == "user-generated" and lic["name"] == "custom" and lic["title"] == "valley.png"
    assert lic["evidence"] == {"text": body["evidence_text"], "url": body["evidence_url"]}
    assert res["asset"]["meta"]["license_history"][-1]["license"] == {"name": "custom", "title": "valley.png"}
    after = client.get(f"/api/projects/{pid}").json()
    assert not any(e["check"] == check for e in after["data"]["qa_creative"]["errors"])
    # nothing else changes: state, render, metadata, animation
    assert after["state"] == before["state"]
    for k in ("render", "animation", "audio"):
        assert after["data"][k] == before["data"][k]
    assert after["data"].get("metadata") == before["data"].get("metadata")
    # validation
    assert client.patch(f"/api/assets/{aid}/license", json={"evidence_url": "openai.com"}).status_code == 422
    assert client.patch(f"/api/assets/{aid}/license", json={}).status_code == 422
    assert client.patch("/api/assets/999999/license", json={"tool": "x"}).status_code == 404
    # withdrawing commercial use makes the check fail again
    r = client.patch(f"/api/assets/{aid}/license", json={"commercial_ok": False})
    assert not r.json()["evaluation"]["ok"] and r.json()["asset"]["commercial_ok"] is False


def test_license_evidence_does_not_create_a_final_qa(client, ws):
    import cv2
    from app.services import workspace as wsp
    pid = _small_project(client, "Rainy Mountain Cabin")
    f = wsp.project_dir(pid) / "animations" / "strips" / "early.png"
    f.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(f), np.zeros((20, 80, 4), np.uint8))
    with session() as db:
        aid = wsp.register(db, f, kind="pan_strip", project_id=pid, role="selected", provider="licensed_import", license={}).id
        db.commit()
    r = client.patch(f"/api/assets/{aid}/license", json={"commercial_ok": True, "evidence_text": "made by me"})
    assert r.status_code == 200 and r.json()["qa_creative"] is None and r.json()["evaluation"]["ok"]
    assert "qa_creative" not in client.get(f"/api/projects/{pid}").json()["data"]


def test_record_license_cli_checks_project_and_records(client, ws, capsys):
    import cv2
    from app.cli.record_license import main
    from app.models import Asset
    from app.services import workspace as wsp
    pid = _small_project(client, "Rainy Mountain Cabin")
    f = wsp.project_dir(pid) / "animations" / "strips" / "cli.png"
    f.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(f), np.zeros((20, 80, 4), np.uint8))
    with session() as db:
        aid = wsp.register(db, f, kind="pan_strip", project_id=pid, role="selected", provider="licensed_import", license={}).id
    args = [pid, str(aid), "--tool", "ChatGPT", "--source", "user-generated", "--commercial-ok",
            "--evidence-text", "Generated in ChatGPT.", "--evidence-url", "https://openai.com/policies/eu-terms-of-use/"]
    assert main(args + ["--dry-run"]) == 0
    with session() as db:
        assert db.get(Asset, aid).license == {}
    assert main(["sleeping-near-saturn-does-not-exist", str(aid)]) == 1
    assert main(args) == 0
    with session() as db:
        a = db.get(Asset, aid)
        assert a.license["tool"] == "ChatGPT" and a.commercial_ok is True and a.meta["evaluation"]["ok"]
    assert "rights OK" in capsys.readouterr().out


# ---------------------------------------------------------------- linked events (lightning + thunder, fire, sparse)

STORM = {"lightning": {"per_loop": 3, "seed": 7, "distance": "distant"}, "fire": {"per_loop": 10, "seed": 3},
         "log_pop": {"per_loop": 2, "seed": 9}}


def test_event_schedule_same_seed_same_schedule_and_offsets_inside_the_loop():
    from app.media import events as ev
    loop_s = 180.0
    for name, spec in STORM.items():
        a, b = ev.schedule(name, spec, loop_s), ev.schedule(name, dict(spec), loop_s)
        assert a == b and len(a) == spec["per_loop"]
        assert ev.schedule(name, {**spec, "seed": spec["seed"] + 1}, loop_s) != a
        ts = [e["t"] for e in a]
        assert ts == sorted(ts) and min(np.diff(ts)) > 1.0
        kind = ev.kind_of(name, spec)
        d_lo, d_hi = ev.delay_range(spec) if kind == "lightning" else (0, 0)
        for e in a:
            assert 0 < e["t"] and e["t"] + e["delay"] + 2.0 <= loop_s  # flash, delay and fade stay in one cycle
            assert d_lo <= e["delay"] <= d_hi
            if kind == "lightning":
                assert 1 <= len(e["pulses"]) <= 3 and e["pulses"][0] == (0.0, 1.0)
    assert ev.delay_range({"distance": "close"})[1] < ev.delay_range({"distance": "distant"})[0]
    with pytest.raises(ValueError, match="too short"):
        ev.schedule("lightning", {"per_loop": 2, "delay_s": [8, 9]}, 10)
    with pytest.raises(ValueError, match="unknown setting"):
        ev.validate({"events": {"lightning": {"per_loop": 2, "delay": 3}}}, 180)


def test_occurrences_repeat_each_loop_and_do_not_depend_on_chunking():
    from app.media import events as ev
    evs = ev.schedule("lightning", STORM["lightning"], 30.0)
    whole = ev.occurrences(evs, 30.0, 0, 95)
    parts = [o for a in np.arange(0, 95, 0.37) for o in ev.occurrences(evs, 30.0, a, min(95, a + 0.37))]
    assert [round(t, 6) for t, _, _ in whole] == [round(t, 6) for t, _, _ in parts]
    assert len(whole) == 9  # 3 events x cycles 0, 1, 2 (+ delay) inside 95 s
    for t, c, e in whole:
        assert abs(t - (c * 30.0 + e["t"] + e["delay"])) < 1e-9


def _storm_scene(loop_s=30.0):
    return {"events": STORM, "loop_seconds": loop_s}


def test_thunder_follows_the_flash_in_every_cycle_with_varied_sound():
    from app.media.animation.effects import Lightning
    from app.media.mixing.mixer import Channel
    scene = _storm_scene(30.0)
    fps, T = 12, 360
    mask = np.zeros((36, 64), np.float32)
    mask[5:20, 10:40] = 1
    fx = Lightning(64, 36, T, fps, {"_scene": scene}, mask, 1, np.full((36, 64, 3), 0.2, np.float32))
    flash_starts = [f / fps for f, _ in fx.flashes()]
    assert len(flash_starts) == 3
    renders = {}
    for chunk in (48000, 12000):
        ch = Channel({"id": "th", "type": "thunder", "seed": 5, "params": {"link": "lightning"}}, 48000, 1, scene)
        y = np.concatenate([ch.layer.render(chunk) for _ in range(95 * 48000 // chunk)])
        renders[chunk] = (y, ch.layer.fired)
    y, fired = renders[48000]
    assert np.allclose(y, renders[12000][0], atol=1e-6) and fired == renders[12000][1]  # chunking-independent
    assert len(fired) == 9  # 3 flashes x 3 cycles: every thunder belongs to a flash
    d_lo, d_hi = 4.0, 9.0
    for t, cycle, k, name in fired:
        assert name == "lightning"
        lag = (t - cycle * 30.0) - flash_starts[k]
        assert d_lo - 1 / fps <= lag <= d_hi + 1 / fps, (t, lag)
    # visual list and audio list match: one thunder per flash per cycle, same delay every cycle
    lags = {k: {round(t - c * 30.0, 3) for t, c, kk, _ in fired if kk == k} for k in range(3)}
    assert all(len(v) == 1 for v in lags.values())
    # the same event sounds different in each cycle (gain / length / tail vary)
    sr = 48000
    seg = lambda t: y[int(t * sr): int((t + 4) * sr)]
    t0 = fired[0][0]
    a, b = seg(t0), seg(t0 + 30.0)
    assert np.abs(a).max() > 1e-4 and not np.allclose(a, b, atol=1e-4)


def test_thunder_without_link_is_unchanged_and_no_flash_needed():
    from app.media.synthesis.generators import ThunderLayer
    a = ThunderLayer(sr=8000, seed=3, per_minute=6).render(8000 * 30)
    b = ThunderLayer(sr=8000, seed=3, per_minute=6, _scene=_storm_scene()).render(8000 * 30)
    assert np.array_equal(a, b)


def test_fire_glow_and_fire_sound_share_schedule_and_flicker():
    from app.media import events as ev
    from app.media.animation.effects import Glow
    from app.media.mixing.mixer import Channel
    scene = _storm_scene(30.0)
    fps, T = 30, 900
    mask = np.zeros((36, 64), np.float32)
    mask[20:30, 20:40] = 1
    g = Glow(64, 36, T, fps, {"kind": "fire", "link": "fire", "_scene": scene}, mask, 1, np.full((36, 64, 3), 0.2, np.float32))
    fl = ev.Flicker(STORM["fire"], 30.0)
    assert np.allclose(g.sig, fl(np.arange(T) / fps), atol=1e-6)  # same flicker curve as the fire sound
    onsets = np.array(g.bump_onsets()) / fps
    ch = Channel({"id": "fire", "type": "fire", "seed": 2, "params": {"link": "fire"}}, 48000, 1, scene)
    for _ in range(31):
        ch.layer.render(48000)
    loud = [t for t, c, k, n in ch.layer.fired if c == 0]
    assert len(loud) == 10 and len(onsets) == 10
    assert max(abs(a - b) for a, b in zip(sorted(loud), sorted(onsets))) <= 2.0 / fps + 1e-6  # frame rounding + rise
    # unlinked glow is unchanged by the new option
    plain = Glow(64, 36, T, fps, {"kind": "fire"}, mask, 1, np.full((36, 64, 3), 0.2, np.float32))
    assert plain.bumps is None


def _tone_wav(path, seconds=0.4, f=440.0):
    from scipy.io import wavfile
    t = np.arange(int(seconds * 48000)) / 48000
    wavfile.write(path, 48000, (0.3 * np.sin(2 * np.pi * f * t) * np.exp(-t * 8)).astype(np.float32))
    return str(path)


def test_sparse_layer_random_and_linked_samples(ws):
    from app.media.mixing.mixer import Channel
    scene = _storm_scene(30.0)
    samples = [{"path": _tone_wav(ws / "page.wav", f=900), "name": "page turn"},
               {"path": _tone_wav(ws / "pop.wav", f=200), "name": "log pop", "link": "log_pop"}]
    spec = {"id": "occ", "type": "sparse", "seed": 4, "params": {"gap_s": [8, 12], "min_gap_s": 5, "samples": samples}}
    ch = Channel(spec, 48000, 1, scene)
    y = np.concatenate([ch.layer.render(48000) for _ in range(90)])
    names = ch.layer.played
    assert names.count("log pop") == 6  # 2 per loop x 3 loops, at the schedule's offsets
    assert 5 <= names.count("page turn") <= 12  # random gaps of 8-12 s over 90 s
    pops = [(t, c, k) for t, c, k, n in ch.layer.fired]
    from app.media import events as ev
    sched = ev.schedule("log_pop", STORM["log_pop"], 30.0)
    assert sorted(round(t - c * 30.0, 3) for t, c, k in pops) == sorted(round(e["t"], 3) for e in sched for _ in range(3))
    assert np.abs(y).max() > 0.05
    ch2 = Channel({**spec, "seed": 5}, 48000, 1, scene)
    for _ in range(90):
        ch2.layer.render(48000)
    assert [t for t, *_ in ch2.layer.fired] == [t for t, *_ in ch.layer.fired]  # linked: fixed by the schedule


def _storm_qa_anim(ws, lightning_params=None, link="lightning"):
    masks = {"window": {"rect": [0.15, 0.1, 0.55, 0.6], "feather": 0.005}, "hearth": {"rect": [0.72, 0.75, 0.8, 0.85], "feather": 0.01}}
    effects = [{"type": "lightning", "id": "flash", "mask": "window", "params": {"link": link, **(lightning_params or {})}},
               {"type": "glow", "id": "fireglow", "mask": "hearth", "params": {"kind": "fire", "link": "fire"}}]
    return {"effects": effects, "masks": masks, "_scene": {"events": {**STORM, "lightning": {**STORM["lightning"], "seed": 2},
                                                                     "other": {"kind": "lightning", "seed": 99, "distance": "close"}},
                                                          "loop_seconds": 30}}


def test_qa_sync_and_flash_brightness(ws, monkeypatch):
    from app.quality import qa_auto
    render = {"width": 640, "height": 360, "fps": 10, "loop_seconds": 30}
    anim = _storm_qa_anim(ws)
    audio = {"seed": 1, "_scene": anim["_scene"], "layers": [
        {"id": "thunder", "type": "thunder", "seed": 3, "params": {"link": "lightning"}},
        {"id": "fire", "type": "fire", "seed": 4, "params": {"link": "fire"}}]}
    items = qa_auto.sync_items(anim, audio, render, ws)
    th = _find({"items": items}, "Every thunder has its flash: 'lightning'")[0]
    assert th["status"] == "pass" and th["measured"].startswith("3/3"), th
    assert _find({"items": items}, "Every linked sound has its visible bump: 'fire'")[0]["status"] == "pass"
    # the picture flashes on another schedule than the thunder follows: every thunder misses its flash
    bad = qa_auto.sync_items(_storm_qa_anim(ws, link="other"), audio, render, ws)
    miss = _find({"items": bad}, "Every thunder has its flash: 'lightning'")[0]
    assert miss["status"] == "fail" and miss["blocking"]
    # full visual QA: flashes stay under the peak; a hard flash with no ceiling fails
    res = qa_auto.run(_qa_scene(ws), anim, render, ws, ws / "qa_storm", {})
    ok = _find(res, "Flashes do not blow out the frame: flash")[0]
    assert ok["status"] == "pass", ok
    assert _find(res, "Seamless loop: flash")[0]["status"] == "pass"
    assert _find(res, "Visible: flash")[0]["status"] == "pass"
    assert _find(res, "No brightness pumping")[0]["status"] != "fail"
    # even amount 1 / peak 1 stays below 255 (soft ceiling) ...
    strong = qa_auto.run(_qa_scene(ws), _storm_qa_anim(ws, {"amount": 1.0, "peak": 1.0, "color": "#FFFFFF"}), render, ws,
                         ws / "qa_storm_strong", {})
    assert _find(strong, "Flashes do not blow out the frame: flash")[0]["status"] == "pass"
    # ... and a flash that does blow out (plain add, no ceiling) is caught and blocks
    from app.media.animation.effects import Lightning
    monkeypatch.setattr(Lightning, "__call__", lambda self, fr, f: fr + self.area[..., None] * self.curve[f % self.T] * 2)
    hot = qa_auto.run(_qa_scene(ws), anim, render, ws, ws / "qa_storm_hot", {})
    bad = _find(hot, "Flashes do not blow out the frame: flash")[0]
    assert bad["status"] == "fail" and bad["blocking"]


def test_scene_events_validation_hash_and_sample_import(client, ws):
    from app.db import session
    from app.models import Project
    from app.services import state_machine as sm
    pid = _small_project(client, "Rainy Mountain Cabin")
    with session() as db:
        h0 = sm.preview_hash(db.get(Project, pid))
    # projects without events: hash and configs as before (wind-less scene is not attached)
    client.put(f"/api/projects/{pid}/config", json={"scene": {}})
    with session() as db:
        assert sm.preview_hash(db.get(Project, pid)) == h0
    r = client.put(f"/api/projects/{pid}/config", json={"scene": {"events": {"lightning": {"per_loop": 2, "distance": "far"}}}})
    assert r.status_code == 400 and "too short" in r.text  # 4 s loop, thunder up to 14 s later
    r = client.put(f"/api/projects/{pid}/config", json={"scene": {"events": {"log_pop": {"per_loop": 1, "seed": 2, "margin_s": 0.5, "tail_s": 0.2}}}})
    assert r.status_code == 200
    with session() as db:
        assert sm.preview_hash(db.get(Project, pid)) != h0
    lic = {"name": "CC0-1.0", "creator": "test", "source": "https://example.org/pop"}
    with open(_tone_wav(ws / "pop_import.wav", f=250), "rb") as fh:
        r = client.post(f"/api/projects/{pid}/audio/sample-import", files={"file": ("pop.wav", fh, "audio/wav")},
                        data={"license": __import__("json").dumps(lic), "name": "log pop", "link": "log_pop"})
    assert r.status_code == 200, r.text
    layer = next(l for l in client.get(f"/api/projects/{pid}").json()["data"]["audio"]["layers"] if l["type"] == "sparse")
    assert layer["params"]["samples"][0]["link"] == "log_pop" and layer["params"]["samples"][0]["asset_id"] == r.json()["asset"]["id"]
    # sound library: the same sound in another project, with its licence record, without importing it again
    other = next(x["id"] for x in client.get("/api/projects").json() if x["id"] != pid)
    lib = client.get(f"/api/library/sounds?exclude_project={other}").json()
    entry = next(x for x in lib if x["asset_id"] == r.json()["asset"]["id"])
    assert entry["one_off"] and entry["license"] == "CC0-1.0" and entry["project_id"] == pid
    before = client.get(f"/api/projects/{pid}").json()["data"]
    u = client.post(f"/api/projects/{other}/audio/use", json={"asset_id": entry["asset_id"]})
    if u.status_code == 409:  # that project is past editing: the library refuses, as every other change does
        assert "sounds are not added" in u.text
    else:
        assert u.status_code == 200, u.text
        got = client.get(f"/api/projects/{other}").json()
        new = next(x for x in got["assets"] if x["id"] == u.json()["asset"]["id"])
        assert new["license"]["name"] == "CC0-1.0" and new["license"]["copied_from_asset"] == entry["asset_id"] and new["role"] == "sample"
        sparse = next(l for l in got["data"]["audio"]["layers"] if l["id"] == u.json()["layer_id"])
        assert sparse["params"]["samples"][-1]["asset_id"] == new["id"] and f"projects/{other}/" in sparse["params"]["samples"][-1]["path"].replace("\\", "/")
    assert client.get(f"/api/projects/{pid}").json()["data"] == before  # the source project is only read
    assert client.post(f"/api/projects/{pid}/audio/use", json={"asset_id": 999999}).status_code == 404


def test_video_overlay_rect_partly_outside_the_frame_is_clipped(ws):
    """A rect reaching past the frame edge used to crash ("operands could not be broadcast together").
    The clip keeps its full size (same framing) and only its visible part is drawn."""
    import cv2
    from app.media.rendering import ffmpeg as ff
    from app.media.rendering.render import frame_iter, loop_check
    clip = ws / "edge_clip.mp4"
    ff.run(["-y", "-f", "lavfi", "-i", "cellauto=s=160x120:rate=12,format=yuv420p", "-t", "7", "-c:v", "libx264", str(clip)])
    img = ws / "edge_base.png"
    cv2.imwrite(str(img), np.full((90, 160, 3), 40, np.uint8))
    for rect in ([0.6, 0.5, 1.3, 1.2], [-0.25, -0.1, 0.4, 0.5]):
        anim = {"effects": [{"type": "video_overlay", "mask": {"rect": [0, 0, 1, 1], "feather": 0},
                             "params": {"path": "edge_clip.mp4", "rect": rect, "black_point": 0, "suppress": 0}}]}
        fr = next(frame_iter(img, anim, 160, 90, 12, 4, ws, frames=[5])).astype(np.float32)
        changed = np.abs(fr - 40).max(axis=2) > 2
        x0, y0, x1, y1 = (max(0, int(rect[0] * 160)), max(0, int(rect[1] * 90)), min(160, int(rect[2] * 160)), min(90, int(rect[3] * 90)))
        assert changed[y0:y1, x0:x1].mean() > 0.3 and not changed[:, :max(0, x0 - 1)].any()
        assert loop_check(None, img, anim, 160, 90, 12, 4, ws)["seamless"]
    with pytest.raises(ValueError, match="entirely outside"):
        next(frame_iter(img, {"effects": [{"type": "video_overlay", "mask": {"rect": [0, 0, 1, 1]},
                                           "params": {"path": "edge_clip.mp4", "rect": [1.1, 0, 1.5, 1]}}]}, 160, 90, 12, 4, ws))


def test_overlay_cache_publish_keeps_existing_file_and_retries(ws, monkeypatch):
    """Windows: os.replace onto a cache file another process has open raises PermissionError. If the finished file
    is already there (written by a parallel frame-preview), use it; otherwise retry briefly."""
    import os
    from app.media.animation import effects as eff
    out, tmp = ws / "cache_x.u8", ws / "cache_x.u8.1.ab.part"
    out.write_bytes(b"done")
    tmp.write_bytes(b"new")
    monkeypatch.setattr(os, "replace", lambda a, b: (_ for _ in ()).throw(PermissionError("locked")))
    eff._publish_cache_file(tmp, out)  # existing file wins, no error
    assert out.read_bytes() == b"done"
    out.unlink()
    calls = []
    real = os.rename

    def flaky(a, b):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("antivirus has it open")
        real(a, b)
    monkeypatch.setattr(os, "replace", flaky)
    monkeypatch.setattr("time.sleep", lambda s: None)
    eff._publish_cache_file(tmp, out)
    assert out.read_bytes() == b"new" and len(calls) == 3


# ---------------------------------------------------------------- reading-room upgrade: footage, drops, light, sound

def _color_clip(ws, name="halves.mp4", fps=25, secs=6):
    """Left half red, right half blue; brightness ramps 0.3 -> 0.9 over the clip (to see trim and speed)."""
    import subprocess
    w, h = 64, 48
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps),
                          "-i", "-", "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p", str(ws / name)], stdin=subprocess.PIPE)
    for i in range(fps * secs):
        v = 0.3 + 0.6 * i / (fps * secs - 1)
        fr = np.zeros((h, w, 3), np.uint8)
        fr[:, : w // 2, 2] = int(255 * v)
        fr[:, w // 2:, 0] = int(255 * v)
        p.stdin.write(fr.tobytes())
    p.stdin.close()
    p.wait()
    return name


def test_crossfade_cycles_fit_the_loop():
    from app.media.animation.effects import crossfade_period
    for L, X, T in [(750, 30, 5400), (500, 25, 5400), (301, 12, 1800), (97, 6, 360), (700, 30, 5399), (61, 0, 60)]:
        P = crossfade_period(L, X, T)
        assert T % P == 0 and P + X <= L, (L, X, T, P)  # whole cycles per loop, each covered by the clip
        assert crossfade_period(L, X, T) == P


def test_pingpong_is_seamless_and_periodic():
    from app.media.animation.effects import pingpong_pos, pingpong_reps
    for L, T in [(500, 5400), (151, 1800), (40, 360), (900, 600)]:
        reps = pingpong_reps(L, T)
        pos = np.array([pingpong_pos(f, T, reps, L) for f in range(T + 1)])
        assert pos[0] == 0 and pos[T] == 0 and pos.max() <= L - 1 + 1e-9 and pos.min() >= 0
        step = np.abs(np.diff(pos))
        assert step.max() <= 2 * (L - 1) * reps / T + 1e-9  # never jumps: the seam is an ordinary step
        assert abs(step[-1] - step[0]) < 1e-9 or step[-1] <= step.max()


def test_overlay_decode_args_crop_trim_speed_and_old_configs_unchanged():
    from app.media.animation.effects import overlay_decode_args
    inp, vf, extra = overlay_decode_args({}, "c.mp4", 30, 100, 80, 7.0)
    assert inp == ["-i", "c.mp4", "-t", "7.00"] and vf == "fps=30,scale=100:80:force_original_aspect_ratio=increase,crop=100:80" and extra == ""
    inp, vf, extra = overlay_decode_args({"trim": [2, 9.5], "speed": 0.8, "crop": [0.5, 0.25, 1, 0.75], "fps_mode": "blend"},
                                         "c.mp4", 30, 100, 80, 7.0)
    assert inp == ["-ss", "2.000", "-t", "7.500", "-i", "c.mp4", "-t", "7.00"]
    assert vf.split(",")[0].startswith("crop=trunc(iw*0.50000/2)*2:trunc(ih*0.50000/2)*2:trunc(iw*0.50000):trunc(ih*0.25000)")
    assert "setpts=PTS/0.80000" in vf and "framerate=fps=30" in vf and extra
    with pytest.raises(ValueError, match="end > start"):
        overlay_decode_args({"trim": [5, 3]}, "c.mp4", 30, 10, 10, 1)
    with pytest.raises(ValueError, match="crop"):
        overlay_decode_args({"crop": [0.6, 0, 0.4, 1]}, "c.mp4", 30, 10, 10, 1)


def test_overlay_crop_trim_speed_and_frame_blending(ws):
    from app.media.animation.effects import VideoOverlay
    clip = _color_clip(ws)
    mask = np.ones((48, 64), np.float32)
    base = np.zeros((48, 64, 3), np.float32)

    def make(params, T=60, fps=30):
        return VideoOverlay(64, 48, T, fps, {"_abs_path": str(ws / clip), "black_point": 0, "crossfade_s": 0.2, **params},
                            mask, 1, base)
    right = make({"crop": [0.5, 0, 1, 1]})
    fr = right.frames[10].astype(float)
    assert fr[..., 0].mean() > 60 and fr[..., 2].mean() < 10  # only the blue (right) half of the source
    full = make({})
    lum = lambda o, i: float(o.frames[i].astype(float).max(axis=2).mean())
    trimmed = make({"trim": [3, 6]})
    assert lum(trimmed, 0) > lum(full, 0) + 40  # starts 3 s in: brighter
    assert len(trimmed.frames) <= 3 * 30 + 2  # 3 s of source at 30 fps
    slow = make({"speed": 0.5})
    # half speed: brightness climbs half as fast per output frame
    assert (lum(slow, 30) - lum(slow, 0)) < 0.65 * (lum(full, 30) - lum(full, 0))
    import subprocess
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "64x48", "-r", "25",
                          "-i", "-", "-c:v", "libx264", "-qp", "0", str(ws / "bar.mp4")], stdin=subprocess.PIPE)
    for i in range(150):  # a bright bar moving 1 px per source frame
        fr = np.full((48, 64), 30, np.uint8)
        fr[:, 2 + i % 50: 10 + i % 50] = 220
        p.stdin.write(fr.tobytes())
    p.stdin.close()
    p.wait()

    def bar(mode):
        return VideoOverlay(64, 48, 150, 30, {"_abs_path": str(ws / "bar.mp4"), "black_point": 0, "crossfade_s": 0.2,
                                              "fps_mode": mode}, mask, 1, base)
    same = lambda o: int(sum(np.array_equal(o.frames[i], o.frames[i + 1]) for i in range(60)))
    assert same(bar("repeat")) >= 8 and same(bar("blend")) == 0  # 25 -> 30 fps: repeated frames vs blended ones


def test_pingpong_overlay_loop_is_seamless(ws):
    import cv2
    from app.media.rendering.render import loop_check
    clip = _color_clip(ws, "pp.mp4")
    img = ws / "pp_base.png"
    cv2.imwrite(str(img), np.full((48, 64, 3), 20, np.uint8))
    anim = {"effects": [{"type": "video_overlay", "mask": {"rect": [0, 0, 1, 1], "feather": 0},
                         "params": {"path": "pp.mp4", "loop_mode": "pingpong", "black_point": 0, "suppress": 0}}]}
    lc = loop_check(None, img, anim, 64, 48, 30, 7, ws)  # 6 s clip, 7 s loop: does not divide
    assert lc["seamless"], lc


def test_flash_detection_and_clean_trim():
    from app.media.footage import clean_trim, find_glitches, in_range
    rng = np.random.default_rng(1)
    fr = (0.1 + 0.02 * rng.random((500, 36, 64))).astype(np.float32)
    fr[300:302] = 0.95  # white flash at 12.0 s (25 fps), 2 frames
    fr[100] = 0.01  # one black frame at 4.0 s
    g = find_glitches(fr, 25.0)
    kinds = {(x["kind"], x["start_s"]) for x in g}
    assert ("flash", 12.0) in kinds and ("dark", 4.0) in kinds and len(g) == 2
    assert next(x for x in g if x["kind"] == "flash")["ratio"] > 5
    assert clean_trim(20.0, g) == [12.38, 20.0]  # longest stretch away from both (0.3 s margins)
    assert in_range(g, [5, 11]) == [] and len(in_range(g, None)) == 2
    calm = (0.2 + 0.1 * np.sin(np.arange(500) / 25 * 2)[:, None, None] * np.ones((1, 36, 64))).astype(np.float32)
    assert find_glitches(calm, 25.0) == []  # slow brightness changes in footage are not glitches


def test_footage_scan_on_a_real_clip_and_import(ws, client):
    import subprocess
    from app.media import footage
    w, h, fps = 64, 48, 25
    path = ws / "flashy.mp4"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}", "-r", str(fps),
                          "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
    for i in range(fps * 8):
        v = 230 if i == 5 * fps else 25
        p.stdin.write(np.full((h, w), v, np.uint8).tobytes())
    p.stdin.close()
    p.wait()
    sc = footage.scan(path)
    assert [(g["kind"], g["start_s"]) for g in sc["glitches"]] == [("flash", 5.0)] and sc["clean_trim"] == [0.0, 4.7]


def test_window_drops_life_cycle_is_seamless_and_calm():
    from app.media.animation.effects import WindowDrops
    mask = np.zeros((180, 320), np.float32)
    mask[20:160, 40:280] = 1
    base = np.random.default_rng(2).random((180, 320, 3)).astype(np.float32)
    T, fps = 600, 10
    e = WindowDrops(320, 180, T, fps, {"drops_per_minute": 120, "slide_chance": 0.5, "_frame_w": 320}, mask, 4, base)
    assert len(e.drops) == 120 and any(d["slide"] for d in e.drops)
    assert np.array_equal(e(base.copy(), 0), e(base.copy(), T))  # the loop point is the same frame
    alive = [len(e.state(f)) for f in range(0, T, 10)]
    assert min(alive) > 0 and max(alive) < 120  # drops keep forming and fading
    # calm: no drop moves more than ~1 px per frame at this size
    for f in range(0, T, 7):
        a = {id(d): (x, y) for x, y, r, al, d, age in e.state(f)}
        b = {id(d): (x, y) for x, y, r, al, d, age in e.state(f + 1)}
        for k in a.keys() & b.keys():
            assert np.hypot(a[k][0] - b[k][0], a[k][1] - b[k][1]) < 1.5
    out = e(base.copy(), 300)
    assert np.abs(out - base)[mask == 0].max() == 0  # only on the glass
    assert np.abs(out - base).max() > 0.05  # drops are visible (refracted copy, not dots)


def test_camera_returns_exactly_to_the_start_frame():
    from app.media.rendering.render import camera_matrix
    cam = {"zoom": 0.015, "focus": [0.4, 0.6], "drift": 0.5}
    T, w, h = 900, 640, 360
    assert camera_matrix(cam, 0, T, w, h) is None and camera_matrix(cam, T, T, w, h) is None
    assert camera_matrix(None, 100, T, w, h) is None and camera_matrix({"zoom": 0}, 100, T, w, h) is None
    for f in range(1, T, 37):
        M = camera_matrix(cam, f, T, w, h)
        s = M[0, 0]
        assert 1 <= s <= 1.015 + 1e-6
        # corners of the output map inside the image: no edge ever shows
        for x, y in ((0, 0), (w, h), (0, h), (w, 0)):
            sx, sy = (x - M[0, 2]) / s, (y - M[1, 2]) / s
            assert -0.5 <= sx <= w + 0.5 and -0.5 <= sy <= h + 0.5
    from app.media.animation.catalog import validate_animation
    assert validate_animation({"effects": [], "camera": {"zoom": 0.05}})[0]["param"] == "zoom"
    assert validate_animation({"effects": [], "camera": cam}) == []


def test_glow_follows_footage_brightness(ws):
    from app.media.animation.effects import Glow, VideoOverlay
    clip = _color_clip(ws, "ramp.mp4")
    mask = np.zeros((48, 64), np.float32)
    mask[10:40, 10:50] = 1
    base = np.full((48, 64, 3), 0.2, np.float32)
    ov = VideoOverlay(64, 48, 150, 25, {"_abs_path": str(ws / clip), "black_point": 0, "crossfade_s": 0.4}, mask, 1, base)
    ov.cfg = {"id": "footage_1"}
    g = Glow(64, 48, 150, 25, {"kind": "fire", "follows": "footage_1", "follow_smooth_s": 0}, mask, 1, base)
    g.follow(ov)
    lum = ov.luminance_curve()
    assert np.corrcoef(lum, g.sig)[0, 1] > 0.99 and abs(float(g.sig.max())) <= 1.0 + 1e-6


def test_dust_only_shows_in_the_light():
    from app.media.animation.effects import Particles
    W, H = 200, 120
    full = np.ones((H, W), np.float32)
    lit = np.zeros((H, W), np.float32)
    lit[:, :60] = 1
    base = np.zeros((H, W, 3), np.float32)
    p = {"kind": "dust", "count": 400, "speed": [5, 10], "opacity": 1.0, "_frame_w": W, "_mask_lit_by": lit, "lit_min": 0.0}
    e = Particles(W, H, 120, 12, p, full, 3, base)
    out = e(base.copy(), 30).max(axis=2)
    assert out[:, :50].mean() > 10 * out[:, 90:].mean()


def test_lightning_new_params_off_by_default_and_spill_from_the_window():
    from app.media.animation.effects import Lightning
    scene = {"events": {"lightning": {"per_loop": 2, "seed": 3, "distance": "close", "margin_s": 1.0}}, "loop_seconds": 20}
    W, H, fps, T = 160, 90, 10, 200
    win = np.zeros((H, W), np.float32)
    win[10:50, 100:150] = 1
    floor = np.zeros((H, W), np.float32)
    floor[60:90, :] = 1
    base = np.full((H, W, 3), 0.15, np.float32)
    a = Lightning(W, H, T, fps, {"_scene": scene, "spill": 0.3}, win, 1, base)
    b = Lightning(W, H, T, fps, {"_scene": scene, "spill": 0.3, "shape": 0, "clouds": 0, "glint": 0, "min_pulses": 1}, win, 1, base)
    pk = a.flashes()[0][1]
    assert np.array_equal(a(base.copy(), pk), b(base.copy(), pk))
    s = Lightning(W, H, T, fps, {"_scene": scene, "spill": 0.3, "spill_mask": "floor", "_mask_spill_mask": floor,
                                 "shape": 0.8, "clouds": 0.5, "min_pulses": 3}, win, 1, base)
    out = s(base.copy(), s.flashes()[0][1]) - base
    assert out[70:90, 100:150].mean() > out[70:90, 0:30].mean() * 2  # floor nearest the window gets the light
    assert out[20:30, 0:60].max() < 1e-6  # wall away from the window and outside the spill mask: none
    w = out[12:48, 102:148].mean(axis=2)
    assert w.std() > 0.01  # uneven over the sky, not one even lift
    assert all(len(e["pulses"]) >= 3 for e in s.events)


def test_forced_rare_sounds_in_previews_only(ws):
    from app.media.mixing.mixer import Channel, stream
    samples = [{"path": _tone_wav(ws / "owl.wav", f=500), "name": "owl"}, {"path": _tone_wav(ws / "tick.wav", f=1500), "name": "tick"}]
    spec = {"id": "occ", "type": "sparse", "seed": 5, "params": {"per_hour": 2, "min_gap_s": 20, "samples": samples}}
    th = {"id": "th", "type": "thunder", "seed": 2, "params": {"per_minute": 0.01}}
    cfg = {"layers": [spec, th], "seed": 1, "fade_in_s": 0, "fade_out_s": 0}
    plain = np.concatenate(list(stream(cfg, 60, 48000)))
    st = {}
    forced = np.concatenate(list(stream(cfg, 60, 48000, force_s=60, stats=st)))
    names = sorted((f["layer"], f["name"]) for f in st["forced"])
    assert names == [("occ", "owl"), ("occ", "tick"), ("th", "thunder")]
    assert all(10 <= f["t"] <= 45 for f in st["forced"])
    assert np.abs(forced - plain).max() > 0.01  # they are audible in the preview
    # nothing else changes: before the first forced sound the preview equals the final
    first = int(min(f["t"] for f in st["forced"]) * 48000)
    assert np.array_equal(forced[:first], plain[:first])
    ch = Channel(spec, 48000, 1, None, force_s=60)
    for _ in range(60):
        ch.layer.render(48000)
    assert sorted(ch.layer.played) == ["owl", "tick"]
    # a sound that does occur naturally is not forced again (seed 4 plays the owl by itself in this minute)
    st2 = {}
    list(stream({"layers": [{**spec, "seed": 4}], "seed": 1}, 60, 48000, force_s=60, stats=st2))
    assert [f["name"] for f in st2["forced"]] == ["tick"]


def test_stereo_check_names_the_leaning_layer_and_auto_centre_math(ws):
    from scipy.io import wavfile
    from app.quality.audio_check import stereo_balance
    from app.services.pipeline import pan_for_centre
    t = np.arange(48000 * 6) / 48000
    x = np.sin(2 * np.pi * 120 * t) * 0.2
    wavfile.write(ws / "lean.wav", 48000, np.stack([x * 1.53, x], 1).astype(np.float32))  # ~3.7 dB left
    b = stereo_balance(ws / "lean.wav")
    assert 3.6 < b < 3.8
    new = pan_for_centre(0.0, b)
    th = (new + 1) * np.pi / 4
    assert abs(b + 20 * np.log10(np.cos(th) / np.sin(th))) < 0.05 and new > 0  # moved right until it measures 0 dB
    assert pan_for_centre(0.3, 0.0) == 0.3


def test_sample_pan_and_position_from_the_picture(ws):
    from app.media.mixing.mixer import Channel
    smp = [{"path": _tone_wav(ws / "a.wav"), "name": "a", "position": "hearth"}, {"path": _tone_wav(ws / "b.wav"), "name": "b", "pan": [-0.3, -0.3]}]
    ch = Channel({"id": "o", "type": "sparse", "seed": 1, "params": {"samples": smp}}, 48000, 1, None, positions={"hearth": 0.6})
    assert ch.layer.pan_range(smp[0]) == (0.5, 0.7) and ch.layer.pan_range(smp[1]) == (-0.3, -0.3)
    assert ch.layer.pan_range({"name": "c"}) == (-0.6, 0.6)  # old default
    th = Channel({"id": "t", "type": "thunder", "seed": 1, "params": {"position": "window"}}, 48000, 1, None, positions={"window": -0.5})
    assert th.layer.pan_range() == (-0.7, -0.3)
    assert Channel({"id": "t", "type": "thunder", "seed": 1, "params": {}}, 48000, 1, None).layer.pan_range() == (-0.6, 0.6)


def test_inpaint_keeps_everything_outside_the_mask(ws):
    from app.services.pipeline import composite_inpaint
    orig = np.random.default_rng(1).integers(0, 255, (60, 80, 3), np.uint8)
    res = np.full((120, 160, 3), 200, np.uint8)  # ComfyUI may return another size
    m = np.zeros((60, 80), np.float32)
    m[20:40, 30:50] = 1
    m[19, 30:50] = 0.5
    out = composite_inpaint(orig, res, m)
    assert np.array_equal(out[m == 0], orig[m == 0]) and (out[25:35, 35:45] == 200).all()


def test_inpaint_job_with_a_fake_comfyui(ws, client, monkeypatch):
    import cv2
    from app.providers.image import comfyui
    from app.services import pipeline
    pid = _small_project(client, "Rainy Mountain Cabin")
    img = ws / "inp.png"
    cv2.imwrite(str(img), np.full((90, 160, 3), 60, np.uint8))
    r = client.post(f"/api/projects/{pid}/images/import", files={"file": ("inp.png", img.read_bytes(), "image/png")},
                    data={"license": json.dumps({"name": "user-owned"})})
    aid = r.json()["id"]
    calls = {}

    def handler(req: httpx.Request):
        if req.url.path == "/upload/image":
            calls.setdefault("uploads", 0)
            calls["uploads"] += 1
            return httpx.Response(200, json={"name": f"up{calls['uploads']}.png", "subfolder": "", "type": "input"})
        if req.url.path == "/prompt":
            calls["wf"] = json.loads(req.content)["prompt"]
            return httpx.Response(200, json={"prompt_id": "abc12345"})
        if req.url.path.startswith("/history"):
            return httpx.Response(200, json={"abc12345": {"outputs": {"9": {"images": [{"filename": "o.png"}]}}}})
        ok, buf = cv2.imencode(".png", np.full((90, 160, 3), 220, np.uint8))
        return httpx.Response(200, content=buf.tobytes())
    real = comfyui.inpaint
    monkeypatch.setattr(comfyui, "inpaint", lambda *a, **k: real(*a, **k, transport=httpx.MockTransport(handler)))
    with session() as db:
        settings_store.put(db, "providers", {"comfyui_inpaint_workflow": json.dumps(
            {"1": {"inputs": {"image": "{{image}}", "mask": "{{mask}}", "text": "{{prompt}}", "seed": "{{seed}}"}}})})
    class Ctx:
        def progress(self, *a): pass
    res = pipeline.job_inpaint_image(Ctx(), pid, {"asset_id": aid, "mask": {"rect": [0.5, 0.5, 0.75, 0.75], "feather": 0},
                                                 "prompt": "a plain book page", "seed": 7})
    assert calls["uploads"] == 2 and calls["wf"]["1"]["inputs"] == {"image": "up1.png", "mask": "up2.png", "text": "a plain book page", "seed": 7}
    from app.models import Asset
    with session() as db:
        a = db.get(Asset, res["asset_id"])
        assert a.meta["inpainted_from"] == aid and a.meta["inpaint"]["prompt"] == "a plain book page" and a.role == "candidate"
        out = cv2.imread(str(ws / a.path))
        assert (out[:40, :] == 60).all() and (out[50:60, 85:115] == 220).all()
        assert db.get(Asset, aid) is not None  # the original stays


def test_cancelled_overlay_decode_leaves_no_part_file_and_handles(ws, monkeypatch):
    """D2: a job cancelled while a clip is being decoded kills ffmpeg, closes its pipes and removes its .part file."""
    from app.media.animation import effects as eff
    clip = _color_clip(ws, "cancel.mp4")
    real = eff._publish_cache_file

    def boom(tmp, out, tries=5):
        assert tmp.exists() and tmp.name.endswith(".part")
        raise KeyboardInterrupt("cancelled")
    monkeypatch.setattr(eff, "_publish_cache_file", boom)
    mask = np.ones((48, 64), np.float32)
    with pytest.raises(KeyboardInterrupt):
        eff.VideoOverlay(64, 48, 60, 30, {"_abs_path": str(ws / clip), "crossfade_s": 0.2}, mask, 1, np.zeros((48, 64, 3), np.float32))
    cache = ws / "cache" / "overlays"
    assert not list(cache.glob("*.part"))
    monkeypatch.setattr(eff, "_publish_cache_file", real)
    o = eff.VideoOverlay(64, 48, 60, 30, {"_abs_path": str(ws / clip), "crossfade_s": 0.2}, mask, 1, np.zeros((48, 64, 3), np.float32))
    assert len(o.frames) > 30


def test_sync_check_with_a_glow_that_follows_footage(ws):
    """Regression: the sync check builds only the linked effects; a glow that follows a footage overlay must not fail it."""
    from app.quality import qa_auto
    render = {"width": 640, "height": 360, "fps": 10, "loop_seconds": 30}
    anim = _storm_qa_anim(ws)
    anim["effects"][1]["params"]["follows"] = "footage_9"
    anim["effects"].append({"type": "video_overlay", "id": "footage_9", "mask": "hearth", "params": {"path": "missing.mp4"}})
    audio = {"seed": 1, "_scene": anim["_scene"], "layers": [{"id": "fire", "type": "fire", "seed": 4, "params": {"link": "fire"}}]}
    items = qa_auto.sync_items(anim, audio, render, ws)
    assert _find({"items": items}, "Every linked sound has its visible bump: 'fire'")[0]["status"] == "pass"


def _slide_clip(ws, name, fps, n, period=None, grain=0):
    """Lossless clip: a smooth texture sliding exactly 1 px per source frame (every true frame step is equal).
    With `period`, the texture repeats every `period` px, so frame k + period equals frame k."""
    import subprocess
    import cv2
    w, h, width = 96, 32, period or (n + 96)
    noise = np.random.default_rng(3).random((h, width))
    kx = np.exp(-0.5 * (np.fft.fftfreq(width) * width / (width / (2 * np.pi * 2.5))) ** 2)  # circular blur: wraps seamlessly
    tex = cv2.GaussianBlur(np.real(np.fft.ifft(np.fft.fft(noise, axis=1) * kx, axis=1)).astype(np.float32), (0, 0), 0.1, 2.5)
    tex = ((tex - tex.min()) / (tex.max() - tex.min()) * 230 + 10).astype(np.uint8)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}", "-r", str(fps),
                          "-i", "-", "-c:v", "ffv1", str(ws / name)], stdin=subprocess.PIPE)
    rng = np.random.default_rng(5)
    for k in range(n):
        fr = np.take(tex, np.arange(k, k + w) % width, axis=1)
        if grain:  # film grain: new in every frame, like real footage
            fr = np.clip(fr + rng.normal(0, grain, fr.shape), 0, 255).astype(np.uint8)
        p.stdin.write(fr.tobytes())
    p.stdin.close()
    p.wait()
    return str(ws / name)


def _loop_steps(o):
    fr = [o._loop_frame(f % o.P) for f in range(o.T)]
    return fr, np.array([np.abs(fr[(f + 1) % o.T] - fr[f]).mean() for f in range(o.T)])


def test_overlay_frame_steps_at_wrap_and_turnarounds(ws):
    """Rendered over a full loop, the step at the master loop point (T-1 -> 0) and at every pingpong turnaround is a
    normal step: no skipped and no repeated frame, in crossfade, pingpong (speed != 1, blend) and native mode."""
    from app.media.animation.effects import VideoOverlay, crossfade_period
    mask, base = np.ones((32, 96), np.float32), np.zeros((32, 96, 3), np.float32)
    ov = lambda T, prm: VideoOverlay(96, 32, T, 30, {"black_point": 0, **prm}, mask, 1, base)

    # crossfade: the clip repeats every P frames, so tail and head blend identical pictures and every step is equal;
    # a blend that is off by one frame (or a period that does not fit the loop) makes some steps uneven
    P = crossfade_period(200, 15, 360)
    o = ov(360, {"_abs_path": _slide_clip(ws, "cf.mkv", 30, 200, period=P), "crossfade_s": 0.5})
    assert (o.P, o.X) == (P, 15) and 360 % P == 0
    fr, d = _loop_steps(o)
    raw = lambda i: np.asarray(o.frames[i], np.float32) / 255
    assert all(np.abs(fr[f] - raw(f % P)).max() < 2 / 255 for f in range(360))  # exactly clip frame f mod P, also mid-fade
    assert 0.85 <= d[-1] / np.median(d) <= 1.15 and 0.85 <= d.min() / np.median(d)

    # native loop (crossfade_s 0): a clip of exactly one loop that continues into its own start
    o = ov(300, {"_abs_path": _slide_clip(ws, "native.mkv", 30, 300, period=300), "crossfade_s": 0})
    fr, d = _loop_steps(o)
    assert o.P == 300 and all(np.array_equal(fr[f], np.asarray(o.frames[f], np.float32) / 255) for f in (0, 1, 298, 299))
    assert 0.85 <= d[-1] / np.median(d) <= 1.15

    # crossfade from 29.97 fps with frame blending: the wrap is an ordinary step
    o = ov(900, {"_abs_path": _slide_clip(ws, "cf2997.mkv", "30000/1001", 690), "crossfade_s": 1.0, "fps_mode": "blend"})
    _, d = _loop_steps(o)
    assert 0.85 <= d[-1] / np.median(d) <= 1.2, d[-1] / np.median(d)

    # pingpong from 25 fps, trimmed, at speed 0.9 with frame blending: two round trips in the loop
    o = ov(900, {"_abs_path": _slide_clip(ws, "pp25.mkv", 25, 300), "loop_mode": "pingpong", "trim": [1, 9],
                 "speed": 0.9, "fps_mode": "blend"})
    fr, d = _loop_steps(o)
    med = np.median(d)
    assert o.reps == 2
    for t in (0, 225, 450, 675):  # wraps to the clip start (0, 450) and turnarounds at its end (225, 675)
        assert 0.85 <= d[t - 1] / med <= 1.15 and 0.85 <= d[t] / med <= 1.15, (t, d[t - 1] / med, d[t] / med)
        for k in (1, 2, 3):  # ... f2, f1, f0, f1, f2 ...: the motion mirrors exactly around each reversal
            assert np.abs(fr[(t - k) % 900] - fr[t + k]).max() < 1e-6, (t, k)
    assert d.min() / med > 0.8  # never a held frame anywhere in the loop


def test_pingpong_on_grainy_footage_has_no_jump_at_the_loop_point(ws):
    """Grain is new in every frame, so a blend of two frames is softer than a whole one. The loop point and the
    turnaround must not be the only sharp steps of the trip (they measured 2.1-2.5x the median before)."""
    from app.media.animation.effects import VideoOverlay
    mask, base = np.ones((32, 96), np.float32), np.zeros((32, 96, 3), np.float32)
    ov = lambda T, prm: VideoOverlay(96, 32, T, 30, {"black_point": 0, "loop_mode": "pingpong", **prm}, mask, 1, base)

    # a trip one frame longer than the clip (stretch 0.998): whole clip frames, never a blend of two
    o = ov(900, {"_abs_path": _slide_clip(ws, "grain30.mkv", 30, 451, grain=14)})
    assert o.whole and o.reps == 1
    fr, d = _loop_steps(o)
    med = np.median(d)
    pos = [o.source_pos(f) for f in range(900)]
    assert all(p == int(p) for p in pos) and max(pos) == 449 and pos[0] == 0
    assert all(np.array_equal(fr[f], np.asarray(o.frames[int(pos[f])], np.float32) / 255) for f in (0, 1, 200, 449, 450, 451, 899))
    for t in (0, 450):
        assert 0.85 <= d[t - 1] / med <= 1.15 and 0.85 <= d[t] / med <= 1.15, (t, d[t - 1] / med, d[t] / med)
        assert all(np.array_equal(fr[(t - k) % 900], fr[t + k]) for k in (1, 2, 3))  # still mirrors exactly
    assert int((d < 0.05 * med).sum()) == 2  # the one missing frame per half trip is shown twice, mid-trip
    # a clip a little longer than the trip: its tail is left out, no frame is shown twice
    o = ov(900, {"_abs_path": _slide_clip(ws, "grain30b.mkv", 30, 456, grain=14)})
    _, d = _loop_steps(o)
    assert o.whole and o.Lp == 451 and d.min() > 0.85 * np.median(d) and d[-1] <= 1.15 * np.median(d)
    # far from the clip's own speed the frames are still blended (smooth slow motion)
    o = ov(900, {"_abs_path": _slide_clip(ws, "grain30c.mkv", 30, 300, grain=14)})
    assert not o.whole and o.source_pos(100) != int(o.source_pos(100))

    # frame blending from 25 fps: the decoder's first step is a whole source frame; the trip must not turn on it
    o = ov(900, {"_abs_path": _slide_clip(ws, "grain25.mkv", 25, 400, grain=14), "fps_mode": "blend", "trim": [1, 14.5], "speed": 0.9})
    raw = lambda i: np.asarray(o.frames[i], np.float32)
    first = [float(np.abs(raw(i + 1) - raw(i)).mean()) for i in range(40)]
    assert o.first == 1 and first[0] > 1.2 * np.median(first)  # why: an unblended step at the very start
    _, d = _loop_steps(o)
    assert d[-1] <= np.percentile(d, 90) * 1.1 and d[0] <= np.percentile(d, 90) * 1.1, (d[-1] / np.median(d), np.percentile(d, 90) / np.median(d))


def test_loop_variations_keep_picture_and_sound_together(ws):
    from app.media import events as ev
    from app.media.rendering.render import frame_iter, loop_check
    from app.quality import qa_auto
    spec = {"per_loop": 3, "seed": 2, "distance": "close"}
    base = ev.schedule("lightning", spec, 30)
    assert ev.schedule("lightning", spec, 30, 0) == base  # variation 1 is the schedule projects already have
    other = ev.schedule("lightning", spec, 30, 1)
    assert [e["t"] for e in other] != [e["t"] for e in base] and len(other) == 3
    assert all(4 <= e["t"] and e["t"] + e["delay"] + 2 <= 30 - 4 + 1e-6 for e in other)  # still clear of the seam
    scene = {"events": {"lightning": spec}, "variations": 3, "loop_seconds": 30}
    per = ev.per_variant(scene, "lightning", 30)
    occ = ev.occurrences(per[0], 30, 0, 150, variants=per)
    assert len(occ) == 15
    for t, c, e in occ:
        assert e in per[c % 3] and abs(t - (c * 30 + e["t"] + e["delay"])) < 1e-9
    assert ev.occurrences(base, 30, 0, 60) == ev.occurrences(base, 30, 0, 60, variants=[base])
    # config: validated, and old scenes are untouched
    ev.validate({"events": {"lightning": spec}}, 30)
    for bad in ({"events": {"lightning": spec}, "variations": 0}, {"events": {"lightning": spec}, "variations": 2.5},
                {"variations": 3}):
        with pytest.raises(ValueError):
            ev.validate(bad, 30)
    assert ev.for_variant({"effects": []}, 2) == {"effects": []}
    # picture: other moments per variation, and every join between variations is seamless
    anim = _storm_qa_anim(ws)
    anim["_scene"]["variations"] = 3
    img = _qa_scene(ws)
    f = int(np.ceil(ev.schedule("lightning", anim["_scene"]["events"]["lightning"], 30, 1)[0]["t"] * 10))
    a, b = (np.stack(list(frame_iter(img, ev.for_variant(anim, v), 160, 90, 10, 30, ws, frames=[f, f + 1])))
            for v in (0, 1))
    assert np.abs(a.astype(int) - b).max() > 20
    lc = loop_check(None, img, anim, 160, 90, 10, 30, ws, variants=3)
    assert lc["seamless"] and lc["variations"] == 3, lc
    # QA: every thunder of every variation has its flash
    audio = {"seed": 1, "_scene": anim["_scene"], "layers": [
        {"id": "thunder", "type": "thunder", "seed": 3, "params": {"link": "lightning"}},
        {"id": "fire", "type": "fire", "seed": 4, "params": {"link": "fire"}}]}
    items = qa_auto.sync_items(anim, audio, {"width": 640, "height": 360, "fps": 10, "loop_seconds": 30}, ws)
    th = _find({"items": items}, "Every thunder has its flash: 'lightning'")[0]
    assert th["status"] == "pass" and th["measured"].startswith("9/9") and "3 loop variations" in th["measured"], th
    assert _find({"items": items}, "Every linked sound has its visible bump: 'fire'")[0]["status"] == "pass"


def test_master_with_variations_is_n_loops_long(ws):
    from app.media.rendering import ffmpeg as ff
    from app.media.rendering.render import render_master
    anim = _storm_qa_anim(ws)
    anim["_scene"] = {**anim["_scene"], "variations": 2, "loop_seconds": 4, "events": {"fire": {"per_loop": 2, "seed": 1}}}
    anim["effects"] = anim["effects"][1:]
    out = ws / "var_master.mp4"
    info = render_master(_qa_scene(ws), anim, out, w=160, h=90, fps=10, loop_s=4, workspace=ws, variants=2)
    assert info["frames"] == 80 and abs(float(ff.probe(out)["format"]["duration"]) - 8.0) < 0.11


def test_lit_dust_is_judged_where_the_light_falls(ws):
    """Dust with lit_by is drawn at lit_min outside the light on purpose. The check must not fail it for the motes
    in the dark, and when it is too faint it names what takes the brightness away."""
    masks = {"lamp": {"rect": [0.3, 0.2, 0.7, 0.8], "feather": 0.02}}
    glow = {"type": "glow", "id": "lamp_glow", "mask": "lamp", "params": {"kind": "candle", "amount": 0.2, "radius": 0.05}}
    dust = lambda **prm: {"type": "particles", "id": "dust", "mask": None,
                          "params": {"kind": "dust", "count": 600, "size": [2, 4], "lit_by": "glow", "lit_min": 0.02, **prm}}
    r = _qa(ws, [glow, dust(opacity=1.0, depth_blur=0.3)], masks, "qa_dust1")
    it = _find(r, "Visible: dust")[0]
    assert it["status"] == "pass" and "in the light" in it["measured"], it  # most motes are in the dark: the old median failed
    r = _qa(ws, [glow, dust(opacity=0.004)], masks, "qa_dust2")
    it = _find(r, "Visible: dust")[0]
    assert it["status"] == "fail" and "depth_blur 1.2" in it["detail"] and "lit_min 0.02" in it["detail"], it
    # dust that is not lit by anything is judged as before, over all motes
    it = _find(_qa(ws, [dust(opacity=1.0, depth_blur=0.3, lit_by=None)], {}, "qa_dust3"), "Visible: dust")[0]
    assert it["status"] == "pass" and "in the light" not in it["measured"], it


def test_light_rays_may_leave_their_mask(ws):
    """Light rays fall from the window into the room: containment is n/a for them, as for a fire glow."""
    from app.quality import qa_auto
    masks = {"window": {"rect": [0.2, 0.1, 0.4, 0.4], "feather": 0}}
    rays = {"type": "light_rays", "id": "window_rays", "mask": "window", "params": {"angle": 45, "length": 0.4, "strength": 0.3}}
    it = _find(_qa(ws, [rays], masks, "qa_rays"), "Stays inside its mask: window_rays")[0]
    assert (it["status"], it["blocking"], it["detail"]) == ("n/a", False, "Light falling into the room is intended"), it
    # results stored before this rule: re-evaluated without rendering; other failures stay
    old = lambda eff: qa_auto._item("containment", f"Stays inside its mask: {eff}", "fail", "58296 px (53.1%)", "<= 2% of its area",
                                    None, blocking=True, effect=eff)
    qa = {"items": [old("window_rays"), old("rain")], "visual_items": [old("window_rays"), old("rain")], "blocking": True}
    changed = qa_auto.reevaluate(qa, {"effects": [rays, {"type": "particles", "id": "rain"}]})
    assert len(changed) == 1 and "window_rays" in changed[0]
    for key in ("items", "visual_items"):
        assert qa[key][0]["status"] == "n/a" and not qa[key][0]["blocking"] and qa[key][1]["status"] == "fail"
    assert qa["blocking"]  # the rain still blocks
    qa = {"items": [old("window_rays")], "blocking": True}
    assert qa_auto.reevaluate(qa, {"effects": [rays]}) and not qa["blocking"] and not qa_auto.reevaluate(qa, {"effects": [rays]})


def test_snapshots_undo_duplicate_and_version(client):
    pid = next(p["id"] for p in client.get("/api/projects").json() if p["name"] == "Desert Observatory")
    proj = client.get(f"/api/projects/{pid}").json()
    anim, state = proj["data"]["animation"], proj["state"]
    assert client.post(f"/api/projects/{pid}/snapshots", json={"name": "good one"}).status_code == 200
    changed = {**anim, "grain": 0.004}
    assert client.put(f"/api/projects/{pid}/config", json={"animation": changed}).status_code == 200
    snaps = client.get(f"/api/projects/{pid}/snapshots").json()
    good = next(s for s in snaps if s["name"] == "good one")
    assert not good["auto"] and good["effects"] == len(anim.get("effects", []))
    r = client.post(f"/api/projects/{pid}/snapshots/restore", json={"file": good["file"]})
    assert r.status_code == 200 and r.json()["data"]["animation"] == anim
    after = client.get(f"/api/projects/{pid}/snapshots").json()
    assert any(s["name"] == "before restoring a snapshot" for s in after)  # the restore itself can be undone
    assert client.post(f"/api/projects/{pid}/snapshots/restore", json={"file": "../../nope.json"}).status_code == 404
    # duplicate: a new project with the same settings; the original keeps its state
    d = client.post(f"/api/projects/{pid}/duplicate")
    assert d.status_code == 200, d.text
    copy = client.get(f"/api/projects/{d.json()['id']}").json()
    assert copy["data"]["animation"].get("effects") == anim.get("effects") and copy["id"] != pid
    assert not [a for a in copy["approvals"] if a["stage"] in ("preview", "final", "publish")]
    assert client.get(f"/api/projects/{pid}").json()["state"] == state
    assert client.post(f"/api/projects/{pid}/duplicate").json()["id"] != d.json()["id"]
    v = client.get("/api/version").json()
    assert v.get("commit") and "behind" not in v  # no network unless asked


def test_diagnostic_export_has_settings_frames_and_no_private_paths(client):
    import io
    import zipfile
    from app.services import workspace as wsp
    pid = next(p["id"] for p in client.get("/api/projects").json() if p["name"] == "Desert Observatory")
    before = client.get(f"/api/projects/{pid}").json()
    r = client.get(f"/api/projects/{pid}/diagnostic")
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    z = zipfile.ZipFile(io.BytesIO(r.content))
    names = z.namelist()
    assert {"settings.json", "checks.json", "info.json", "image.jpg"} <= set(names) and sum(n.startswith("frame_") for n in names) == 3
    assert not [n for n in names if n.endswith((".mp4", ".wav", ".mov"))]
    text = "".join(z.read(n).decode() for n in names if n.endswith(".json"))
    assert str(wsp.ws().resolve()) not in text and json.loads(z.read("settings.json"))["animation"] == before["data"]["animation"]
    after = client.get(f"/api/projects/{pid}").json()
    assert after["state"] == before["state"] and after["data"] == before["data"]  # read-only


def test_effect_clip_is_a_full_resolution_crop_and_changes_nothing(client):
    from app.workers.queue import claim_next
    from app.workers.worker import run_one
    pid = next(p["id"] for p in client.get("/api/projects").json() if p["name"] == "Desert Observatory")
    before = client.get(f"/api/projects/{pid}").json()
    eff = before["data"]["animation"]["effects"][0]["id"]
    assert client.post(f"/api/projects/{pid}/effect-clip", json={"effect": "nope"}).status_code == 404
    assert client.post(f"/api/projects/{pid}/effect-clip", json={"effect": eff, "start": 1}).status_code == 200
    assert run_one(claim_next()) == "done"
    after = client.get(f"/api/projects/{pid}").json()
    clip = [a for a in after["assets"] if a["kind"] == "effect_clip"]
    assert len(clip) == 1 and clip[0]["meta"]["effect"] == eff and clip[0]["width"] <= before["data"]["render"]["width"]
    assert after["state"] == before["state"] and after["data"] == before["data"]


def test_qa_looks_at_a_rare_detail_during_its_moment(ws):
    """A living detail draws nothing most of the time: QA judges it at its moments, and it stays in its mask."""
    masks = {"branch": {"rect": [0.3, 0.1, 0.6, 0.9], "feather": 0}}
    snow = {"type": "living_detail", "id": "snowfall", "mask": "branch", "seed": 3,
            "params": {"kind": "snow_from_branch", "pivot": [0.45, 0.2], "duration_s": 2, "amount": 200}}
    res = _qa(ws, [snow], masks, "qa_detail")
    mine = [i for i in res["items"] if i.get("effect") == "snowfall" or "snowfall" in i["check"]]
    assert mine and not [i for i in mine if i["status"] == "fail"], mine
    assert _find(res, "Stays inside its mask: snowfall")[0]["status"] == "pass"
    assert not [i for i in res["items"] if i["status"] == "fail" and i["check"].startswith(("Seamless loop", "Static"))], res["items"]


def test_daylight_change_is_approved_with_the_preview_and_laid_over_the_final(client, ws, monkeypatch):
    from app.db import session
    from app.media.rendering import daylight
    from app.models import Project
    from app.services import pipeline, state_machine as sm
    from app.workers.queue import claim_next
    from app.workers.worker import run_one
    # planning: whole master lengths, never in the first 15 minutes, nothing for a video that is too short
    cfg = daylight.spec({"daylight": {"to": "dawn"}})
    pl = daylight.plan(8 * 3600, 120.0, cfg)
    assert pl["starts_s"] % 120 == 0 and pl["starts_s"] >= 0.86 * 8 * 3600 and pl["before"] + pl["transition"] + pl["after"] == 240
    assert daylight.plan(1800, 120.0, {**cfg, "from": 0.1, "until": 0.5})["starts_s"] == 960  # not before 15 min
    assert daylight.plan(600, 120.0, cfg) is None
    pid = _small_project(client, "Rainy Mountain Cabin")
    with session() as db:
        p = db.get(Project, pid)
        h0, anim0 = sm.preview_hash(p), pipeline.anim_cfg(p)
        mask = next(iter(p.data["animation"].get("masks") or {}), None)
    assert client.put(f"/api/projects/{pid}/config", json={"scene": {"daylight": {"to": "noon"}}}).status_code == 400
    assert client.put(f"/api/projects/{pid}/config", json={"scene": {"daylight": {"to": "dawn", "outside_mask": "no_such_mask"}}}).status_code == 400
    day = {"to": "dawn", "strength": 1.0, "from": 0.4, "until": 0.7, **({"outside_mask": mask} if mask else {})}
    assert client.put(f"/api/projects/{pid}/config", json={"scene": {"daylight": day}}).status_code == 200
    with session() as db:
        p = db.get(Project, pid)
        assert sm.preview_hash(p) != h0          # the approval has to cover it
        assert pipeline.anim_cfg(p) == anim0     # but the loop itself is the same: no new visual master needed
    monkeypatch.setattr(daylight, "EARLIEST_S", 8.0)
    monkeypatch.setattr(pipeline, "preview_seconds", lambda r, payload: 8.0)
    with session() as db:
        p = db.get(Project, pid)
        pipeline._set(p, render={**p.data["render"], "duration_hours": 40 / 3600})
        db.commit()
    client.post(f"/api/projects/{pid}/preview", json={"seconds": 8})
    run_one(claim_next())
    proj = client.get(f"/api/projects/{pid}").json()
    assert proj["state"] == "PREVIEW_READY", proj["data"].get("last_error")
    sample = [a for a in proj["assets"] if a["kind"] == "daylight_sample"]
    assert len(sample) == 1 and sample[0]["meta"]["starts_s"] == 16 and sample[0]["meta"]["ends_s"] == 28
    with session() as db:  # this tiny 4 s scene does not pass every picture check; they are not what is tested here
        p = db.get(Project, pid)
        qa = p.data["qa_auto"]
        p.data = {**p.data, "qa_auto": {**qa, "blocking": False, "items": [i for i in qa["items"] if i["status"] != "fail"]}}
    r = client.post(f"/api/projects/{pid}/preview/approve")
    assert r.status_code == 200, r.text
    client.post(f"/api/projects/{pid}/render", json={})
    run_one(claim_next())
    proj = client.get(f"/api/projects/{pid}").json()
    assert proj["state"] == "FINAL_REVIEW", proj["data"].get("last_error")
    assert not proj["data"]["qa_technical"]["errors"], proj["data"]["qa_technical"]["errors"]
    final = next(a for a in proj["assets"] if a["kind"] == "final_video" and a["role"] == "selected")
    assert final["meta"]["daylight"]["transition"] == 3 and abs(final["duration_s"] - 40) < 0.01
    master = next(a for a in proj["assets"] if a["kind"] == "visual_master")
    fr = list(daylight.read_frames(ws / final["path"], 320, 180))
    loop = list(daylight.read_frames(ws / master["path"], 320, 180))
    assert len(fr) == 480 and len(loop) == 48
    assert all(np.array_equal(fr[i], loop[i % 48]) for i in (0, 20, 47, 48 + 5, 3 * 48 + 47))      # untouched until the change starts
    assert fr[-1].mean() > fr[47].mean() + 2 and np.array_equal(fr[-1], fr[-1 - 48])          # lighter, and steady, at the end
    step = [float(np.abs(fr[i + 1].astype(int) - fr[i].astype(int)).mean()) for i in range(len(fr) - 1)]
    assert max(step[4 * 48 - 1], step[7 * 48 - 1]) < max(step[47] * 3, 3.0)                    # no jump where the parts are joined
    left = [f.name for f in (ws / master["path"]).parent.iterdir() if "daylight" in f.name]
    assert left == []                                                                          # the parts are cleaned up


def test_make_it_real_proposes_from_the_scene_and_applies_only_what_is_picked(client, ws):
    from app.services import realism
    data = {"render": {"duration_hours": 8},
            "scene": {"events": {"lightning": {"per_loop": 1}}},
            "animation": {"masks": {"window": {"rect": [0.1, 0.1, 0.4, 0.5]}, "floor": {"rect": [0, 0.8, 1, 1]}, "curtain_left": {"rect": [0, 0, 0.1, 0.6]}},
                          "depth": "d.png",
                          "effects": [{"id": "rain", "type": "particles", "mask": "window", "params": {"kind": "rain"}},
                                      {"id": "dust", "type": "particles", "mask": None, "params": {"kind": "dust", "lit_by": "glow"}},
                                      {"id": "fire", "type": "glow", "mask": "window", "params": {"kind": "fire"}},
                                      {"id": "storm", "type": "lightning", "mask": "window", "params": {"spill": 0.3}},
                                      {"id": "rays", "type": "light_rays", "mask": "window", "params": {}}]},
            "audio": {"room": {"amount": 0.2}, "layers": [{"id": "rain", "type": "rain", "gain_db": -14}, {"id": "thunder", "type": "thunder", "gain_db": -10},
                                                          {"id": "fire", "type": "fire", "gain_db": -15}]}}
    props = {p["id"]: p for p in realism.proposals(data)}
    assert set(props) == {"outside_sound", "night_arc", "glass_taps", "rain_flash", "dust_light", "flash_room_shape", "rays_flash",
                          "reflection", "living_detail", "weather", "daylight"}
    # what only connects existing things is ticked; what adds something new is left to the user
    assert {k for k, p in props.items() if p["default"]} == {"outside_sound", "night_arc", "rain_flash", "dust_light", "flash_room_shape", "rays_flash"}
    before = __import__("copy").deepcopy(data)
    anim, audio, scene, done = realism.apply(data, ["outside_sound", "rain_flash", "dust_light", "weather", "no_such_thing"])
    assert data == before and [d["id"] for d in done] == ["outside_sound", "rain_flash", "dust_light", "weather"]
    L = {l["id"]: l for l in audio["layers"]}
    assert L["rain"]["outside"] == 0.7 and L["rain"]["dry"] and L["thunder"]["outside"] == 0.6 and "outside" not in L["fire"]
    assert "night_db" not in L["thunder"] and L["rain"]["weather"] == 1.0                      # not picked: not applied
    E = {e["id"]: e for e in anim["effects"]}
    assert E["rain"]["params"] == {"kind": "rain", "flash": 1.0, "weather": 1.0}
    assert E["dust"]["params"]["light_tint"] == 0.6 and E["dust"]["params"]["lit_by"] == "lights" and len(anim["effects"]) == 5
    assert scene["variations"] == 2 and scene["weather"]["low"] == 0.45 and "daylight" not in scene
    again = {p["id"] for p in realism.proposals({**data, "animation": anim, "audio": audio, "scene": scene})}
    assert not again & {"outside_sound", "rain_flash", "dust_light", "weather"}               # applied ones are not proposed twice
    no_depth = {p["id"]: p for p in realism.proposals({**data, "animation": {**data["animation"], "depth": None}})}
    assert no_depth["flash_room_shape"]["needs"] and not no_depth["flash_room_shape"]["default"]
    assert realism.apply({**data, "animation": {**data["animation"], "depth": None}}, ["flash_room_shape"])[3] == []
    assert realism.proposals({"animation": {}, "audio": {}, "render": {}}) == []
    # through the API, on a real project: one change, with a snapshot to go back to
    pid = _small_project(client, "Rainy Mountain Cabin")
    got = client.get(f"/api/projects/{pid}/realism").json()
    assert got["kind"] == "heuristic" and got["proposals"]
    d0 = client.get(f"/api/projects/{pid}").json()["data"]
    assert client.post(f"/api/projects/{pid}/realism/apply", json={"ids": []}).status_code == 400
    pick = [p["id"] for p in got["proposals"] if p["default"]]
    r = client.post(f"/api/projects/{pid}/realism/apply", json={"ids": pick})
    assert r.status_code == 200, r.text
    assert [a["id"] for a in r.json()["applied"]] == pick
    d1 = client.get(f"/api/projects/{pid}").json()["data"]
    assert d1["audio"] != d0["audio"] or d1["animation"] != d0["animation"]
    assert any("make it real" in s["name"] for s in client.get(f"/api/projects/{pid}/snapshots").json())
    left = {p["id"] for p in client.get(f"/api/projects/{pid}/realism").json()["proposals"]}
    assert not left & set(pick)


def _approve_small_preview(client, pid):
    from app.db import session
    from app.models import Project
    with session() as db:  # this tiny 4 s scene does not pass every picture check; they are not what is tested here
        p = db.get(Project, pid)
        qa = p.data["qa_auto"]
        p.data = {**p.data, "qa_auto": {**qa, "blocking": False, "items": [i for i in qa["items"] if i["status"] != "fail"]}}
    r = client.post(f"/api/projects/{pid}/preview/approve")
    assert r.status_code == 200, r.text


def test_dawn_with_a_second_picture(client, ws, monkeypatch):
    import io
    import cv2
    from app.db import session
    from app.media.rendering import daylight, dawn_picture as dp
    from app.models import Asset, Project
    from app.services import pipeline, state_machine as sm
    from app.workers.queue import claim_next
    from app.workers.worker import run_one
    pid = _small_project(client, "Rainy Mountain Cabin")
    proj = client.get(f"/api/projects/{pid}").json()
    night = next(a for a in proj["assets"] if a["kind"] == "image" and a["role"] == "approved")
    with session() as db:
        p = db.get(Project, pid)
        h0, anim0 = sm.preview_hash(p), pipeline.anim_cfg(p)
    img = cv2.imread(str(ws / night["path"]))
    lighter = cv2.convertScaleAbs(img, alpha=1.5, beta=25)                       # the same scene, lighter
    shifted = cv2.warpAffine(lighter, np.float32([[1, 0, 0.02 * img.shape[1]], [0, 1, 4]]), img.shape[1::-1], borderMode=cv2.BORDER_REFLECT)
    other = np.zeros_like(img)
    for i in range(12):                                                            # a different scene
        cv2.rectangle(other, (i * 37 % img.shape[1], i * 53 % img.shape[0]), (i * 37 % img.shape[1] + 90, i * 53 % img.shape[0] + 60), (40 * i % 255, 200, 90), 3)
    png = lambda a: io.BytesIO(cv2.imencode(".png", a)[1].tobytes())
    up = lambda a, name: client.post(f"/api/projects/{pid}/morning-image/import", files={"file": (name, png(a), "image/png")},
                                     data={"license": '{"name": "user-owned", "commercial_use": true}'})
    bad = up(other, "other.png").json()
    assert bad["meta"]["alignment"]["blocks_build"] and bad["meta"]["alignment"]["score"] < dp.ALIGN_MIN
    r = client.post(f"/api/projects/{pid}/morning-image/{bad['id']}/approve")
    assert r.status_code == 400 and "double edges" in r.text                      # edges do not match: refused
    good = up(shifted, "morning.png").json()
    al = good["meta"]["alignment"]
    assert al["warped"] and al["score"] > max(al["before_alignment"], dp.ALIGN_WARN) and not al["blocks_build"] and al["kind"] == "heuristic"
    assert good["width"] == night["width"] and good["license"]["name"] == "user-owned" and (ws / good["meta"]["source"]).exists()
    # switching the option on: the approval must cover it, the night loop's settings stay the same
    assert client.put(f"/api/projects/{pid}/config", json={"scene": {"daylight": {"to": "second_picture", "from": 0.4, "until": 0.7}}}).status_code == 200
    d = client.get(f"/api/projects/{pid}").json()["data"]
    fx = d["animation"]["effects"]
    fx[0] = {**fx[0], "morning": {"intensity": 0.5}}
    assert client.put(f"/api/projects/{pid}/config", json={"animation": {**d["animation"], "effects": [{**fx[0], "morning": {"speed": 2}}] + fx[1:]}}).status_code == 422
    layers = [{**l, "morning_db": -12} if i == 0 else l for i, l in enumerate(d["audio"]["layers"])]
    assert client.put(f"/api/projects/{pid}/config", json={"animation": {**d["animation"], "effects": fx}, "audio": {**d["audio"], "layers": layers}}).status_code == 200
    with session() as db:
        p = db.get(Project, pid)
        assert sm.preview_hash(p) != h0 and pipeline.anim_cfg(p) == anim0
        m = pipeline.morning_cfg(p)["effects"][0]
        assert "morning" not in m and m["params"]["intensity"] == 0.5 * fx[0].get("params", {}).get("intensity", 1.0)
        assert {k: v for k, v in m.items() if k != "params"} == {k: v for k, v in anim0["effects"][0].items() if k != "params"}  # same seed, mask, type
        pipeline._set(p, render={**p.data["render"], "duration_hours": 40 / 3600})
        db.commit()
    monkeypatch.setattr(daylight, "EARLIEST_S", 8.0)
    monkeypatch.setattr(pipeline, "preview_seconds", lambda r, payload: 8.0)
    # no approved morning image: the build says so and builds nothing
    client.post(f"/api/projects/{pid}/preview", json={})
    assert run_one(claim_next()) != "done"
    failed = client.get(f"/api/projects/{pid}").json()
    assert "no approved morning image" in str(failed["data"].get("last_error")) and failed["state"] == "IMAGE_APPROVED"
    assert not [a for a in failed["assets"] if a["kind"] == "visual_master"]
    assert client.post(f"/api/projects/{pid}/morning-image/{good['id']}/approve").status_code == 200
    proj = client.get(f"/api/projects/{pid}").json()
    assert proj["morning_image_approved"] and proj["data"]["morning_image_asset_id"] == good["id"]
    est = client.get(f"/api/projects/{pid}/dawn/estimate").json()
    assert est["plan"]["transition"] == 3 and est["crossfade_fps_measured"] > 0 and est["crossfade_video_s"] == 12 and not est["morning_loop_current"]
    client.post(f"/api/projects/{pid}/preview", json={})
    assert run_one(claim_next()) == "done"
    proj = client.get(f"/api/projects/{pid}").json()
    assert proj["state"] == "PREVIEW_READY", proj["data"].get("last_error")
    kinds = [a["kind"] for a in proj["assets"]]
    assert kinds.count("visual_master") == 1 and kinds.count("visual_master_morning") == 1 and kinds.count("dawn_change") == 1 and kinds.count("daylight_sample") == 1
    night_m, morn_m = (next(a for a in proj["assets"] if a["kind"] == k) for k in ("visual_master", "visual_master_morning"))
    assert morn_m["meta"]["encoder"] == night_m["meta"]["encoder"] and morn_m["duration_s"] == night_m["duration_s"]
    checks = {i["check"]: i for i in proj["data"]["dawn_check"]["items"]}
    assert len(checks) == 2 and all(i["status"] in ("pass", "warn") for i in checks.values()), checks
    A, B = (list(daylight.read_frames(ws / m["path"], 320, 180)) for m in (night_m, morn_m))
    assert len(A) == len(B) == 48 and np.mean(B) > np.mean(A) + 10
    # only the morning side changes: the night loop is not built again
    d = client.get(f"/api/projects/{pid}").json()["data"]
    fx = [{**e, "morning": {"intensity": 0.25}} if i == 0 else e for i, e in enumerate(d["animation"]["effects"])]
    client.put(f"/api/projects/{pid}/config", json={"animation": {**d["animation"], "effects": fx}})
    client.post(f"/api/projects/{pid}/preview", json={})
    assert run_one(claim_next()) == "done"
    proj = client.get(f"/api/projects/{pid}").json()
    again_n, again_m = (next(a for a in proj["assets"] if a["kind"] == k) for k in ("visual_master", "visual_master_morning"))
    assert again_n["id"] == night_m["id"] and again_m["id"] != morn_m["id"] and proj["state"] == "PREVIEW_READY"
    # nothing changed: neither loop is built again
    client.post(f"/api/projects/{pid}/preview", json={})
    assert run_one(claim_next()) == "done"
    proj = client.get(f"/api/projects/{pid}").json()
    assert next(a for a in proj["assets"] if a["kind"] == "visual_master_morning")["id"] == again_m["id"]
    _approve_small_preview(client, pid)
    client.post(f"/api/projects/{pid}/render", json={})
    assert run_one(claim_next()) == "done"
    proj = client.get(f"/api/projects/{pid}").json()
    assert proj["state"] == "FINAL_REVIEW", proj["data"].get("last_error")
    final = next(a for a in proj["assets"] if a["kind"] == "final_video" and a["role"] == "selected")
    fin = proj["data"]["dawn_check"]["final_items"]
    assert len(fin) == 4 and all(i["status"] == "pass" for i in fin), fin
    fr = list(daylight.read_frames(ws / final["path"], 320, 180))
    B = list(daylight.read_frames(ws / again_m["path"], 320, 180))
    assert len(fr) == 480
    assert all(np.array_equal(fr[i], A[i % 48]) for i in (0, 47, 3 * 48 + 47))            # the night loop, copied
    assert all(np.array_equal(fr[i], B[i % 48]) for i in (7 * 48, 7 * 48 + 20, 479))       # the morning loop, copied
    mid = fr[4 * 48 + 72].astype(float)                                                     # halfway: between the two, in linear light
    a, b = A[24].astype(float), B[24].astype(float)
    assert a.mean() < mid.mean() < b.mean() and mid.mean() > (a.mean() + b.mean()) / 2 - 1.0
    step = [float(np.abs(fr[i + 1].astype(int) - fr[i].astype(int)).mean()) for i in range(len(fr) - 1)]
    assert max(step[4 * 48 - 1], step[7 * 48 - 1]) < max(step[47] * 3, 3.0)                 # no jump at the joins
    assert [f.name for f in (ws / night_m["path"]).parent.iterdir() if "dawn_change" in f.name or f.suffix == ".ffconcat"] == []
    # the sound of the first layer goes down by 12 dB over the same window, and only there
    from app.media.mixing.mixer import Channel
    spec = {"id": "n", "type": "noise", "gain_db": -12, "seed": 2, "variation_db": 0}
    def level(extra, at):
        c = Channel({**spec, **extra}, 4000, 1, dawn=(16.0, 28.0))
        for _ in range(at):
            c.render(4000)
        return float(np.sqrt((c.render(4000) ** 2).mean()))
    assert level({"morning_db": -12}, 5) == level({}, 5) and abs(level({"morning_db": -12}, 30) / level({}, 30) - 10 ** (-12 / 20)) < 0.01
    assert Channel({**spec, "morning_db": -12}, 4000, 1).morning_db == 0  # no dawn window: nothing changes


def test_pan_layer_takes_another_strip_in_the_morning_loop(client, ws):
    import io
    import cv2
    from app.media.rendering import dawn_picture as dp
    night = {"type": "pan_layer", "id": "valley", "mask": "window", "seed": 3,
             "params": {"path": "projects/x/night.png", "asset_id": 1, "strip_aspect": 6.0, "tiles_per_loop": 2}}
    anim = {"effects": [{**night, "morning": {"path": "projects/x/morning.png", "asset_id": 2}}, {"type": "glow", "id": "g", "morning": {"intensity": 0.5}}]}
    assert dp.validate_overrides(anim) == []
    assert dp.night_anim(anim)["effects"][0] == night                                   # the night loop does not know about it
    m = dp.morning_anim(anim)["effects"][0]
    assert m["params"] == {**night["params"], "path": "projects/x/morning.png", "asset_id": 2} and m["seed"] == 3
    assert dp.validate_overrides({"effects": [{"type": "glow", "id": "g", "morning": {"path": "a.png"}}]})          # pan layers only
    assert dp.validate_overrides({"effects": [{**night, "morning": {"path": "../../secrets/x.png"}}]})
    # the import: same shape as the night strip, stored with its licence, set on the layer
    pid = _small_project(client, "Rainy Mountain Cabin")
    png = lambda w, h: io.BytesIO(cv2.imencode(".png", np.full((h, w, 3), 90, np.uint8))[1].tobytes())
    up = lambda url, w, h, **data: client.post(url, files={"file": ("s.png", png(w, h), "image/png")}, data={"license": '{"name": "user-owned"}', **data})
    r = up(f"/api/projects/{pid}/pan-layer/import", 600, 100, mask="window", layer_id="valley")
    assert r.status_code == 200, r.text
    assert up(f"/api/projects/{pid}/pan-layer/valley/morning-strip", 400, 100).status_code == 400   # another shape: another speed
    assert up(f"/api/projects/{pid}/pan-layer/nope/morning-strip", 600, 100).status_code == 404
    r = up(f"/api/projects/{pid}/pan-layer/valley/morning-strip", 1200, 200)
    assert r.status_code == 200, r.text
    e = next(x for x in client.get(f"/api/projects/{pid}").json()["data"]["animation"]["effects"] if x.get("id") == "valley")
    assert e["morning"] == {"path": r.json()["asset"]["path"], "asset_id": r.json()["asset"]["id"]} and e["params"]["path"] != e["morning"]["path"]
    assert r.json()["asset"]["kind"] == "pan_strip" and r.json()["asset"]["license"]["name"] == "user-owned"
