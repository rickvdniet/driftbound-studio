"""Finishing look, parallax camera and correct HD colours."""
import subprocess

import cv2
import numpy as np
import pytest

from app.config.settings import get_settings
from app.media.animation.catalog import apply_overrides, validate_animation
from app.media.rendering import render as rnd
from app.media.rendering.look import apply_look, is_active

W, H, T = 320, 180, 60


def _scene():
    rng = np.random.default_rng(1)
    fr = cv2.GaussianBlur(rng.random((H, W, 3), np.float32), (0, 0), 6) * 0.3
    fr[80:100, 150:170] = (0.5, 0.8, 1.0)  # a lamp
    return fr


def test_empty_look_changes_nothing():
    base = _scene()
    plain = rnd.compose_frame(base, [], 7, T, {"grain": 0.002})
    for look in (None, {}, {"bloom": 0, "vignette": 0, "bloom_threshold": 0.7}):
        assert not is_active(look)
        assert np.array_equal(plain, rnd.compose_frame(base, [], 7, T, {"grain": 0.002, "look": look}))


def test_look_controls_do_what_they_say():
    base = _scene()
    near_lamp, corner, lamp = (slice(102, 108), slice(150, 170)), (slice(0, 8), slice(0, 8)), (slice(85, 95), slice(155, 165))
    b = apply_look(base, {"bloom": 0.8})
    assert b[near_lamp].mean() > base[near_lamp].mean() + 0.02 and b.max() <= 1
    assert abs(b[corner].mean() - base[corner].mean()) < 0.01  # dark parts far from a light stay dark
    v = apply_look(base, {"vignette": 1})
    assert v[corner].mean() < 0.5 * base[corner].mean() and np.allclose(v[lamp], base[lamp], atol=1e-3)
    wm = apply_look(base, {"warmth": 1})
    assert wm[..., 2].mean() > base[..., 2].mean() and wm[..., 0].mean() < base[..., 0].mean()
    grey = apply_look(base, {"saturation": -1})
    assert grey.std(axis=2).mean() < 0.6 * base.std(axis=2).mean()


def test_look_and_parallax_are_validated():
    bad = lambda a: [i["param"] for i in validate_animation({"effects": [], **a})]
    assert bad({"look": {"bloom": 0.4, "warmth": -0.2}, "camera": {"zoom": 0.02, "parallax": 1, "depth": "projects/x/d.png"}}) == []
    assert bad({"look": {"bloom": 2}}) == ["bloom"] and bad({"look": {"blooom": 1}}) == ["blooom"]
    assert bad({"look": 3}) == [None] and bad({"camera": {"zoom": 0.01, "depth": "../../secret.png"}}) == ["depth"]
    assert bad({"camera": {"zoom": 0.01, "depth": "C:\\x.png"}}) == ["depth"]
    out = apply_overrides({"effects": []}, {"look": {"bloom": 0.3}, "camera": {"zoom": 0.01}})
    assert out["look"] == {"bloom": 0.3} and out["camera"] == {"zoom": 0.01}


def test_parallax_moves_near_more_than_far_and_loops():
    cam = {"zoom": 0.02, "drift": 1, "focus": [0.4, 0.5], "parallax": 1.0}
    depth = np.zeros((H, W), np.float32)
    depth[:, W // 2:] = 1
    for f in range(1, T, 7):
        M = rnd.camera_matrix(cam, f, T, W, H)
        mx, my = rnd.parallax_maps(M, depth, 1.0)
        x, y = np.meshgrid(np.arange(W), np.arange(H))
        assert np.allclose(mx[:, :W // 2], x[:, :W // 2], atol=1e-3)  # far: still
        assert np.allclose(mx[:, W // 2:], (x[:, W // 2:] - M[0, 2]) / M[0, 0], atol=1e-3)  # near: full move
        assert mx.min() >= -0.5 and mx.max() <= W + 0.5 and my.min() >= -0.5 and my.max() <= H + 0.5
    base, anim = _scene(), {"camera": cam}
    still = rnd.compose_frame(base, [], 0, T, {})
    assert np.array_equal(rnd.compose_frame(base, [], 0, T, anim, depth), still)
    assert np.array_equal(rnd.compose_frame(base, [], T, T, anim, depth), still)
    assert not np.array_equal(rnd.compose_frame(base, [], T // 3, T, anim, depth), still)


def test_parallax_without_a_depth_map_is_a_clear_error(tmp_path):
    anim = {"camera": {"zoom": 0.01, "parallax": 0.5}}
    with pytest.raises(ValueError, match="needs a depth map"):
        rnd.load_depth(anim, W, H, tmp_path)
    anim["camera"]["depth"] = "d.png"
    with pytest.raises(ValueError, match="cannot read the depth map"):
        rnd.load_depth(anim, W, H, tmp_path)
    cv2.imwrite(str(tmp_path / "d.png"), np.full((100, 200), 65535, np.uint16))
    for fit in ("cover", "pad"):
        d = rnd.load_depth({**anim, "fit": fit}, W, H, tmp_path)
        assert d.shape == (H, W) and np.allclose(d, 1)
    assert rnd.load_depth({"camera": {"zoom": 0.01}}, W, H, tmp_path) is None


def test_encoded_colours_are_right_on_hd_players(tmp_path):
    out = tmp_path / "c.mp4"
    for rgb in ((255, 122, 26), (40, 80, 40), (40, 58, 84)):
        rnd.encode_frames([np.full((H, W, 3), rgb[::-1], np.uint8)] * 3, out, w=W, h=H, fps=30, total=3, crf=12)
        raw = subprocess.run([get_settings().ffmpeg, "-v", "error", "-i", str(out), "-vf",
                              "scale=in_color_matrix=bt709:in_range=tv", "-frames:v", "1", "-f", "rawvideo",
                              "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
        shown = np.frombuffer(raw, np.uint8).reshape(H, W, 3)[H // 2, W // 2].astype(int)
        assert np.abs(shown - rgb).max() <= 3, (rgb, shown)
    tags = subprocess.run([get_settings().ffprobe, "-v", "error", "-show_entries",
                           "stream=color_space,color_transfer,color_primaries,color_range", "-of", "default=nw=1:nk=1",
                           str(out)], capture_output=True, text=True, check=True).stdout.split()
    assert sorted(tags) == ["bt709", "bt709", "bt709", "tv"]


def test_depth_map_needs_the_model(tmp_path, monkeypatch):
    from app.media import depth
    monkeypatch.setattr(depth, "find_model", lambda: None)
    with pytest.raises(ValueError, match="Depth maps"):
        depth.make_depth_map(tmp_path / "a.png", tmp_path / "b.png")


def test_glow_shape_lights_surfaces_facing_the_flame(tmp_path):
    from app.media.animation.effects import Glow, facing_light
    w, h = 200, 100
    x = np.arange(w, dtype=np.float32)[None, :].repeat(h, 0)
    depth = np.clip(1 - np.abs(x - 130) / 30, 0, 1) * 0.5  # a ridge at x = 130; the flame is left of it
    src = np.zeros((h, w), np.float32)
    src[45:55, 30:40] = 1
    area = np.ones((h, w), np.float32)
    f = facing_light(depth, src, area)
    assert f[50, 115] > 1.5 * f[50, 145] and f.max() <= 2.5 and abs(float(f.mean()) - 1) < 0.15
    base = np.full((h, w, 3), 0.3, np.float32)
    mk = lambda p: Glow(w, h, 30, 10, {"kind": "fire", "radius": 0.5, **p}, src, 1, base)
    plain, shaped = mk({}), mk({"shape": 1.0, "_depth": depth})
    assert np.array_equal(plain.area, mk({"shape": 0, "_depth": depth}).area)
    assert shaped.area[50, 115] > shaped.area[50, 145] * 1.5 and plain.area[50, 115] > plain.area[50, 145] * 0.9
    assert validate_animation({"effects": [{"type": "glow", "mask": "m", "params": {"shape": 0.5}}], "depth": "p/d.png"}) == []
    assert validate_animation({"effects": [], "depth": "/etc/x.png"})[0]["effect"] == "depth"
    with pytest.raises(ValueError, match="needs a depth map"):
        rnd.build_effects(base, {"effects": [{"type": "glow", "mask": {"rect": [0.1, 0.4, 0.2, 0.6]}, "params": {"shape": 0.5}}]},
                          w, h, 30, 10, tmp_path)


def test_slow_ebb_starts_at_full_strength_and_never_gets_louder():
    from app.media.mixing.mixer import Channel
    spec = {"id": "n", "type": "noise", "gain_db": -12, "variation_db": 0, "seed": 3, "params": {"color": "pink"}}
    sr = 2000
    plain, ebb = Channel(spec, sr, 1), Channel({**spec, "arc_db": 12, "arc_period_min": 2}, sr, 1)
    a = np.concatenate([plain.render(sr) for _ in range(120)])
    b = np.concatenate([ebb.render(sr) for _ in range(120)])
    rms = lambda x: np.sqrt((x.reshape(120, -1) ** 2).mean(axis=1))
    ra, rb = rms(a), rms(b)
    assert np.allclose(b[:sr // 2], a[:sr // 2], rtol=2e-3, atol=1e-9)  # the start (the preview) is unchanged
    assert np.all(rb <= ra * 1.0001) and rb[60] < 0.72 * ra[60] and rb[119] > 0.95 * ra[119]
    # chunking does not matter: same samples in 1 s and 0.25 s pieces
    c = Channel({**spec, "arc_db": 12, "arc_period_min": 2}, sr, 1)
    assert np.allclose(np.concatenate([c.render(sr // 4) for _ in range(8)]), b[:2 * sr], atol=1e-9)


def test_recipes_carry_settings_but_not_files(client, ws):
    from app.services import recipes
    src = {"animation": {"effects": [
               {"type": "glow", "id": "fireglow", "mask": "hearth", "params": {"kind": "fire", "follows": "footage_1", "shape": 0.5}},
               {"type": "video_overlay", "id": "footage_1", "mask": "flames", "params": {"path": "projects/a/x.mp4"}},
               {"type": "particles", "id": "dust", "mask": None, "params": {"kind": "dust", "lit_by": "window"}}],
               "masks": {"hearth": {"rect": [0, 0, 1, 1]}}, "look": {"bloom": 0.5}, "grain": 0.002, "depth": "projects/a/d.png",
               "camera": {"zoom": 0.02, "parallax": 0.6, "depth": "projects/a/d.png"}},
           "audio": {"seed": 4, "layers": [{"id": "rain", "type": "rain", "gain_db": -10, "arc_db": 8},
                                           {"id": "song", "type": "file", "params": {"path": "projects/a/s.wav"}}]},
           "scene": {"events": {"fire": {"per_loop": 8, "seed": 2}}, "variations": 3}}
    rec = recipes.save("Test library", src, "a")
    assert [e["id"] for e in rec["effects"]] == ["fireglow", "dust"] and "follows" not in rec["effects"][0]["params"]
    assert rec["masks_needed"] == ["hearth", "window"] and rec["left_out"] == ["footage_1", "song"]
    assert rec["camera"] == {"zoom": 0.02, "parallax": 0.6} and "projects/a" not in str({k: rec[k] for k in ("effects", "camera", "audio")})
    assert any(r["name"] == "Test library" for r in client.get("/api/recipes").json())
    # onto a project with its own footage, sound file and masks, without a depth map
    dst = {"animation": {"effects": [{"type": "stars", "id": "old"},
                                     {"type": "video_overlay", "id": "footage_9", "mask": "m", "params": {"path": "projects/b/y.mp4"}}],
                         "masks": {"m": {"rect": [0, 0, 1, 1]}}, "fit": "pad"},
           "audio": {"seed": 1, "layers": [{"id": "wind", "type": "wind"}, {"id": "own", "type": "sparse", "params": {"samples": []}}]}}
    anim, audio, scene = recipes.merged(dst, recipes.load("Test library"))
    assert [e["id"] for e in anim["effects"]] == ["fireglow", "dust", "footage_9"] and anim["masks"] == dst["animation"]["masks"]
    assert anim["fit"] == "pad" and anim["look"] == {"bloom": 0.5} and anim["camera"] == {"zoom": 0.02}
    assert "shape" not in anim["effects"][0]["params"]
    assert [l["id"] for l in audio["layers"]] == ["rain", "own"] and audio["seed"] == 4 and scene["variations"] == 3
    assert dst["animation"]["effects"][0]["id"] == "old"  # the input is not modified
    assert client.post("/api/projects/nope/apply-recipe", json={"name": "Test library"}).status_code == 404
    client.delete("/api/recipes/Test library")
    assert not any(r["name"] == "Test library" for r in client.get("/api/recipes").json())
    with pytest.raises(ValueError):
        recipes.save("../..", src, "a")


def test_room_reverb_is_off_by_default_and_independent_of_chunks():
    from app.media.mixing.mixer import Room, stream
    cfg = {"seed": 2, "fade_in_s": 0, "fade_out_s": 0, "layers": [
        {"id": "fire", "type": "fire", "gain_db": -6, "seed": 1}, {"id": "rain", "type": "rain", "gain_db": -6, "seed": 2, "dry": True}]}
    sr = 48000
    mix = lambda c: np.concatenate(list(stream(c, 2, sr)))
    dry = mix(cfg)
    assert np.array_equal(dry, mix({**cfg, "room": {"amount": 0}}))
    wet = mix({**cfg, "room": {"amount": 0.5, "size": 0.8}})
    assert wet.shape == dry.shape and not np.allclose(wet, dry) and np.isfinite(wet).all()
    only_rain = {**cfg, "layers": cfg["layers"][1:]}
    assert np.array_equal(mix(only_rain), mix({**only_rain, "room": {"amount": 0.5}}))  # a dry layer stays out of the room
    x = np.random.default_rng(1).standard_normal((4000, 2))
    a, b = Room({"amount": 0.3, "size": 0.2}, sr, 1), Room({"amount": 0.3, "size": 0.2}, sr, 1)
    one = np.vstack([a.process(x[:2000]), a.process(x[2000:])])
    many = np.vstack([b.process(x[i:i + 500]) for i in range(0, 4000, 500)])
    assert np.allclose(one, many, atol=1e-9)
    tail = Room({"amount": 1, "size": 1}, sr, 1)
    imp = np.zeros((sr, 2)); imp[0] = 1
    y = tail.process(imp)
    e = (y ** 2).sum(axis=1)
    assert e[:sr // 2].sum() > 5 * e[sr // 2:].sum() > 0  # it rings on, and dies away


def test_light_rays_fall_from_the_window_in_their_direction(tmp_path):
    base = np.full((H, W, 3), 0.15, np.float32)
    anim = {"effects": [{"type": "light_rays", "id": "moon", "mask": {"rect": [0.2, 0.1, 0.4, 0.4], "feather": 0},
                         "params": {"angle": 45, "length": 0.4, "strength": 0.3}}]}
    assert validate_animation(anim) == []
    eff = rnd.build_effects(base, anim, W, H, T, 12, tmp_path)
    fr = rnd.compose_frame(base, eff, 5, T, anim).astype(int)
    still = rnd.compose_frame(base, [], 5, T, {}).astype(int)
    lit = (fr - still).mean(axis=2)
    assert lit[100:130, 150:200].mean() > 3 and lit[:15, :40].max() == 0 and lit[150:, :40].max() == 0  # down-right only
    assert abs(lit[30:60, 80:110]).max() <= 1  # the glass itself keeps its look
    assert np.array_equal(rnd.compose_frame(base, eff, 0, T, anim), rnd.compose_frame(base, eff, T, T, anim))


def test_linked_light_rays_rise_with_the_lightning_and_stay_seamless(tmp_path):
    from app.media import events as ev
    base = np.full((H, W, 3), 0.15, np.float32)
    fps, loop = 12, 20.0
    n = int(fps * loop)
    scene = {"events": {"lightning": {"per_loop": 2, "seed": 1, "distance": "close"}}, "loop_seconds": loop}
    rays = {"type": "light_rays", "id": "moon", "mask": {"rect": [0.2, 0.1, 0.4, 0.4], "feather": 0},
            "params": {"angle": 45, "length": 0.4, "strength": 0.2, "breathe": 0}}
    plain = {"effects": [rays], "_scene": scene}
    linked = {"effects": [{**rays, "params": {**rays["params"], "link": "lightning"}}], "_scene": scene}
    assert validate_animation(linked) == []
    e0, e1 = rnd.build_effects(base, plain, W, H, n, fps, tmp_path), rnd.build_effects(base, linked, W, H, n, fps, tmp_path)
    spot = lambda eff, anim, f: float(rnd.compose_frame(base, eff, f, n, anim)[100:130, 150:200].mean())
    t_flash = ev.get(scene, "lightning", loop)[1][0]["t"]
    at, calm = int(round((t_flash + 0.08) * fps)) % n, int(round((t_flash - 1.0) * fps)) % n
    assert 2 < spot(e1, linked, at) - spot(e0, plain, at) < 6  # brighter at the flash, but soft
    assert abs(spot(e1, linked, calm) - spot(e0, plain, calm)) < 0.6  # and exactly the normal light before it
    assert np.array_equal(rnd.compose_frame(base, e1, 0, n, linked), rnd.compose_frame(base, e1, n, n, linked))
    assert np.array_equal(rnd.compose_frame(base, e0, at, n, plain), rnd.compose_frame(base, rnd.build_effects(
        base, {"effects": [rays]}, W, H, n, fps, tmp_path), at, n, {"effects": [rays]}))  # without link: as before


def test_behind_hides_an_effect_where_things_are_nearer(tmp_path):
    depth = np.zeros((100, 200), np.uint16)
    depth[:, 100:] = 65535  # right half: something near
    cv2.imwrite(str(tmp_path / "d.png"), depth)
    base = np.full((H, W, 3), 0.1, np.float32)
    fog = {"type": "fog", "id": "mist", "mask": None, "params": {"density": 0.8}}
    plain = {"effects": [fog]}
    anim = {"effects": [{**fog, "params": {**fog["params"], "behind": 0.5}}], "depth": "d.png"}
    assert validate_animation(anim) == []
    a = rnd.compose_frame(base, rnd.build_effects(base, plain, W, H, T, 12, tmp_path), 3, T, plain).astype(int)
    b = rnd.compose_frame(base, rnd.build_effects(base, anim, W, H, T, 12, tmp_path), 3, T, anim).astype(int)
    still = rnd.compose_frame(base, [], 3, T, {}).astype(int)
    assert np.array_equal(b[:, :W // 2 - 4], a[:, :W // 2 - 4]) and np.abs(b[:, W // 2 + 4:] - still[:, W // 2 + 4:]).max() <= 1
    assert np.abs(a - still).max() > 5
    with pytest.raises(ValueError, match="needs a depth map"):
        rnd.build_effects(base, {"effects": anim["effects"]}, W, H, T, 12, tmp_path)


def test_audio_check_names_rumble_limiter_and_event_levels(tmp_path):
    from scipy.io import wavfile
    from app.media.mixing.mixer import limited, stream
    from app.quality.audio_check import check, low_share, short_term
    sr = 48000
    scene = {"events": {"lightning": {"per_loop": 2, "seed": 1, "distance": "close"}}, "loop_seconds": 30}
    thunder = {"id": "thunder", "type": "thunder", "gain_db": -10, "seed": 3, "params": {"link": "lightning"}}
    one = lambda layer: np.concatenate(list(stream({"seed": 3, "fade_in_s": 0, "fade_out_s": 0, "layers": [layer], "_scene": scene}, 30, sr)))
    old, new = one(thunder), one({**thunder, "highpass_hz": 40})
    assert low_share(old, sr) > 0.9 and low_share(new, sr) < 0.3  # the synth is almost only rumble below 30 Hz
    assert np.abs(new).max() < 0.2 * np.abs(old).max()  # ... which is where its peaks come from
    assert abs(short_term(old, sr).max() - short_term(new, sr).max()) < 3  # and it is heard about as loud without it
    # K-weighted short-term loudness: a 1 kHz sine with a peak of -23 dBFS in both channels reads -23 LUFS
    t = np.arange(sr * 6) / sr
    tone = np.stack([np.sin(2 * np.pi * 1000 * t)] * 2, 1) * 10 ** (-23.0 / 20)
    assert abs(float(np.median(short_term(tone, sr))) + 23.0) < 0.3

    rain = 0.05 * np.random.default_rng(1).standard_normal((len(old), 2)).astype(np.float32)
    def run(th, name):
        st = {}
        mix = np.concatenate(list(limited(iter([rain + th]), -2.0, sr, stats=st)))
        paths = {}
        for k, x in (("mix", mix), ("rain", rain), ("thunder", th)):
            paths[k] = tmp_path / f"{name}_{k}.wav"
            wavfile.write(paths[k], sr, x.astype(np.float32))
        lim = {int(s): -20 * float(np.log10(g)) for s, g in st["limiter"].items()}
        return check(paths["mix"], [({"id": "rain", "type": "rain"}, paths["rain"], 1.0), (thunder, paths["thunder"], 1.0)],
                     {"target_lufs": -20.0, "true_peak_db": -2.0}, {}, fade_in_s=0, limiter=lim)
    r = run(old * 3, "old")
    text = " | ".join(f"{i['level']}: {i['check']} {i['detail'] or ''}" for i in r["items"])
    assert "warn: Layer 'thunder'" in text and "rumble below 30 Hz" in text and "'hp'" in text
    assert "warn: The limiter worked in" in text and "'thunder' (" in text
    assert {"layer": "thunder", "set": {"highpass_hz": 40}, "label": "Cut below 40 Hz"} in [i.get("fix") for i in r["items"]]
    assert r["metrics"]["limiter"]["seconds"] > 0 and r["metrics"]["bed"]["id"] == "rain"
    th = next(l for l in r["layers"] if l["id"] == "thunder")
    assert th["below_30hz_pct"] > 90 and th["st_max_lufs"] is not None and th["st_vs_bed_db"] is not None
    r = run(new * 0.02, "quiet")
    assert any(i["level"] == "warn" and "too quiet to hear" in i["check"] and "change its gain by +" in i["detail"] for i in r["items"])
    fix = next(i["fix"] for i in r["items"] if "too quiet to hear" in i["check"])  # the one-click version of the advice
    assert fix["layer"] == "thunder" and fix["set"]["gain_db"] > thunder.get("gain_db", 0) and "dB" in fix["label"]
    assert any(i["check"] == "The limiter never had to work" for i in r["items"])
    r = run(new * 60, "loud")
    assert any(i["level"] == "warn" and "loud for a calm video" in i["check"] for i in r["items"])


def test_glass_taps_are_irregular_seeded_and_not_tied_to_the_loop():
    from app.media.synthesis.generators import GENERATORS
    from app.media.wind import gust_for
    sr = 16000
    def make(secs, seed=3, **p):
        layer = GENERATORS["glass_taps"](sr=sr, seed=seed, **p)
        return np.concatenate([layer.render(sr) for _ in range(secs)]), layer
    y, layer = make(120, per_minute=60)
    assert np.array_equal(y, make(120, per_minute=60)[0]) and not np.array_equal(y, make(120, seed=4, per_minute=60)[0])
    assert 60 < layer.n_events < 200 and not np.allclose(y[:60 * sr], y[60 * sr:])  # the second minute is new
    env = np.abs(y).max(axis=1).reshape(-1, sr // 100).max(axis=1)
    on = np.flatnonzero((env[1:] > 0.02 * env.max()) & (env[:-1] <= 0.02 * env.max())) / 100
    gaps = np.diff(on)
    assert gaps.std() / gaps.mean() > 0.5  # no steady rhythm (a metronome would be 0)
    peaks = np.array([np.abs(y[int(t * sr):int(t * sr) + sr // 20]).max() for t in on])
    assert peaks.max() / np.median(peaks) > 1.5  # levels differ
    assert abs(float(np.sqrt((y[:, 0] ** 2).mean()) / np.sqrt((y[:, 1] ** 2).mean())) - 1) < 0.25  # centred on average
    left = make(60, per_minute=60, position=-0.8, pan_width=0.1)[0]
    assert (left[:, 0] ** 2).mean() > 4 * (left[:, 1] ** 2).mean()
    centroid = lambda x: float((np.abs(np.fft.rfft(x[:, 0])) * np.fft.rfftfreq(len(x), 1 / sr)).sum() / np.abs(np.fft.rfft(x[:, 0])).sum())
    hard, soft = make(60, per_minute=60, softness=0.1)[0], make(60, per_minute=60, softness=0.95)[0]
    assert centroid(soft) < centroid(hard) and np.abs(soft).max() < np.abs(hard).max()
    snow = make(60, per_minute=60, character="dry_snow")[0]
    assert centroid(snow) > centroid(make(60, per_minute=60)[0])  # dry snow: lighter, without the knock of the pane
    scene = {"wind": {"direction": [1, 0], "strength": 0.6, "gustiness": 0.8, "seed": 2}}
    gusty = make(120, per_minute=60, _gust=gust_for(scene, 60.0))
    assert gusty[1].n_events != layer.n_events and np.isfinite(gusty[0]).all()


def test_living_detail_rests_between_moments_and_skips_some_loop_variations(tmp_path):
    from app.media import events as ev
    rng = np.random.default_rng(2)
    base = cv2.GaussianBlur(rng.uniform(0.1, 0.6, (H, W, 3)).astype(np.float32), (0, 0), 2)
    fps, loop = 12, 30.0
    n = int(fps * loop)
    mask = {"rect": [0.3, 0.1, 0.6, 0.9], "feather": 0}
    def build(kind, scene=None, **prm):
        anim = {"effects": [{"type": "living_detail", "id": "d", "mask": mask, "seed": 4,
                             "params": {"kind": kind, "pivot": [0.45, 0.1], "amplitude": 12, **prm}}]}
        assert validate_animation(anim) == []
        if scene:
            anim["_scene"] = {**scene, "loop_seconds": loop}
        return anim, rnd.build_effects(base, anim, W, H, n, fps, tmp_path)
    still = rnd.compose_frame(base, [], 0, n, {})
    for kind in ("curtain", "lantern", "page_corner", "snow_from_branch"):
        anim, eff = build(kind, swing_deg=3)
        e = eff[0]
        f0, f1 = int(e.starts[0] * fps), int(np.ceil((e.starts[0] + e.dur) * fps))
        moving = [f for f in range(n) if not np.array_equal(rnd.compose_frame(base, eff, f, n, anim), still)]
        assert moving and f0 <= moving[0] and moving[-1] <= f1 and 0 not in moving and n - 1 not in moving, kind
        d = np.abs(rnd.compose_frame(base, eff, e.peak_frames()[0], n, anim).astype(int) - still.astype(int)).max(axis=2)
        assert d.max() > 4 and d[:, :int(0.3 * W) - 2].max() == 0 and d[:, int(0.6 * W) + 2:].max() == 0, kind  # inside its mask
        edge = lambda f: np.abs(rnd.compose_frame(base, eff, f, n, anim).astype(int) - still.astype(int)).max()
        assert edge(moving[0]) <= 3 and edge(moving[-1]) <= 3, kind  # leaves and reaches the resting position gently
    assert validate_animation({"effects": [{"type": "living_detail", "id": "d", "mask": mask, "params": {"kind": "candle"}}]})
    # loop variations: always in the first loop, with share 0 in no other, with share 1 in all
    scene = {"variations": 4, "events": {"stir": {"kind": "event", "per_loop": 1, "seed": 3}}}
    count = lambda share: [len(rnd.build_effects(base, ev.for_variant(build("curtain", scene, link="stir", share=share)[0], v),
                                                 W, H, n, fps, tmp_path)[0].starts) for v in range(4)]
    assert count(0) == [1, 0, 0, 0] and count(1) == [1, 1, 1, 1] and count(0.5)[0] == 1
    a0 = build("curtain", scene, link="stir")[1][0]
    assert abs(a0.starts[0] - min(ev.get({**scene, "loop_seconds": loop}, "stir", loop)[1][0]["t"], loop - a0.dur)) < 1e-6
    # wind: at the strongest gust of the scene
    from app.media.wind import gust_for
    wind = {"wind": {"direction": [1, 0], "strength": 0.6, "gustiness": 0.8, "seed": 2}}
    g = build("curtain", wind, wind="gust")[1][0]
    peak = float(np.argmax(gust_for(wind, loop)(np.arange(n) / fps))) / fps
    assert g.starts[0] <= peak <= g.starts[0] + g.dur or g.starts[0] in (0.0, loop - g.dur)


def test_youtube_check_sees_fine_particles_disappear_at_a_low_bitrate(tmp_path):
    from app.media.rendering import ffmpeg as ff
    from app.quality import youtube_check as yt
    w, h, fps, n = 640, 360, 12, 36
    rng = np.random.default_rng(1)
    bg = np.clip(cv2.GaussianBlur(rng.uniform(10, 60, (h, w)).astype(np.float32), (0, 0), 30) + np.linspace(0, 25, w)[None, :], 0, 255)
    px, py = rng.uniform(0, w // 2, 250), rng.uniform(0, h, 250)
    wr = cv2.VideoWriter(str(tmp_path / "raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in range(n):
        fr = bg.copy()
        for x, y in zip(px, (py + f * 6) % h):
            fr[int(y), int(x)] += 35  # left half: faint one-pixel dust
        cv2.circle(fr, (int(w * 0.75 + 30 * np.sin(f / 6)), h // 2), 30, 120, -1, cv2.LINE_AA)  # right half: a big slow shape
        wr.write(cv2.cvtColor(np.clip(fr, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR))
    wr.release()
    src = tmp_path / "src.mp4"
    ff.run(["-y", "-i", str(tmp_path / "raw.mp4"), "-c:v", "libx264", "-crf", "4", "-pix_fmt", "yuv420p", str(src)])
    left = np.zeros((h, w), np.float32)
    left[:, :w // 2] = 1
    info = {"codec": "x", "kbps": 60}
    ff.run(["-y", "-i", str(src), "-c:v", "libx264", "-b:v", "60k", "-pix_fmt", "yuv420p", str(tmp_path / "low.mp4")])
    ff.run(["-y", "-i", str(src), "-c:v", "libx264", "-b:v", "4000k", "-pix_fmt", "yuv420p", str(tmp_path / "high.mp4")])
    lo = yt.measure(src, tmp_path / "low.mp4", {"dust": left, "shape": 1 - left})
    hi = yt.measure(src, tmp_path / "high.mp4", {"dust": left, "shape": 1 - left})
    assert hi["kept"]["dust"] > lo["kept"]["dust"] + 0.25 and lo["kept"]["shape"] > 0.8 and lo["kept"]["dust"] < 0.58, (lo, hi)
    found = yt.items(lo, info, 1080, {"dust": "particles", "shape": "glow"})
    dust = next(i for i in found if i.get("effect") == "dust")
    assert dust["level"] in ("warn", "error") and "1440p" in dust["detail"] and "estimate" in dust["detail"]
    assert next(i for i in found if i.get("effect") == "shape")["level"] == "ok" and yt.sim_kbps(1440) > yt.sim_kbps(1080)


def test_particles_take_the_light_they_are_in_and_lightning_follows_the_room(tmp_path):
    base = np.full((H, W, 3), 0.08, np.float32)
    fps, loop = 12, 20.0
    n = int(fps * loop)
    scene = {"events": {"lightning": {"per_loop": 2, "seed": 1, "distance": "close"}}, "loop_seconds": loop}
    glow = {"type": "glow", "id": "fire", "mask": {"rect": [0.6, 0.5, 0.8, 0.9], "feather": 0}, "params": {"color": "#FF6000", "amount": 0.4, "radius": 0.08}}
    flash = {"type": "lightning", "id": "storm", "mask": {"rect": [0.05, 0.1, 0.35, 0.6], "feather": 0}, "params": {"amount": 0.6}}
    dust = {"type": "particles", "id": "dust", "mask": None, "seed": 3, "params": {"kind": "dust", "count": 900, "opacity": 0.9, "color": "#FFFFFF"}}
    def frames(prm, at):
        anim = {"effects": [glow, {**dust, "params": {**dust["params"], **prm}}, flash], "_scene": scene}
        assert validate_animation(anim) == []
        eff = rnd.build_effects(base, anim, W, H, n, fps, tmp_path)
        no_dust = [e for e in eff if e.cfg["id"] != "dust"]
        return (rnd.compose_frame(base, eff, at, n, anim).astype(float) - rnd.compose_frame(base, no_dust, at, n, anim).astype(float)), eff
    from app.media import events as ev
    t_flash = ev.get(scene, "lightning", loop)[1][0]["t"]
    calm, at = int((t_flash - 2) * fps) % n, int(round((t_flash + 0.05) * fps)) % n
    plain, _ = frames({}, calm)
    tinted, _ = frames({"light_tint": 1.0}, calm)
    near = (slice(int(0.5 * H), int(0.9 * H)), slice(int(0.6 * W), int(0.8 * W)))  # at the fire
    far = (slice(int(0.7 * H), int(0.95 * H)), slice(int(0.02 * W), int(0.12 * W)))  # away from every light
    warm = lambda d, where: d[where][..., 2].sum() / max(d[where][..., 0].sum(), 1e-6)  # red over blue (BGR)
    assert warm(tinted, near) > 1.5 * warm(plain, near)  # dust at the fire turns the colour of the fire
    assert np.abs(tinted[far] - plain[far]).max() <= 1   # and keeps its own colour where no light falls
    win = (slice(int(0.1 * H), int(0.6 * H)), slice(int(0.05 * W), int(0.35 * W)))
    assert frames({"flash": 2.0}, at)[0][win].sum() > 1.3 * frames({}, at)[0][win].sum()  # lit up in the flash
    assert np.array_equal(frames({"flash": 2.0}, calm)[0], plain)  # and nothing outside it
    a, eff = frames({"light_tint": 0.7, "flash": 1.0}, 0)
    anim = {"effects": [e.cfg for e in eff], "_scene": scene}
    assert np.array_equal(rnd.compose_frame(base, eff, 0, n, anim), rnd.compose_frame(base, eff, n, n, anim))
    # lit_by "lights": the glows and the light rays together
    rays = {"type": "light_rays", "id": "moon", "mask": {"rect": [0.05, 0.1, 0.35, 0.6], "feather": 0}, "params": {"angle": 60, "strength": 0.25}}
    anim = {"effects": [glow, rays, {**dust, "params": {**dust["params"], "lit_by": "lights", "lit_min": 0.0}}]}
    assert validate_animation(anim) == []
    lit = next(e for e in rnd.build_effects(base, anim, W, H, n, fps, tmp_path) if e.cfg["id"] == "dust").lit
    only_glow = next(e for e in rnd.build_effects(base, {"effects": [glow, rays, {**dust, "params": {**dust["params"], "lit_by": "glow", "lit_min": 0.0}}]},
                                                  W, H, n, fps, tmp_path) if e.cfg["id"] == "dust").lit
    below_window = (slice(int(0.65 * H), int(0.8 * H)), slice(int(0.3 * W), int(0.45 * W)))
    assert lit[below_window].mean() > only_glow[below_window].mean() + 0.02
    # lightning room light follows the room's shape when asked (needs a depth map)
    depth = np.zeros((90, 160), np.uint16)
    depth[:, 80:] = np.linspace(0, 65535, 80).astype(np.uint16)[None, :]  # a wall that turns towards the viewer on the right
    cv2.imwrite(str(tmp_path / "d.png"), depth)
    spill = {**flash, "params": {"amount": 0.6, "spill": 0.8, "spill_radius": 0.5}}
    def room(prm):
        anim = {"effects": [{**spill, "params": {**spill["params"], **prm}}], "_scene": scene, "depth": "d.png"}
        assert validate_animation(anim) == []
        return rnd.build_effects(base, anim, W, H, n, fps, tmp_path)[0].room
    assert not np.allclose(room({"room_shape": 0.8}), room({})) and np.array_equal(room({"room_shape": 0}), room({}))


def test_the_night_moves_on_late_and_outside_sounds_are_duller():
    from app.media.mixing.mixer import Channel, stream
    sr = 8000
    spec = {"id": "n", "type": "noise", "gain_db": -12, "seed": 2, "variation_db": 0}
    def run(extra, total, secs, skip=0):
        c = Channel({**spec, **extra}, sr, 1, total_s=total)
        out = []
        for i in range(skip + secs):
            y = c.render(sr)
            if i >= skip:
                out.append(y)
        return np.concatenate(out)
    plain = run({}, 4000, 5)
    assert np.array_equal(run({"night_db": -20}, 4000, 5), plain)  # the start is untouched, bit for bit
    rms = lambda y: float(np.sqrt((y ** 2).mean()))
    c = Channel({**spec, "night_db": -20}, sr, 1, total_s=4000)
    assert c.night[0] == max(0.3 * 4000, 900) * sr and abs(float(c.night_gain(np.array([4000.0 * sr]))[0]) - 0.1) < 1e-6
    assert float(c.night_gain(np.array([c.night[0]]))[0]) == 1.0
    mid = float(c.night_gain(np.array([(c.night[0] + c.night[1]) / 2]))[0])
    assert 0.1 < mid < 1.0
    assert Channel({**spec, "night_db": 6}, sr, 1, total_s=4000).night_db == 0  # never louder later
    assert Channel({**spec, "night_db": -20}, sr, 1).night_db == 0              # no total length known: no change
    # short video: the change still never starts before 15 minutes
    assert Channel({**spec, "night_db": -20}, sr, 1, total_s=1200).night[0] == 900 * sr
    out = run({"outside": 0.8}, 4000, 5)
    spec_of = lambda y: np.abs(np.fft.rfft(y[:, 0]))
    f = np.fft.rfftfreq(len(plain), 1 / sr)
    hi, lo = f > 2500, f < 300
    assert spec_of(out)[hi].sum() < 0.5 * spec_of(plain)[hi].sum() and spec_of(out)[lo].sum() > 0.85 * spec_of(plain)[lo].sum()
    assert np.array_equal(run({"outside": 0}, 4000, 5), plain)
    # through the mixer: _total_s lays the arc over the final length, a short preview of it is unchanged
    cfg = {"layers": [{**spec, "night_db": -20}], "seed": 1, "fade_in_s": 0, "fade_out_s": 0}
    a = np.concatenate(list(stream({**cfg, "_total_s": 8 * 3600}, 3, sr)))
    b = np.concatenate(list(stream({"layers": [spec], "seed": 1, "fade_in_s": 0, "fade_out_s": 0}, 3, sr)))
    assert np.array_equal(a, b)


def test_weather_differs_between_loop_variations_and_joins_stay_continuous(tmp_path):
    from app.media import events as ev
    from app.media.mixing.mixer import Channel
    loop, fps = 20.0, 12
    n = int(loop * fps)
    scene = {"variations": 3, "weather": {"low": 0.3, "seed": 4, "change_s": 6}, "loop_seconds": loop}
    ev.validate(scene, loop)
    with pytest.raises(ValueError, match="at least 2 loop variations"):
        ev.validate({"weather": {"low": 0.3}}, loop)
    lv = ev.weather_levels(scene)
    assert lv[0] == 1.0 and len(lv) == 3 and all(0.3 <= x < 1 for x in lv[1:]) and ev.weather_levels({"variations": 3}) is None
    t = np.arange(0, 3 * loop, 1 / fps)
    w = ev.weather_at(scene, t, loop)
    assert np.abs(np.diff(np.concatenate([w, w[:1]]))).max() < 0.02  # no jump anywhere, also not from the last loop to the first
    assert np.allclose(ev.weather_at(scene, t + 3 * loop, loop), w) and np.allclose(w[: int((loop - 6) * fps)], 1.0)
    base = np.full((H, W, 3), 0.1, np.float32)
    rain = {"type": "particles", "id": "rain", "mask": None, "seed": 2, "params": {"kind": "rain", "count": 600, "opacity": 0.9}}
    def lit(prm, v, f, sc=scene):
        anim = ev.for_variant({"effects": [{**rain, "params": {**rain["params"], **prm}}], "_scene": sc}, v)
        assert validate_animation(anim) == []
        eff = rnd.build_effects(base, anim, W, H, n, fps, tmp_path)
        return rnd.compose_frame(base, eff, f, n, anim).astype(float) - rnd.compose_frame(base, [], f, n, anim).astype(float)
    low = int(np.argmin(lv))
    assert lit({"weather": 1.0}, low, 5).sum() < 0.8 * lit({}, low, 5).sum()     # lighter rain in that loop
    assert np.array_equal(lit({"weather": 1.0}, 0, 5), lit({}, 0, 5))            # the first loop is the configured rain
    assert np.array_equal(lit({}, low, 5), lit({}, low, 5, {"variations": 3, "loop_seconds": loop, "events": {}}))  # off: untouched
    # the last frame of a loop already shows the next loop's weather: the join is as smooth as any other frame step
    eff_a = rnd.build_effects(base, ev.for_variant({"effects": [{**rain, "params": {**rain["params"], "weather": 1.0}}], "_scene": scene}, low), W, H, n, fps, tmp_path)[0]
    eff_b = rnd.build_effects(base, ev.for_variant({"effects": [{**rain, "params": {**rain["params"], "weather": 1.0}}], "_scene": scene}, (low + 1) % 3), W, H, n, fps, tmp_path)[0]
    assert abs(eff_a.shown[-1] - eff_b.shown[0]) < 0.01 and abs(eff_a.shown[0] - lv[low]) < 1e-9
    # the sound follows the same curve
    sr = 4000
    spec = {"id": "r", "type": "noise", "gain_db": -12, "seed": 2, "variation_db": 0}
    def level(extra, at_s):
        c = Channel({**spec, **extra}, sr, 1, scene=scene)
        for _ in range(int(at_s)):
            c.render(sr)
        return float(np.sqrt((c.render(sr) ** 2).mean()))
    quiet, full = level({"weather": 1.0}, low * loop + 3), level({}, low * loop + 3)
    assert abs(quiet / full - lv[low]) < 0.05 and abs(level({"weather": 1.0}, 3) / level({}, 3) - 1) < 1e-6
    assert level({"weather": 1.0}, low * loop + 3) == quiet  # seeded
    c = Channel({**spec, "weather": 1.0}, sr, 1, scene={"loop_seconds": loop})
    assert c.weather == 0.0  # no scene weather: nothing changes


def test_surface_reflection_mirrors_only_the_moving_light_below_its_source(tmp_path):
    base = np.full((H, W, 3), 0.1, np.float32)
    fps, loop = 12, 20.0
    n = int(fps * loop)
    fire = {"type": "glow", "id": "fire", "mask": {"rect": [0.2, 0.3, 0.3, 0.5], "feather": 0}, "params": {"amount": 0.6, "radius": 0.01}}
    floor = {"type": "surface_reflection", "id": "floor", "mask": {"rect": [0.0, 0.6, 1.0, 1.0], "feather": 0}, "params": {"strength": 0.8}}
    def frame(effects, f=None):
        anim = {"effects": effects}
        assert validate_animation(anim) == []
        return rnd.compose_frame(base, rnd.build_effects(base, anim, W, H, n, fps, tmp_path), bright if f is None else f, n, anim).astype(int)
    bright = max(range(0, n, 5), key=lambda f: frame([fire], f).sum())  # a moment the fire is bright
    d = frame([fire, floor]) - frame([fire])
    assert d.min() >= 0 and d[: int(0.6 * H) - 1].max() == 0            # only adds light, only on the surface
    below, beside = d[int(0.6 * H):, int(0.2 * W):int(0.3 * W)], d[int(0.6 * H):, int(0.6 * W):]
    assert below.max() >= 4 and beside.max() == 0                        # under the fire, not across the room
    top_rows, bottom_rows = below[: below.shape[0] // 4].sum(), below[-below.shape[0] // 4:].sum()
    assert top_rows > bottom_rows                                        # nearest to the mirror line is strongest
    assert np.array_equal(frame([floor]), frame([]))                     # nothing moves: the painting is left alone
    assert (frame([{**floor, "params": {"strength": 0.8, "image": 0.5}}]) - frame([]))[int(0.6 * H):].max() > 0
    assert np.array_equal(frame([fire, floor], 0), frame([fire, floor], n))  # seamless
    # a flash in a window above the floor is mirrored too: the reflection is drawn after the lightning
    scene = {"events": {"lightning": {"per_loop": 1, "seed": 1, "distance": "close"}}, "loop_seconds": loop}
    storm = {"type": "lightning", "id": "storm", "mask": {"rect": [0.6, 0.1, 0.8, 0.5], "feather": 0}, "params": {"amount": 0.7}}
    anim = {"effects": [floor, storm], "_scene": scene}
    eff = rnd.build_effects(base, anim, W, H, n, fps, tmp_path)
    assert [e.cfg["id"] for e in eff] == ["storm", "floor"]
    pk = eff[0].flashes()[0][1]
    lit = rnd.compose_frame(base, eff, pk, n, anim).astype(int) - rnd.compose_frame(base, eff[:1], pk, n, anim).astype(int)
    assert lit[int(0.6 * H):, int(0.6 * W):int(0.8 * W)].max() >= 4
