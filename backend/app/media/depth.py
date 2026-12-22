"""Depth map of an image (white = near, black = far), for a camera move with real depth (camera.parallax).

Uses Depth Anything V2 Small (Apache-2.0) on the CPU through onnxruntime; free and local. The model is not bundled:
put the .onnx file in tools/ (see docs/SETUP.md) or set DRIFTBOUND_DEPTH_MODEL. A hand-made depth PNG works too."""
from pathlib import Path

import cv2
import numpy as np

from app.config.settings import REPO_ROOT, get_settings

SIZE = 518
MEAN, STD = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])


def find_model() -> Path | None:
    s = get_settings()
    if s.depth_model and Path(s.depth_model).is_file():
        return Path(s.depth_model)
    tools = REPO_ROOT / "tools"
    # Only the Small model is Apache-2.0 (Base and Large are non-commercial), so only that name is picked up.
    return next(tools.rglob("depth_anything_v2_vits*.onnx"), None) if tools.exists() else None


def runtime_available() -> bool:
    import importlib.util
    return importlib.util.find_spec("onnxruntime") is not None


def missing() -> str | None:
    """What still has to be installed, or None when depth maps can be made."""
    if not find_model():
        return "The depth model is not installed yet: see docs/SETUP.md, section 'Depth maps'"
    if not runtime_available():
        return "The onnxruntime package is missing: see docs/SETUP.md, section 'Depth maps'"
    return None


def make_depth_map(src: Path, out: Path) -> dict:
    if missing():
        raise ValueError(missing())
    import onnxruntime as ort
    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read image {src}")
    model = find_model()
    x = cv2.cvtColor(cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    x = ((x.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
    sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    d = np.asarray(sess.run(None, {sess.get_inputs()[0].name: x})[0], np.float32).squeeze()
    lo, hi = np.percentile(d, (0.5, 99.5))
    if not hi > lo:
        raise ValueError("The model found no depth in this image")
    d = np.clip((d - lo) / (hi - lo), 0, 1)
    ih, iw = img.shape[:2]
    w = min(iw, 1920)
    # 16-bit, so slow gradients (floor, sky) stay smooth
    d = cv2.resize(d, (w, max(1, round(ih * w / iw))), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(str(out), (np.clip(d, 0, 1) * 65535).astype(np.uint16))
    return {"model": model.stem, "license": "Apache-2.0"}
