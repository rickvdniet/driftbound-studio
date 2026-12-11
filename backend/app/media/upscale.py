"""Image upscaling for sharp 1440p/4K output.

Preferred: Real-ESRGAN (realesrgan-ncnn-vulkan, BSD-3-Clause). Runs on any Vulkan GPU, including Intel Iris Xe,
so no NVIDIA card is needed. Not bundled: download it once (see docs/SETUP.md) into tools/ or set
DRIFTBOUND_REALESRGAN. Fallback: OpenCV Lanczos + light sharpening (clearly labeled, lower quality).
"""
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from app.config.settings import REPO_ROOT, get_settings

MODEL = "realesrgan-x4plus"


def find_realesrgan() -> Path | None:
    s = get_settings()
    if s.realesrgan and Path(s.realesrgan).is_file():
        return Path(s.realesrgan)
    tools = REPO_ROOT / "tools"
    if tools.exists():
        for name in ("realesrgan-ncnn-vulkan.exe", "realesrgan-ncnn-vulkan"):
            hit = next(tools.rglob(name), None)
            if hit:
                return hit
    w = shutil.which("realesrgan-ncnn-vulkan")
    return Path(w) if w else None


def target_size(w: int, h: int, width: int) -> tuple[int, int]:
    """Output size for an upscale to `width`: exact 16:9 (e.g. 3840x2160) when the source is (nearly) 16:9,
    so rounding can't produce 3840x2161; otherwise the source's aspect, with an even height."""
    if abs(w / h - 16 / 9) < 0.02:
        return width, width * 9 // 16
    return width, max(2, int(round(h * width / w / 2)) * 2)


def _resize_to_width(img: np.ndarray, width: int) -> np.ndarray:
    h, w = img.shape[:2]
    tw, th = target_size(w, h, width)
    if (w, h) == (tw, th):
        return img
    s = max(tw / w, th / h)  # cover, then centre-crop the (at most a pixel or two of) excess
    nw, nh = max(tw, int(round(w * s))), max(th, int(round(h * s)))
    up = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LANCZOS4)
    x0, y0 = (nw - tw) // 2, (nh - th) // 2
    return up[y0:y0 + th, x0:x0 + tw]


def upscale(src: Path, out: Path, target_width: int = 3840) -> dict:
    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read image {src}")
    if img.shape[1] >= target_width:
        cv2.imwrite(str(out), _resize_to_width(img, target_width))
        return {"method": "none (already large enough)", "license": None, "from": list(img.shape[1::-1])}
    binary = find_realesrgan()
    if binary:
        with tempfile.TemporaryDirectory() as td:
            inp, res = Path(td) / "in.png", Path(td) / "out.png"
            cv2.imwrite(str(inp), img)
            cmd = [str(binary), "-i", str(inp), "-o", str(res), "-n", MODEL, "-s", "4", "-f", "png"]
            models = binary.parent / "models"
            if models.is_dir():
                cmd += ["-m", str(models)]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, cwd=binary.parent)
            up = cv2.imread(str(res), cv2.IMREAD_COLOR) if res.exists() else None
            if p.returncode != 0 or up is None:
                raise RuntimeError(f"Real-ESRGAN failed: {(p.stderr or p.stdout)[-400:]}")
        cv2.imwrite(str(out), _resize_to_width(up, target_width))
        return {"method": f"{MODEL} (Real-ESRGAN ncnn)", "license": "BSD-3-Clause", "from": list(img.shape[1::-1])}
    # Fallback: Lanczos + gentle unsharp mask. Fine for soft night scenes, visibly softer than Real-ESRGAN.
    up = _resize_to_width(img, target_width).astype(np.float32)
    blur = cv2.GaussianBlur(up, (0, 0), 1.2)
    sharp = np.clip(up + 0.35 * (up - blur), 0, 255).astype(np.uint8)
    cv2.imwrite(str(out), sharp)
    return {"method": "lanczos+unsharp (fallback: install Real-ESRGAN for better detail)", "license": None,
            "from": list(img.shape[1::-1]), "fallback": True,
            "warning": "Real-ESRGAN not found: upscaled with Lanczos + sharpening (softer). See docs/SETUP.md."}
