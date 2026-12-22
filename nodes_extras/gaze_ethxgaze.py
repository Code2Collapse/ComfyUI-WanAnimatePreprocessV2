"""WanGazeETHXGazeV2 — replace iris_data gaze with ETH-XGaze inference.

Reference: Zhang et al., ECCV 2020. https://github.com/xucong-zhang/ETH-XGaze

This node consumes a Wan-Animate POSEDATA bundle (which already carries
iBUG-68 ``keypoints_face`` per frame plus an existing MediaPipe-based
``iris_data`` list) and replaces the per-frame ``left_gaze`` / ``right_gaze``
dicts with predictions from the ETH-XGaze ResNet-50 gaze regressor.

Why
---
MediaPipe iris triangulation gives a usable but jittery vector that
collapses on extreme yaw / partial occlusion. ETH-XGaze is the current
academic SOTA for in-the-wild gaze estimation (±2.5° accuracy on the
benchmark), so the resulting iris_data is a strict improvement for the
Wan-Animate gaze conditioning + the UI editor's "current gaze" arrow.

Source of weights
-----------------
The pretrained checkpoint is NOT shipped with the repo. The node looks
for ``epoch_24_ckpt.pth.tar`` in the following locations, in order:

1.  ``ComfyUI/models/ethxgaze/`` (preferred — registered as a
    ``folder_paths`` key so users can drop the file there).
2.  ``third_party/ETH-XGaze/ckpt/``.
3.  Any path the user supplies via the ``checkpoint_path_override`` widget.

Download: https://drive.google.com/file/d/1Ma6zJrECNTjo_mToZ5GKk7EF-0FS4nEC
(verified working 2026-07-24; the previous ID this comment cited,
1Jy6rgmUYK-_nGcvldcF4qIK46t6mNk0c, is dead/permission-denied and was
silently causing every "ethxgaze" gaze_engine request to fall back to
blendshape_head_corrected. Re-check the ETH-XGaze repo README if this
one also rots — Google Drive links are not stable long-term.)

Output
------
The node deep-copies the input POSEDATA and writes new ``left_gaze`` /
``right_gaze`` entries (shape compatible with the existing pipeline:
``yaw_rad``, ``pitch_rad``, ``dx``, ``dy``, ``magnitude_norm``,
``source``).  ETH-XGaze predicts a single face-level gaze vector — we
copy it to both eyes since the model was trained on a normalised face
crop, not per-eye.  Source field is ``"ethxgaze"``.
"""

from __future__ import annotations

import logging
import math
import os
import sys
from pathlib import Path
from copy import deepcopy
from typing import Optional

import numpy as np
import torch

from .._is_changed_util import hash_args_and_kwargs
from .. import _curve_export as _CE

try:
    import folder_paths  # type: ignore
except Exception:                              # ComfyUI not in path (tests)
    folder_paths = None


def _c2c_interrupt_check():
    """L9.525: raise ComfyUI's InterruptProcessingException when Stop was pressed; no-op outside ComfyUI."""
    try:
        import comfy.model_management as _c2c_mm
    except Exception:  # noqa: BLE001 - stand-alone / tests without ComfyUI
        return
    _c2c_mm.throw_exception_if_processing_interrupted()


log = logging.getLogger(__name__)


# ── third_party / model-path resolution ──────────────────────────────
def _third_party_root() -> Path:
    """``D:\\PROJECT\\Custom_Nodes\\third_party\\ETH-XGaze`` (or wherever
    the repo was cloned). We walk up from this file to ``Custom_Nodes``."""
    here = Path(__file__).resolve()
    # nodes_extras/ -> ComfyUI-WanAnimatePreprocessV2/ -> Custom_Nodes/
    custom_nodes = here.parents[2]
    return custom_nodes / "third_party" / "ETH-XGaze"


def _ensure_eth_xgaze_on_path() -> None:
    p = str(_third_party_root())
    if p not in sys.path:
        sys.path.insert(0, p)


_GAZE_FOLDER_KEY = "ethxgaze"


def _register_gaze_folder() -> None:
    """Register ``ComfyUI/models/ethxgaze/`` with folder_paths so users
    can drop the checkpoint into the standard models tree."""
    if folder_paths is None:
        return
    try:
        # Already registered?
        if _GAZE_FOLDER_KEY in folder_paths.folder_names_and_paths:
            return
        models_dir = Path(folder_paths.models_dir) / "ethxgaze"
        models_dir.mkdir(parents=True, exist_ok=True)
        folder_paths.add_model_folder_path(
            _GAZE_FOLDER_KEY, str(models_dir), is_default=True,
        )
    except Exception as e:
        log.debug("ETH-XGaze folder registration skipped: %s", e)


_register_gaze_folder()


def _list_candidate_ckpts() -> list[Path]:
    """Return all .pth / .pth.tar candidates in the ComfyUI models dir
    and the third_party/ckpt dir, newest first."""
    out: list[Path] = []
    if folder_paths is not None:
        try:
            for root in folder_paths.get_folder_paths(_GAZE_FOLDER_KEY):
                p = Path(root)
                if not p.exists():
                    continue
                for f in p.iterdir():
                    if f.suffix in (".pth", ".tar") or f.name.endswith(".pth.tar"):
                        out.append(f)
        except Exception:
            pass
    tp_ckpt = _third_party_root() / "ckpt"
    if tp_ckpt.exists():
        for f in tp_ckpt.iterdir():
            if f.suffix in (".pth", ".tar") or f.name.endswith(".pth.tar"):
                out.append(f)
    # dedupe + sort by mtime
    seen, uniq = set(), []
    for f in out:
        rp = str(f.resolve())
        if rp in seen:
            continue
        seen.add(rp); uniq.append(f)
    uniq.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
    return uniq


def _resolve_checkpoint(override: str = "") -> Path:
    if override and override.strip():
        p = Path(override.strip())
        if p.is_file():
            return p
        log.warning("ethxgaze: override path %s not found, falling back", p)
    cands = _list_candidate_ckpts()
    if cands:
        return cands[0]
    raise FileNotFoundError(
        "ETH-XGaze checkpoint not found. Drop `epoch_24_ckpt.pth.tar` into "
        f"`ComfyUI/models/{_GAZE_FOLDER_KEY}/` or `third_party/ETH-XGaze/ckpt/`. "
        "Get it from https://github.com/xucong-zhang/ETH-XGaze (README link)."
    )


def _list_ckpt_choices() -> list[str]:
    cands = _list_candidate_ckpts()
    if not cands:
        return ["<none — drop epoch_24_ckpt.pth.tar in models/ethxgaze/>"]
    # Use relative-ish names so the combo widget is readable.
    return [str(p) for p in cands]


# ── face_model.txt — 68×3 generic 3D landmarks (mm) ──────────────────
def _load_face_model_68() -> Optional[np.ndarray]:
    # The in-repo copy ships with the pack (nodes_extras/ethxgaze/face_model.txt);
    # the third_party clone is only a dev fallback.
    #
    # IMPORTANT: ETH-XGaze's face_model.txt is the 50-point sparse 3D model
    # (verified identical to upstream xucong-zhang/ETH-XGaze), NOT 68 points —
    # we only ever index it up to 29 (see _FACE_MODEL_SUBSET_IDX). The old check
    # required exactly (68, 3), so it REJECTED the real file and raised a bogus
    # "third_party missing" error. Accept any (N, 3) with enough rows instead.
    min_rows = max(_FACE_MODEL_SUBSET_IDX) + 1
    for fm in (Path(__file__).parent / "ethxgaze" / "face_model.txt",
               _third_party_root() / "face_model.txt"):
        if not fm.is_file():
            continue
        try:
            arr = np.loadtxt(str(fm))
            if arr.ndim == 2 and arr.shape[1] == 3 and arr.shape[0] >= min_rows:
                return arr.astype(np.float64)
            log.warning("ethxgaze: face_model.txt has unexpected shape %s (need (>=%d, 3))",
                        getattr(arr, "shape", None), min_rows)
        except Exception as e:
            log.warning("ethxgaze: failed to load face_model.txt: %s", e)
    return None


# Subset of face_model rows used for solvePnP (mirrors demo.py exactly).
# face_model_load[20,23,26,29,15,19] correspond to:
#   right-eye outer (36), right-eye inner (39), left-eye inner (42),
#   left-eye outer (45), nose-left  (31), nose-right (35) in iBUG-68.
_FACE_MODEL_SUBSET_IDX = [20, 23, 26, 29, 15, 19]
# BUG FIX (2026-07-24): this module read raw dlib/iBUG-68 indices
# (36,39,42,45,31,35) directly against `meta['keypoints_face']`, but that
# array is NOT 0-indexed dlib — see the "CRITICAL INDEXING NOTE" at
# nodes.py:674 (verified there in May 2026 with live diagnostics, and
# already correctly applied to _RIGHT_EYE_IDX/_LEFT_EYE_IDX in this same
# file): index 0 of keypoints_face is a body-anchor point, and the 68
# dlib landmarks live at slots 1-68 (dlib N -> array[N+1]). Reading
# without the +1 offset pulled each "eye corner" from one slot early —
# in the densely-packed eye/brow region that lands on a DIFFERENT real
# landmark, not empty space, so solvePnP silently fit a plausible-looking
# but wrong head pose (confirmed live: the 6 points clustered off the
# true eye corners, and the resulting normalized face crop came out
# heavily rotated/mis-cropped instead of upright).
_IBUG68_PNP_IDX        = [37, 40, 43, 46, 32, 36]


# ── ETH-XGaze inference helpers ──────────────────────────────────────
def _build_camera_matrix(W: int, H: int) -> np.ndarray:
    """Fallback intrinsics when no per-clip calibration is available.
    Mirrors the in-pipeline assumption used by head_pose_6dof.py.

    BUG FIX (2026-07-24): this used to multiply by an extra 1.2 that
    head_pose_6dof.py's own ``focal = max(W, H)`` does NOT have, despite
    the docstring above claiming parity. That 20% focal error biased
    every solvePnP head-pose estimate this module produces, which fed
    straight into both the face-normalization warp (visibly wrong crops
    — over-zoomed, badly framed) and the camera-frame denormalization
    (large, systematically-wrong gaze angles on dead-on-camera test
    photos where the true answer is ~0°). Confirmed against gaze_3d.py's
    independent ``focal = image_w`` convention too — both agree with
    head_pose_6dof.py whenever W >= H (true for both regression photos),
    so this file was the outlier, not the other two."""
    focal = max(W, H)
    return np.array([
        [focal, 0.0,   W / 2.0],
        [0.0,   focal, H / 2.0],
        [0.0,   0.0,   1.0],
    ], dtype=np.float64)


def _estimate_head_pose(landmarks_2d_6: np.ndarray,
                        face_model_6: np.ndarray,
                        cam: np.ndarray,
                        dist: np.ndarray):
    import cv2
    object_pts = face_model_6.reshape(6, 1, 3).astype(np.float64)
    image_pts  = landmarks_2d_6.reshape(6, 1, 2).astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(
        object_pts, image_pts, cam, dist, flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok:
        return None
    ok2, rvec, tvec = cv2.solvePnP(
        object_pts, image_pts, cam, dist, rvec, tvec, True,
    )
    if not ok2:
        return None
    return rvec, tvec


def _normalize_face(img_bgr: np.ndarray,
                    face_model_6: np.ndarray,
                    landmarks_2d_6: np.ndarray,
                    rvec: np.ndarray, tvec: np.ndarray,
                    cam: np.ndarray):
    """Mirror of demo.normalizeData_face — returns (224x224 BGR crop, R).

    ``R`` is the normalization rotation (camera→normalized). The predicted gaze
    is in the normalized frame and MUST be rotated back by ``R.T`` to the camera
    frame (denormalization); without it the gaze direction is wrong. Returns
    ``(None, None)`` on failure.
    """
    import cv2
    focal_norm     = 960
    distance_norm  = 600
    roi_size       = (224, 224)

    hR = cv2.Rodrigues(rvec)[0]
    ht = tvec.reshape((3, 1))
    Fc = np.dot(hR, face_model_6.T) + ht
    two_eye_center = np.mean(Fc[:, 0:4], axis=1).reshape((3, 1))
    nose_center    = np.mean(Fc[:, 4:6], axis=1).reshape((3, 1))
    face_center    = np.mean(np.concatenate((two_eye_center, nose_center), axis=1),
                             axis=1).reshape((3, 1))
    distance = np.linalg.norm(face_center)
    if distance < 1e-6:
        return None, None
    z_scale = distance_norm / distance
    cam_norm = np.array([
        [focal_norm, 0,          roi_size[0] / 2],
        [0,          focal_norm, roi_size[1] / 2],
        [0,          0,          1.0],
    ], dtype=np.float64)
    S = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, z_scale],
    ], dtype=np.float64)
    hRx = hR[:, 0]
    forward = (face_center / distance).reshape(3)
    down = np.cross(forward, hRx); n = np.linalg.norm(down)
    if n < 1e-6:
        return None, None
    down /= n
    right = np.cross(down, forward); n = np.linalg.norm(right)
    if n < 1e-6:
        return None, None
    right /= n
    R = np.c_[right, down, forward].T
    try:
        cam_inv = np.linalg.inv(cam)
    except np.linalg.LinAlgError:
        return None, None
    W = np.dot(np.dot(cam_norm, S), np.dot(R, cam_inv))
    return cv2.warpPerspective(img_bgr, W, roi_size), R


def _denormalize_pitchyaw(pitch_n: float, yaw_n: float, R: np.ndarray):
    """Rotate a normalized-frame gaze (pitch,yaw) back to the camera frame.

    Uses the ETH-XGaze convention. ``R`` is camera→normalized, so the inverse
    rotation (normalized→camera) is ``R.T``.
    """
    import math
    gx = -math.cos(pitch_n) * math.sin(yaw_n)
    gy = -math.sin(pitch_n)
    gz = -math.cos(pitch_n) * math.cos(yaw_n)
    v = np.array([gx, gy, gz], dtype=np.float64)
    v_cam = R.T @ v
    nrm = float(np.linalg.norm(v_cam))
    if nrm < 1e-8:
        return pitch_n, yaw_n
    v_cam /= nrm
    pitch_c = math.asin(max(-1.0, min(1.0, -float(v_cam[1]))))
    yaw_c = math.atan2(-float(v_cam[0]), -float(v_cam[2]))
    return pitch_c, yaw_c


# ImageNet stats (matches ETH-XGaze demo.py).
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _to_input_tensor(face_bgr_224: np.ndarray, device: torch.device) -> torch.Tensor:
    rgb = face_bgr_224[:, :, [2, 1, 0]].astype(np.float32) / 255.0
    rgb = (rgb - _MEAN) / _STD
    t = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).contiguous()
    return t.to(device)


_MODEL_CACHE: dict[str, "torch.nn.Module"] = {}


def _release_gaze_cache() -> None:
    _MODEL_CACHE.clear()


try:
    from ._c2c_memguard import register as _c2c_memguard_register
    _c2c_memguard_register(
        "wap.gaze_ethxgaze",
        _release_gaze_cache,
        lambda: bool(_MODEL_CACHE),
    )
except Exception:
    pass


def _load_gaze_model(ckpt_path: Path, device: torch.device) -> "torch.nn.Module":
    key = f"{ckpt_path.resolve()}|{device}"
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    # Prefer the in-repo gaze_network (ships with the pack so it works on a
    # fresh box with no clone); fall back to a third_party clone for dev.
    try:
        from .ethxgaze import gaze_network                             # type: ignore
    except Exception:
        _ensure_eth_xgaze_on_path()
        from model import gaze_network                                 # type: ignore
    net = gaze_network()
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state", ckpt) if isinstance(ckpt, dict) else ckpt
    net.load_state_dict(sd, strict=True)
    net.to(device).eval()
    _MODEL_CACHE[key] = net
    return net


def _images_input_to_uint8(images) -> Optional[np.ndarray]:
    """Convert a ComfyUI IMAGE tensor (B,H,W,3 float 0..1) to a list-shaped
    uint8 ndarray BGR (B,H,W,3) — same convention as cv2 expects."""
    if images is None:
        return None
    if isinstance(images, torch.Tensor):
        arr = images.detach().cpu().numpy()
    else:
        arr = np.asarray(images)
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.ndim != 4 or arr.shape[-1] != 3:
        return None
    arr = np.clip(arr, 0.0, 1.0)
    rgb_u8 = (arr * 255.0 + 0.5).astype(np.uint8)
    return rgb_u8[..., [2, 1, 0]]                # RGB -> BGR


def _patch_gaze_entry(entry: dict, eye_name: str,
                      yaw_rad: float, pitch_rad: float) -> None:
    """Mirror of face_expression_editor_ui._apply_gaze_override_to_iris_entry
    but with ``source='ethxgaze'``."""
    key = f"{eye_name}_gaze"
    g = entry.get(key) if isinstance(entry.get(key), dict) else {}
    # Direction in screen space — image-Y is down so flip pitch.
    # BUG FIX (2026-07-24): dx was missing the leading negative sign that
    # every other engine in this file uses for the identical formula (see
    # nodes.py's L2CS branch `_dx = -math.sin(_yaw) * math.cos(_pitch)`
    # and its blendshape-only branch, both negated). Left un-negated,
    # ETH-XGaze's arrow pointed the opposite horizontal direction from
    # every other gaze_engine option for the same physical yaw.
    dx = -math.sin(yaw_rad) * math.cos(pitch_rad)
    dy = -math.sin(pitch_rad)
    mag = float(math.hypot(dx, dy))
    if mag > 1e-6:
        dx /= mag; dy /= mag
    # Same magnitude convention as nodes.py's engine dispatch (hypot of the
    # per-axis ratios) — this was additive (|yaw|/30 + |pitch|/25) which
    # inflated magnitude up to ~40% vs every other engine for the same
    # physical gaze, making the ethxgaze arrow read "stronger" than it is.
    mag_norm = min(1.0, math.hypot(yaw_rad / math.radians(30.0),
                                   pitch_rad / math.radians(25.0)))
    g["yaw_rad"]        = float(yaw_rad)
    g["pitch_rad"]      = float(pitch_rad)
    g["dx"]             = round(float(dx), 4)
    g["dy"]             = round(float(dy), 4)
    g["magnitude_norm"] = round(mag_norm, 4)
    g["source"]         = "ethxgaze"
    entry[key] = g


def gaze_curve_payloads(bundle: dict, info: str = "") -> dict:
    """Per-frame left/right gaze curves (degrees) from a POSEDATA bundle's iris_data."""
    iris = (bundle or {}).get("iris_data") or []
    cols = {"left_yaw_deg": [], "left_pitch_deg": [], "right_yaw_deg": [],
            "right_pitch_deg": [], "source": []}
    chan = []
    for entry in iris:
        entry = entry if isinstance(entry, dict) else {}
        lg = entry.get("left_gaze") if isinstance(entry.get("left_gaze"), dict) else {}
        rg = entry.get("right_gaze") if isinstance(entry.get("right_gaze"), dict) else {}
        ly, lp = _CE.deg(lg.get("yaw_rad")), _CE.deg(lg.get("pitch_rad"))
        ry, rp = _CE.deg(rg.get("yaw_rad")), _CE.deg(rg.get("pitch_rad"))
        cols["left_yaw_deg"].append(ly); cols["left_pitch_deg"].append(lp)
        cols["right_yaw_deg"].append(ry); cols["right_pitch_deg"].append(rp)
        cols["source"].append(lg.get("source") or rg.get("source"))
        ys = [v for v in (ly, ry) if v is not None]
        ps = [v for v in (lp, rp) if v is not None]
        chan.append((0.0, 0.0, 0.0,
                     (sum(ps) / len(ps)) if ps else None,
                     (sum(ys) / len(ys)) if ys else None, 0.0))
    meta = {"node": "WanGazeETHXGazeV2", "info": info}
    return {"csv": _CE.to_csv(cols), "json": _CE.to_json(cols, meta), "chan": _CE.to_chan(chan)}


# ── Node ─────────────────────────────────────────────────────────────
class WanGazeETHXGazeV2:
    CATEGORY    = "WanAnimatePreprocessV2/extras"
    DESCRIPTION = (
        "Replace pose_data['iris_data'] gaze vectors with predictions from "
        "the ETH-XGaze ResNet-50 model (ECCV 2020). Requires the pretrained "
        "checkpoint epoch_24_ckpt.pth.tar in ComfyUI/models/ethxgaze/."
    )
    RETURN_TYPES = ("POSEDATA", "STRING")
    RETURN_NAMES = ("pose_data", "info")
    OUTPUT_TOOLTIPS = (
        "Copy of the POSEDATA bundle with iris_data left_gaze and right_gaze updated from ETH-XGaze predictions. Connect to Draw ViT Pose (V2) or Wan Iris ControlNet Conditioning (V2).",
        "Plain-text summary of predicted frames, skipped frame counts, compute device, checkpoint, and blend factor. Connect to a text display or logging node.",
    )
    FUNCTION     = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pose_data": ("POSEDATA", {
                    "tooltip": "POSEDATA bundle from the V2 preprocessor (with iBUG-68 keypoints_face).",
                }),
                "images": ("IMAGE", {
                    "tooltip": "Same RGB image stack the POSEDATA was computed from. Used for the 224x224 face normalisation.",
                }),
                "checkpoint": (_list_ckpt_choices(), {
                    "tooltip": "ETH-XGaze pretrained weights. Auto-discovered from models/ethxgaze/ and third_party/ETH-XGaze/ckpt/.",
                }),
            },
            "optional": {
                "checkpoint_path_override": ("STRING", {
                    "default": "",
                    "tooltip": "Absolute path to override the dropdown selection. Empty = use the dropdown.",
                }),
                "device": (["auto", "cuda", "cpu"], {"default": "auto",
                                                    "tooltip": "Compute device for ETH-XGaze ResNet-50 inference. 'auto' picks CUDA when available and falls back to CPU."}),
                "blend": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "0 = keep original iris_data gaze, 1 = full ETH-XGaze. Useful to smooth-blend in the new model.",
                }),
                "batch_size": ("INT", {
                    "default": 8, "min": 1, "max": 64, "step": 1,
                    "tooltip": "Number of normalised face crops fed through gaze_network per forward pass.",
                }),
                "curve_export": (_CE.CURVE_EXPORT_CHOICES, {"default": "off", "tooltip": (
                    "Also write the per-frame gaze curves (after this node) to a file in the ComfyUI output "
                    "folder: 'csv' (columns frame, left_yaw_deg, left_pitch_deg, right_yaw_deg, "
                    "right_pitch_deg, source), 'json' (same curves + run summary), 'chan' (Nuke .chan for an "
                    "Axis node: rx = mean pitch, ry = mean yaw, in degrees) or 'all'. 'off' writes nothing; "
                    "the outputs never change.")}),
                "curve_export_prefix": ("STRING", {"default": "c2c_curves/gaze",
                                                   "tooltip": _CE._PREFIX_TOOLTIP}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    # ── core ──
    def run(self, pose_data, images, checkpoint,
            checkpoint_path_override: str = "",
            device: str = "auto",
            blend: float = 1.0,
            batch_size: int = 8,
            curve_export: str = "off",
            curve_export_prefix: str = "c2c_curves/gaze"):
        if isinstance(images, torch.Tensor):
            if images.ndim != 4 or images.shape[-1] != 3:
                raise ValueError(
                    f"WanGazeETHXGazeV2: images expected (B,H,W,3); got {tuple(images.shape)}"
                )
        with torch.inference_mode():
            result = self._run_impl(
                pose_data, images, checkpoint,
                checkpoint_path_override, device, blend, batch_size,
            )
        return _CE.export_result(curve_export, curve_export_prefix, result,
                                 lambda: gaze_curve_payloads(result[0], result[1]))

    def _run_impl(self, pose_data, images, checkpoint,
            checkpoint_path_override: str = "",
            device: str = "auto",
            blend: float = 1.0,
            batch_size: int = 8):
        import cv2

        target_metas = pose_data.get("pose_metas_original") or pose_data.get("pose_metas")
        if not target_metas:
            raise ValueError("pose_data has no 'pose_metas_original' / 'pose_metas'.")

        face_model_68 = _load_face_model_68()
        if face_model_68 is None:
            raise FileNotFoundError(
                "ETH-XGaze face_model.txt could not be loaded. It ships in-repo at "
                "nodes_extras/ethxgaze/face_model.txt (50x3) — restore it from the "
                "repo if it was deleted."
            )
        face_model_6 = face_model_68[_FACE_MODEL_SUBSET_IDX, :]

        # Pick checkpoint: explicit override > combo selection > auto.
        path_candidate = checkpoint_path_override.strip() or (
            "" if str(checkpoint).startswith("<none") else str(checkpoint)
        )
        ckpt_path = _resolve_checkpoint(path_candidate)

        # Device.
        if device == "cuda" or (device == "auto" and torch.cuda.is_available()):
            dev = torch.device("cuda")
        else:
            dev = torch.device("cpu")

        net = _load_gaze_model(ckpt_path, dev)

        imgs_bgr = _images_input_to_uint8(images)
        if imgs_bgr is None:
            raise ValueError("`images` must be an IMAGE tensor (B,H,W,3 float in [0,1]).")
        n_imgs = imgs_bgr.shape[0]
        n_frames = len(target_metas)
        if n_imgs < n_frames:
            log.warning("ethxgaze: only %d images for %d frames — re-using last image for the tail.", n_imgs, n_frames)

        # Make sure iris_data is a per-frame list of dicts in the bundle
        # (some upstream paths emit it shorter than the pose_metas list).
        src_iris = pose_data.get("iris_data") or []
        new_iris: list[dict] = []
        for i in range(n_frames):
            v = src_iris[i] if i < len(src_iris) and isinstance(src_iris[i], dict) else {}
            new_iris.append(deepcopy(v))

        dist = np.zeros((4, 1), dtype=np.float64)
        b = max(1, int(batch_size))

        # 1) Build all valid face crops + remember which frame each belongs to.
        crops:   list[np.ndarray] = []
        crop_fi: list[int]        = []
        crop_R:  list             = []   # per-crop normalization rotation (for denorm)
        n_no_face = 0
        n_pnp_fail = 0
        n_warp_fail = 0
        for f_idx, meta in enumerate(target_metas):
            _c2c_interrupt_check()  # L9.525 Stop button
            kps = meta.get("keypoints_face")
            if kps is None:
                n_no_face += 1; continue
            kps_arr = np.asarray(kps, dtype=np.float64)
            if kps_arr.ndim != 2 or kps_arr.shape[0] < 68:
                n_no_face += 1; continue
            img_idx = min(f_idx, n_imgs - 1)
            img_bgr = imgs_bgr[img_idx]
            H, W = img_bgr.shape[:2]
            cam = _build_camera_matrix(W, H)
            # iBUG-68 PnP subset — upstream delivers NORMALISED [0,1] coords;
            # cv2.solvePnP needs pixel coords, so scale by image dimensions.
            lms6 = kps_arr[_IBUG68_PNP_IDX, :2].copy()
            lms6[:, 0] *= W
            lms6[:, 1] *= H
            if os.environ.get("C2C_ETHXGAZE_DEBUG"):
                import cv2 as _cv2dbg2
                _dbg_dir2 = Path(os.environ.get("TEMP", ".")) / "c2c_ethxgaze_debug"
                _dbg_dir2.mkdir(parents=True, exist_ok=True)
                _annot = img_bgr.copy()
                _labels = ["R_out(36)", "R_in(39)", "L_in(42)", "L_out(45)", "nose_L(31)", "nose_R(35)"]
                _colors = [(0,0,255),(0,128,255),(0,255,255),(0,255,0),(255,0,0),(255,0,255)]
                for _pi, (_px, _py) in enumerate(lms6):
                    _cv2dbg2.circle(_annot, (int(_px), int(_py)), 4, _colors[_pi], -1)
                    _cv2dbg2.putText(_annot, _labels[_pi], (int(_px)+5, int(_py)-5),
                                     _cv2dbg2.FONT_HERSHEY_SIMPLEX, 0.4, _colors[_pi], 1, _cv2dbg2.LINE_AA)
                _cv2dbg2.imwrite(str(_dbg_dir2 / f"lms6_frame{f_idx:03d}.png"), _annot)
            pose = _estimate_head_pose(lms6, face_model_6, cam, dist)
            if pose is None:
                n_pnp_fail += 1; continue
            rvec, tvec = pose
            crop, Rmat = _normalize_face(img_bgr, face_model_6, lms6, rvec, tvec, cam)
            if crop is None:
                n_warp_fail += 1; continue
            crops.append(crop); crop_fi.append(f_idx); crop_R.append(Rmat)

        # 2) Batched inference.
        n_pred = 0
        for i0 in range(0, len(crops), b):
            _c2c_interrupt_check()  # L9.525 Stop button
            batch = crops[i0:i0 + b]
            if not batch:
                break
            ts = [_to_input_tensor(c, dev) for c in batch]
            x = torch.cat(ts, dim=0)
            y = net(x).detach().cpu().numpy()
            for k, (pitch_yaw) in enumerate(y):
                pitch_rad = float(pitch_yaw[0])
                yaw_rad   = float(pitch_yaw[1])
                if os.environ.get("C2C_ETHXGAZE_DEBUG"):
                    import cv2 as _cv2dbg
                    _dbg_dir = Path(os.environ.get("TEMP", ".")) / "c2c_ethxgaze_debug"
                    _dbg_dir.mkdir(parents=True, exist_ok=True)
                    _cv2dbg.imwrite(str(_dbg_dir / f"crop_{i0+k:03d}.png"), batch[k])
                    log.warning(
                        "ETHXGAZE_DEBUG frame=%d raw_pitch_deg=%.2f raw_yaw_deg=%.2f "
                        "R_det=%.4f",
                        crop_fi[i0 + k], math.degrees(pitch_rad), math.degrees(yaw_rad),
                        float(np.linalg.det(crop_R[i0 + k])) if (i0 + k) < len(crop_R) else -999,
                    )
                # Denormalize: the network predicts gaze in the head-normalized
                # frame; rotate it back to the camera frame via the per-crop R.
                Rmat = crop_R[i0 + k] if (i0 + k) < len(crop_R) else None
                if Rmat is not None:
                    pitch_rad, yaw_rad = _denormalize_pitchyaw(pitch_rad, yaw_rad, Rmat)
                if os.environ.get("C2C_ETHXGAZE_DEBUG"):
                    log.warning(
                        "ETHXGAZE_DEBUG frame=%d denorm_pitch_deg=%.2f denorm_yaw_deg=%.2f",
                        crop_fi[i0 + k], math.degrees(pitch_rad), math.degrees(yaw_rad),
                    )
                fi = crop_fi[i0 + k]
                entry = new_iris[fi]
                # Blend with existing gaze if the user wants partial replacement.
                if blend < 1.0:
                    prev_l = entry.get("left_gaze")  or {}
                    prev_r = entry.get("right_gaze") or {}
                    py = (1.0 - blend) * float(prev_l.get("yaw_rad",   0.0)) + blend * yaw_rad
                    pp = (1.0 - blend) * float(prev_l.get("pitch_rad", 0.0)) + blend * pitch_rad
                    _patch_gaze_entry(entry, "left",  py, pp)
                    ry = (1.0 - blend) * float(prev_r.get("yaw_rad",   0.0)) + blend * yaw_rad
                    rp = (1.0 - blend) * float(prev_r.get("pitch_rad", 0.0)) + blend * pitch_rad
                    _patch_gaze_entry(entry, "right", ry, rp)
                else:
                    _patch_gaze_entry(entry, "left",  yaw_rad, pitch_rad)
                    _patch_gaze_entry(entry, "right", yaw_rad, pitch_rad)
                n_pred += 1

        out_bundle = dict(pose_data)
        out_bundle["iris_data"] = new_iris

        info = (
            f"WanGazeETHXGazeV2: predicted={n_pred}/{n_frames} frames | "
            f"no_face={n_no_face} | pnp_fail={n_pnp_fail} | warp_fail={n_warp_fail} | "
            f"device={dev.type} | ckpt={ckpt_path.name} | blend={blend:.2f}"
        )
        log.info(info)
        return (out_bundle, info)
