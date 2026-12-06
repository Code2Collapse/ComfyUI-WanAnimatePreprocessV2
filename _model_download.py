"""One-click download of this pack's model files (L7.19, owner D0.46: an auto-download option on every backend).

The nodes already download a missing file during a run when their ``allow_download`` input is ticked (L7.100). This
module is the explicit button: the user asks for one named model, the server fetches it into the folder the loader
reads, and the browser polls the progress. It never runs on its own.

Safety (route-install-safety): the request names a model ID from the fixed table below, never a URL or a path; the
destination is built from the table and must resolve inside ComfyUI's models folder; HF files are pinned to a commit;
the body must carry ``consent: true``; the global "never download" switch (C2C_NO_DOWNLOADS /
c2c.models.neverDownload) refuses. Files go through ``_fetch.fetch_file`` (resumable, size-checked, renamed into
place only when complete). URLs verified live with HEAD requests on 2026-12-06 (docs/evidence/L7.19).
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Dict, Optional

log = logging.getLogger("WanAnimatePreprocessV2.model_download")

# id -> where it comes from and where the loader looks for it (folder under models_dir + file name).
MODELS: Dict[str, dict] = {
    "face_landmarker": {
        "label": "MediaPipe Face Landmarker (blendshape / tflite gaze)",
        "url": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/"
               "face_landmarker.task",
        "folder": "mediapipe", "file": "face_landmarker.task", "size": 3_758_596, "min_size": 100_000,
    },
    "l2cs_gaze360": {
        "label": "L2CS-Net gaze360 weights (gaze engine l2cs)",
        "url": "https://huggingface.co/tianfxc/l2cs/resolve/424a499580d1217b57f8f1f3c2a5582c30cd6610/"
               "L2CSNet_gaze360.pkl",
        "folder": "gaze", "file": "L2CSNet_gaze360.pkl", "size": 95_849_977, "min_size": 1_000_000,
    },
    "nlf_l_multi": {
        "label": "NLF 3D pose TorchScript v0.3.2 (Pose 3D Refine NLF)",
        "url": "https://github.com/isarandi/nlf/releases/download/v0.3.2/nlf_l_multi_0.3.2.torchscript",
        "folder": "nlf", "file": "nlf_l_multi.torchscript", "size": 493_117_974, "min_size": 1_000_000,
    },
}

_LOCK = threading.Lock()
_JOBS: Dict[str, dict] = {}       # id -> {"state": running|done|error, "error": str, "path": str}


class DownloadRefused(Exception):
    """A request the server will not act on (HTTP 400/403). ``status`` is the HTTP code."""

    def __init__(self, msg: str, status: int = 400):
        super().__init__(msg)
        self.status = status


def _models_root() -> str:
    import folder_paths  # type: ignore
    return os.path.realpath(folder_paths.models_dir)


def dest_path(model_id: str) -> str:
    """The absolute file path for a known model ID; refuses unknown IDs and anything outside models_dir."""
    if not isinstance(model_id, str) or model_id not in MODELS:
        raise DownloadRefused(f"unknown model id {model_id!r}; known: {sorted(MODELS)}", 400)
    spec = MODELS[model_id]
    root = _models_root()
    dest = os.path.realpath(os.path.join(root, spec["folder"], spec["file"]))
    if os.path.commonpath([root, dest]) != root or dest == root:
        raise DownloadRefused(f"destination for {model_id!r} is outside the models folder", 400)
    return dest


def _never() -> bool:
    try:
        from ._download_policy import never_download
    except Exception:  # noqa: BLE001 - bare import in a test
        from _download_policy import never_download  # type: ignore
    return bool(never_download())


def status() -> list:
    out = []
    for mid, spec in MODELS.items():
        try:
            path = dest_path(mid)
        except Exception as exc:  # noqa: BLE001
            out.append({"id": mid, "label": spec["label"], "error": str(exc)})
            continue
        job = dict(_JOBS.get(mid) or {})
        part = path + ".part"
        have = os.path.getsize(part) if os.path.exists(part) else 0
        out.append({"id": mid, "label": spec["label"], "path": path, "installed": os.path.isfile(path),
                    "size": spec["size"], "downloaded": have, "state": job.get("state", ""),
                    "error": job.get("error", "")})
    return out


def _run(model_id: str, dest: str) -> None:
    spec = MODELS[model_id]
    try:
        try:
            from ._fetch import fetch_file
        except Exception:  # noqa: BLE001
            from _fetch import fetch_file  # type: ignore
        fetch_file(spec["url"], dest, min_size=spec["min_size"])
        if spec.get("size") and os.path.getsize(dest) != spec["size"]:
            log.warning("[model_download] %s: size %s differs from the verified %s", model_id,
                        os.path.getsize(dest), spec["size"])
        _JOBS[model_id] = {"state": "done", "error": "", "path": dest}
        log.info("[model_download] %s installed at %s", model_id, dest)
    except BaseException as exc:  # noqa: BLE001 - report every failure to the button
        _JOBS[model_id] = {"state": "error", "error": f"{type(exc).__name__}: {exc}", "path": dest}
        log.warning("[model_download] %s failed: %s", model_id, exc)


def start(model_id, consent, *, background: bool = True) -> dict:
    """Begin downloading one model. Raises DownloadRefused; returns the job state."""
    if consent is not True:
        raise DownloadRefused("download needs explicit consent (consent: true)", 403)
    if _never():
        raise DownloadRefused("downloads are switched off (C2C 'Never download models' / C2C_NO_DOWNLOADS)", 403)
    dest = dest_path(model_id)
    if os.path.isfile(dest):
        return {"id": model_id, "state": "done", "path": dest, "already": True}
    with _LOCK:
        if (_JOBS.get(model_id) or {}).get("state") == "running":
            return {"id": model_id, "state": "running", "path": dest}
        _JOBS[model_id] = {"state": "running", "error": "", "path": dest}
    if background:
        threading.Thread(target=_run, args=(model_id, dest), daemon=True, name=f"wapv2-dl-{model_id}").start()
    else:
        _run(model_id, dest)
    return {"id": model_id, **_JOBS[model_id]}


_REGISTERED = False


def register_routes() -> bool:
    """GET /wapv2/models (status) and POST /wapv2/models/download {id, consent}. Idempotent; False offline."""
    global _REGISTERED
    if _REGISTERED:
        return True
    try:
        from aiohttp import web
        from server import PromptServer  # type: ignore
        routes = PromptServer.instance.routes
    except Exception as exc:  # noqa: BLE001 - pytest / headless import
        log.debug("[model_download] routes not registered: %s", exc)
        return False

    @routes.get("/wapv2/models")
    async def _models(_req):  # noqa: ANN001
        return web.json_response({"models": status()})

    @routes.post("/wapv2/models/download")
    async def _download(req):  # noqa: ANN001
        try:
            body = await req.json()
        except Exception:  # noqa: BLE001
            return web.json_response({"error": "body must be JSON"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": "body must be a JSON object"}, status=400)
        try:
            return web.json_response(start(body.get("id"), body.get("consent")))
        except DownloadRefused as exc:
            return web.json_response({"error": str(exc)}, status=exc.status)

    _REGISTERED = True
    return True
