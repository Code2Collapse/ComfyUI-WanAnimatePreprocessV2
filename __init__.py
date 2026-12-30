# Copyright 2025-2026 Code2Collapse (https://github.com/Code2Collapse)
# Licensed under the Apache License, Version 2.0

# ── Memory guard: release pack-owned GPU caches when ComfyUI frees VRAM ──
try:
    from .nodes_extras._c2c_memguard import install as _c2c_memguard_install
    _c2c_memguard_install()
except Exception:  # noqa: BLE001 — never block the pack on a memory hook
    pass

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

WEB_DIRECTORY = "./js"

# L7.19: one-click model download (GET /wapv2/models, POST /wapv2/models/download). Guarded: never blocks the pack.
try:
    from ._model_download import register_routes as _wapv2_dl_routes
    _wapv2_dl_routes()
except Exception as _dl_exc:  # noqa: BLE001
    import logging as _dl_log
    _dl_log.getLogger(__name__).debug("model download routes skipped: %s", _dl_exc)

# L7.19: ONNX Runtime provider diagnostics (GET /wapv2/ort/diagnostics). Guarded: never blocks the pack.
try:
    from ._ort_diagnostics import register_routes as _wapv2_ort_routes
    _wapv2_ort_routes()
except Exception as _ort_exc:  # noqa: BLE001
    import logging as _ort_log
    _ort_log.getLogger(__name__).debug("ORT diagnostics route skipped: %s", _ort_exc)

# ViTPose / YOLO loaders use ONNX files under models/detection/, but ComfyUI's
# default folder_paths entry only whitelists .bin/.pt/etc.  Without .onnx the
# combo shows vitpose_h_wholebody_data.bin (a corrupt 2.5 GB blob) and hides the
# real vitpose_h_wholebody_model.onnx + yolov10m.onnx pair.
try:
    import folder_paths as _fp

    _det_entry = _fp.folder_names_and_paths.get("detection")
    if _det_entry:
        _det_dirs, _det_ext = _det_entry
        if ".onnx" not in _det_ext:
            _fp.folder_names_and_paths["detection"] = (_det_dirs, _det_ext | {".onnx"})
            _fp.filename_list_cache.pop("detection", None)
except Exception as _e:  # noqa: BLE001
    import logging as _logging
    _logging.getLogger(__name__).debug("detection .onnx extension patch skipped: %s", _e)

# Temporal smoothing utilities (Kalman / EMA) for landmark sequences.
# Only numpy is required; the import is non-fatal so missing deps
# never block the rest of the node pack from loading.
try:
    from .nodes_extras.temporal_smoother import (  # noqa: F401
        KalmanSmoother1D,
        TemporalSmootherEMA,
        smooth_landmarks,
    )
    _TEMPORAL_SMOOTHER_OK = True
except Exception as _e:  # noqa: BLE001
    import logging as _logging
    _logging.getLogger(__name__).warning(
        "WanAnimatePreprocessV2: temporal smoother unavailable: %s", _e,
    )
    _TEMPORAL_SMOOTHER_OK = False

# ── One menu root for every Code2Collapse pack ─────────────────────────────
# Every node lands under "🐺 C2C/<pack>/<family>" in the Add Node menu and the
# node library (see _c2c_menu.py). Node ids are untouched, so saved workflows
# are unaffected. Guarded: a menu placement must never cost the pack its nodes.
try:
    from ._c2c_menu import rebrand_v1 as _c2c_menu_rebrand

    _c2c_menu_rebrand(
        NODE_CLASS_MAPPINGS, "\U0001F9CD Wan Animate Preprocess",
        strip=("WanAnimatePreprocess", "WanAnimatePreprocessV2", "WanAnimatePreprocess_V2"),
        rename={"extras": "Extras", "KANIBUS": "Kanibus"},
    )
except Exception as _c2c_menu_exc:  # noqa: BLE001
    import logging as _c2c_menu_log

    _c2c_menu_log.getLogger(__name__).warning("C2C menu root not applied: %s", _c2c_menu_exc)


# Browsers re-check our .mjs modules after an update (L9.687): ComfyUI sends no cache rule for .mjs
try:
    from server import PromptServer as _c2c_server
    from ._mjs_cache import install as _install_mjs_cache

    _install_mjs_cache(_c2c_server.instance)
except Exception as _mjs_exc:  # noqa: BLE001 - a missing header must never stop the pack from loading
    import logging as _mjs_log

    _mjs_log.getLogger(__name__).debug(".mjs cache header not installed: %s", _mjs_exc)


__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]