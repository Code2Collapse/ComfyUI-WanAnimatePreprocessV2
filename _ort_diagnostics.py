"""L7.19: GET /wapv2/ort/diagnostics - ONNX Runtime provider report (read-only, creates no session)."""
import logging

log = logging.getLogger(__name__)
_REGISTERED = False


def register_routes() -> bool:
    """Idempotent; False when PromptServer is absent (pytest / headless import)."""
    global _REGISTERED
    if _REGISTERED:
        return True
    try:
        from aiohttp import web
        from server import PromptServer  # type: ignore
        routes = PromptServer.instance.routes
    except Exception as exc:  # noqa: BLE001
        log.debug("[ort_diagnostics] routes not registered: %s", exc)
        return False

    @routes.get("/wapv2/ort/diagnostics")
    async def _diag(_req):  # noqa: ANN001
        try:
            from .models.onnx_models import ort_diagnostics
            return web.json_response(ort_diagnostics())
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"error": str(exc)}, status=500)

    _REGISTERED = True
    return True
