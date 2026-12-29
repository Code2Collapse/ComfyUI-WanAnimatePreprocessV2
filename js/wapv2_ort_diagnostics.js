// L7.19 / L9.493 r2: read-only ONNX Runtime diagnostics row in the ComfyUI Settings dialog
// (Settings > WAPv2 > ONNX Runtime). Consumes GET /wapv2/ort/diagnostics (creates no session).
// Fetches only when the row is drawn or Refresh is clicked - no polling. Stores no value.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const SETTING_ID = "WAPv2.ORT.Diagnostics";

function _row(label, value, warn) {
    const r = document.createElement("div");
    r.style.cssText = "display:flex;gap:8px;font:12px ui-monospace,monospace;line-height:1.5;";
    const k = document.createElement("span");
    k.style.cssText = "min-width:150px;opacity:.7;";
    k.textContent = label;
    const v = document.createElement("span");
    v.style.cssText = `word-break:break-all;${warn ? "color:var(--error-text,var(--cu-danger));" : ""}`;
    v.textContent = value;
    r.append(k, v);
    return r;
}

function _render(body, d) {
    body.replaceChildren();
    if (!d || d.error) {
        body.append(_row("status", d?.error ? `diagnostics unavailable: ${String(d.error).split("\n")[0]}` : "no data", true));
        return;
    }
    body.append(
        _row("onnxruntime", `${d.onnxruntime_version ?? "not installed"}  (device ${d.ort_device ?? "?"})`),
        _row("available", (d.available || []).join(", ") || "none"),
        _row("CUDA provider", d.cuda_available ? "yes" : "no - install onnxruntime-gpu for GPU ONNX", !d.cuda_available),
    );
    for (const [req, chain] of Object.entries(d.auto_chain || {})) {
        body.append(_row(`auto chain (${req.replace("ExecutionProvider", "")})`, (chain || []).join(" -> ")));
    }
    const sessions = Object.entries(d.sessions || {});
    if (!sessions.length) {
        body.append(_row("sessions", "none opened in this server process yet"));
    }
    for (const [model, s] of sessions) {
        const txt = `requested ${s.requested}, active ${(s.active || []).join(", ") || "none"} (${s.mode})`;
        body.append(_row(model, s.fell_back ? `${txt} - FELL BACK` : txt, !!s.fell_back));
    }
}

async function _load(body, btn) {
    btn.disabled = true;
    body.replaceChildren(_row("status", "loading..."));
    try {
        const r = await api.fetchApi("/wapv2/ort/diagnostics", { cache: "no-store" });
        let d = null;
        try { d = await r.json(); } catch (_) { d = { error: `HTTP ${r.status}` }; }
        if (!r.ok && !d?.error) d = { error: `HTTP ${r.status}` };
        _render(body, d);
    } catch (e) {
        _render(body, { error: e?.message || "request failed" });
    } finally {
        btn.disabled = false;
    }
}

function _panel() {
    const root = document.createElement("div");
    root.dataset.wapv2OrtDiag = "1";
    root.style.cssText = "display:flex;flex-direction:column;gap:6px;min-width:320px;max-width:640px;";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = "Refresh";
    btn.title = "Re-read the ONNX Runtime provider report from the server (read-only)";
    btn.style.cssText = "align-self:flex-start;padding:2px 10px;cursor:pointer;color:inherit;background:transparent;border:1px solid currentColor;border-radius:4px;";
    const body = document.createElement("div");
    btn.addEventListener("click", () => _load(body, btn));
    root.append(btn, body);
    _load(body, btn);
    return root;
}

app.registerExtension({
    name: "WAPv2.OrtDiagnostics",
    settings: [
        {
            id: SETTING_ID,
            // Unique last element: the Settings dialog keys rows by the category leaf.
            category: ["WAPv2", "ONNX Runtime", SETTING_ID],
            name: "ONNX Runtime diagnostics (read-only)",
            tooltip: "Installed onnxruntime, available execution providers, the provider_fallback=auto chain and the provider each ONNX session actually got.",
            type: () => _panel(),
            defaultValue: "",
        },
    ],
});
