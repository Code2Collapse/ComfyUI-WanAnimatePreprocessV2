// L7.19: one-click model download. A "Download models" button on the nodes that use downloadable weights. It lists
// the pack's models (GET /wapv2/models), asks before fetching the missing ones, posts each with consent, and shows
// progress on the button. The button is not saved with the workflow (serialize = false): saved widget values keep
// their positions.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODES = new Set(["PoseAndFaceDetectionV2", "DepthPoseCannyCombinedV2", "WanPose3DRefineNLFV2"]);
const LABEL = "Download models";

async function listModels() {
    const r = await api.fetchApi("/wapv2/models");
    if (!r.ok) throw new Error(`model list failed: HTTP ${r.status}`);
    return (await r.json()).models || [];
}

function mb(n) { return `${Math.round((n || 0) / 1048576)} MB`; }

async function run(btn, node) {
    if (btn._busy) return;
    btn._busy = true;
    const done = () => { btn._busy = false; btn.name = LABEL; node.setDirtyCanvas(true, true); };
    try {
        const models = await listModels();
        const missing = models.filter(m => !m.installed && !m.error);
        if (!missing.length) { alert("All models of this pack are installed."); return done(); }
        const lines = missing.map(m => `- ${m.label} (${mb(m.size)})\n  -> ${m.path}`).join("\n");
        if (!confirm(`Download these model files?\n\n${lines}`)) return done();
        for (const m of missing) {
            const r = await api.fetchApi("/wapv2/models/download", {
                method: "POST", headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ id: m.id, consent: true }),
            });
            const j = await r.json().catch(() => ({}));
            if (!r.ok) throw new Error(j.error || `HTTP ${r.status}`);
        }
        const ids = new Set(missing.map(m => m.id));
        for (;;) {
            await new Promise(res => setTimeout(res, 1000));
            const now = (await listModels()).filter(m => ids.has(m.id));
            const failed = now.filter(m => m.state === "error");
            if (failed.length) throw new Error(failed.map(m => `${m.id}: ${m.error}`).join("\n"));
            if (now.every(m => m.installed)) break;
            const have = now.reduce((a, m) => a + (m.installed ? m.size : m.downloaded), 0);
            const all = now.reduce((a, m) => a + m.size, 0);
            btn.name = `Downloading... ${Math.floor(100 * have / Math.max(all, 1))}%`;
            node.setDirtyCanvas(true, true);
        }
        alert("Models downloaded.");
    } catch (e) {
        alert(`Model download failed:\n${e.message || e}`);
    }
    done();
}

app.registerExtension({
    name: "WanAnimatePreprocessV2.ModelDownload",
    nodeCreated(node) {
        if (!NODES.has(node.comfyClass)) return;
        const btn = node.addWidget("button", LABEL, null, () => run(btn, node));
        btn.serialize = false;
        btn.options = { ...(btn.options || {}), serialize: false };
    },
});
