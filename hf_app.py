"""Hugging Face Spaces (Free Gradio / ZeroGPU SDK) entrypoint for visual-diff-sync.

Mounts a lightweight Gradio companion at /gradio while serving the full
custom FastAPI v3 SaaS application (all 6 views, WebSockets, SQLite history,
and local persistent Qdrant) directly at / on port 7860.
"""

from __future__ import annotations

import os

# Default to persistent local on-disk Qdrant inside HF Spaces unless overridden by Secrets.
os.environ.setdefault("QDRANT_MODE", "local")

# Register a lightweight @spaces.GPU hook when running on Hugging Face ZeroGPU Spaces
# (ZeroGPU requires at least one @spaces.GPU-decorated function during startup).
try:
    import spaces

    @spaces.GPU(duration=30)
    def _zerogpu_health_probe() -> str:
        return "ZeroGPU ready"

except ImportError:
    pass

import gradio as gr
import uvicorn

from app import app as fastapi_app

with gr.Blocks(title="visual-diff-sync — Gradio Companion") as _companion:
    gr.Markdown(
        "# visual-diff-sync\n"
        "The full interactive **v3 SaaS Web Application** (Overview & Analytics, "
        "Document Library, Live Diff Lab, AI Assistant RAG, Live WebSocket Logs, and Settings) "
        "is served directly at **[`/`](/)**. "
    )
    gr.Markdown("- API Health: `/api/health`\n- Live Status: `/api/status`\n- OpenAPI Docs: `/docs`")

# Mount Gradio cleanly under /gradio so HF's Gradio SDK stays happy while / serves our custom UI.
app = gr.mount_gradio_app(fastapi_app, _companion, path="/gradio")

if __name__ == "__main__":
    # On HF Gradio ZeroGPU Spaces, PORT may already be bound by HF's internal proxy (e.g. 7861),
    # while the public Space entrypoint expects GRADIO_SERVER_PORT (7860).
    port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    print(f"[hf_app] Starting uvicorn on 0.0.0.0:{port} (PORT env={os.environ.get('PORT')})", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=port)
