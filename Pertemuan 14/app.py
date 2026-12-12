import os
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

# .env opsional: kalau python-dotenv terpasang dan file .env ada, variabelnya
# otomatis masuk ke environment. Kalau tidak ada, GEMINI_API_KEY tetap bisa
# diset langsung lewat environment biasa (export GEMINI_API_KEY=...).
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from rag_engine import UNMRAG  # noqa: E402  (backend RAG tidak diubah)

ROOT = Path(__file__).parent
STATIC_DIR = ROOT / "static"

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="")

# ──────────────────────────────────────────────────────────────────────────
# Engine dimuat sekali saat proses start (setara st.cache_resource di versi
# Streamlit lama). Kalau gagal, server tetap jalan tapi /api/chat akan
# melaporkan error-nya ke frontend alih-alih membuat seluruh proses crash.
# ──────────────────────────────────────────────────────────────────────────
rag = None
load_error = None
try:
    print("Memuat embedding, indeks, dan reranker...")
    rag = UNMRAG()
    print("Engine siap.")
except Exception as e:  # noqa: BLE001
    load_error = str(e)
    print(f"Gagal memuat sistem: {load_error}")


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/health")
def health():
    if rag is None:
        return jsonify({"ok": False, "error": load_error}), 503
    return jsonify({"ok": True})


@app.post("/api/chat")
def chat():
    if rag is None:
        return (
            jsonify(
                {
                    "error": (
                        "Sistem RAG gagal dimuat saat start-up: "
                        f"{load_error}. Pastikan dependensi terpasang dan "
                        "data/documents.jsonl tersedia, lalu restart server."
                    )
                }
            ),
            503,
        )

    payload = request.get_json(silent=True) or {}
    query = (payload.get("query") or "").strip()
    if not query:
        return jsonify({"error": "Pertanyaan kosong."}), 400

    try:
        result = rag.answer(query)
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": f"Terjadi kesalahan di server: {e}"}), 500

    return jsonify(
        {
            "answer": result["answer"],
            "contexts": [
                {
                    "id": c.get("id"),
                    "title": c.get("title"),
                    "text": c.get("text"),
                    "rerank_score": c.get("rerank_score"),
                }
                for c in result["contexts"]
            ],
            "prompt": result["prompt"],
        }
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    # debug=False & tanpa reloader: engine (model embedding/reranker) hanya
    # boleh dimuat sekali per proses, bukan dua kali seperti pada reloader Flask.
    app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)
