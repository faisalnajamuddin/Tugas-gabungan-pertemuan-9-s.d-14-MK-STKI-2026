# Chatbot RAG UNM Mini — Flask + HTML (tanpa Streamlit)

Versi ini mengganti Streamlit dengan:
- **`app.py`** — backend Flask kecil (hanya menyajikan `static/index.html` dan satu endpoint `POST /api/chat`). `GEMINI_API_KEY` tetap aman di server, tidak pernah dikirim ke browser.
- **`static/index.html`** — satu file frontend mandiri (HTML + CSS + JS, tanpa React/build step), dengan sidebar riwayat + "Chat baru" ala macOS Messages, glassmorphism di desktop, dan gaya *liquid glass* Apple di tampilan mobile.
- **`rag_engine.py`** — **tidak diubah sama sekali**, logic RAG (BM25 + embedding + reranker + Gemini) persis seperti sebelumnya.

## Menjalankan

1. Salin folder `data/` (berisi `documents.jsonl`) dan `chroma_db/` (kalau sudah ada indeks lama) dari proyek Streamlit kamu ke folder ini.
2. Buat virtual environment lalu pasang dependensi:
   ```bash
   python -m venv .venv
   source .venv/bin/activate   
   pip install -r requirements.txt
   ```
3. Salin `.env.example` menjadi `.env`, lalu isi `GEMINI_API_KEY`:
   ```bash
   cp .env.example .env
   ```
4. Jalankan server:
   ```bash
   python app.py
   ```
5. Buka `http://localhost:5000` di browser.

## Kenapa lebih ringan dari Streamlit

- Tidak ada WebSocket/rerun loop Streamlit — frontend murni HTML statis yang memanggil satu REST endpoint (`/api/chat`) lewat `fetch`.
- Riwayat percakapan (banyak chat + judul + waktu) disimpan di `localStorage` browser, bukan di server — server tetap *stateless* per request kecuali model RAG yang dimuat sekali di memori saat start-up (sama seperti `st.cache_resource` sebelumnya).
- Efek mengetik (typewriter) dan animasi UI sepenuhnya di sisi klien (CSS/JS), tidak menambah beban ke proses Python.

## Catatan

- Riwayat chat hanya tersimpan di browser perangkat itu (tidak sinkron antar perangkat, tidak terlihat orang lain) — cocok untuk demo lokal/single-user.
- Kalau model (`sentence-transformers`, `cross-encoder`) butuh waktu lama dimuat saat start-up, itu normal untuk pemuatan pertama kali (sama seperti versi Streamlit lama); request pertama ke `/api/chat` akan menunggu sampai proses ini selesai.
- Endpoint kesehatan `GET /api/health` tersedia untuk memastikan engine sudah siap sebelum pakai di production.
