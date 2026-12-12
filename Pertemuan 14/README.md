# Chatbot RAG UNM Mini

Proyek tugas Sistem Temu Kembali Informasi Pertemuan 14. Sistem memakai 20 dokumen demo, 10 pertanyaan evaluasi, hybrid retrieval (BM25 + dense embedding), Reciprocal Rank Fusion, cross-encoder reranking, prompt-grounded generation, dan evaluasi manual.

> **Penting:** isi dokumen merupakan data simulasi untuk demonstrasi akademik, bukan peraturan atau pengumuman resmi Universitas Negeri Makassar. Jangan gunakan data ini untuk mengambil keputusan administratif nyata.

## Arsitektur
1. **Indexing:** 20 dokumen dibaca dari `data/documents.jsonl`, di-embed menggunakan `intfloat/multilingual-e5-small`, lalu disimpan di ChromaDB.
2. **Retrieval:** BM25 mencari kecocokan kata; Dense Retrieval mencari kemiripan semantik.
3. **Hybrid:** Reciprocal Rank Fusion menggabungkan kedua ranking.
4. **Reranking:** Cross-Encoder mengurutkan kandidat berdasarkan pasangan query-dokumen.
5. **Augmentation:** tiga konteks teratas dimasukkan ke prompt.
6. **Generation:** OpenAI API menghasilkan jawaban dengan aturan hanya dari konteks.
7. **Evaluasi:** `evaluate.py` menjalankan 10 pertanyaan dan meminta penilaian manual Faithfulness, Answer Relevance, Context Precision; Context Recall dihitung dari keberadaan dokumen relevan.

## Instalasi
Python 3.10 atau lebih baru disarankan.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Model embedding dan reranker akan diunduh otomatis saat pertama kali dijalankan; koneksi internet diperlukan.

## Menjalankan chatbot
Atur API key OpenAI di environment variable (jangan menulis key langsung di kode).

Windows PowerShell:
```powershell
$env:OPENAI_API_KEY="API_KEY_ANDA"
streamlit run app.py
```

macOS/Linux:
```bash
export OPENAI_API_KEY="API_KEY_ANDA"
streamlit run app.py
```

Buka alamat lokal yang ditampilkan Streamlit (biasanya `http://localhost:8501`).

Tanpa API key, retrieval tetap dapat diuji tetapi generation akan menampilkan pesan bahwa API key belum diatur.

## Evaluasi manual
```bash
python evaluate.py
```
Untuk setiap pertanyaan, periksa jawaban dan konteks:
- Faithfulness: seluruh klaim didukung konteks?
- Answer Relevance: jawaban menjawab pertanyaan?
- Context Precision: chunk yang diambil benar-benar relevan?
- Context Recall: apakah dokumen yang memuat jawaban berhasil ditemukan?

Skor manual 1=terpenuhi dan 0=tidak terpenuhi. Hasil disimpan di `evaluation_results.csv`.

## Struktur
- `app.py`: antarmuka Streamlit.
- `rag_engine.py`: indexing, hybrid retrieval, reranking, prompt, generation.
- `evaluate.py`: evaluasi 10 pertanyaan.
- `data/documents/`: 20 dokumen teks.
- `data/documents.jsonl`: metadata dan isi dokumen.
- `data/questions.json`: 10 pertanyaan dan jawaban acuan.
- `LAPORAN_RAG_UNM_MINI.pdf`: laporan tugas 5 halaman (disertakan di paket induk).

## Mengunggah ke GitHub
1. Buat repository baru bernama `chatbot-rag-unm-mini`.
2. Unggah seluruh isi folder proyek, kecuali `.venv/`, `chroma_db/`, dan file rahasia.
3. Pastikan `OPENAI_API_KEY` tidak pernah di-commit.
4. Tambahkan tautan repository ke laporan setelah repository dibuat.

## Naskah video demo 3 menit
- 0:00–0:20 — Perkenalkan Chatbot RAG UNM Mini dan tujuan.
- 0:20–0:45 — Tampilkan 20 dokumen dan 10 pertanyaan pengujian.
- 0:45–1:20 — Jelaskan indexing: embedding multilingual dan ChromaDB.
- 1:20–1:50 — Ajukan pertanyaan KRS; jelaskan BM25 + dense retrieval + RRF.
- 1:50–2:15 — Tampilkan hasil reranking dan tiga konteks teratas.
- 2:15–2:40 — Tampilkan jawaban generation beserta sumber dan prompt.
- 2:40–3:00 — Tunjukkan evaluasi manual dan simpulkan keterbatasan data simulasi.
