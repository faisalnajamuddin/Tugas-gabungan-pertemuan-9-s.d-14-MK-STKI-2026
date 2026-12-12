# Chatbot RAG UNM Mini
### Hybrid Retrieval & Cross-Encoder Reranking

Chatbot RAG UNM Mini merupakan sistem chatbot berbasis **Retrieval-Augmented Generation (RAG)** yang dirancang untuk menjawab pertanyaan seputar informasi dan administrasi akademik Universitas Negeri Makassar (UNM).

Sistem ini menggabungkan pencarian berbasis kata kunci (*BM25*) dan pencarian semantik (*ChromaDB*) menggunakan metode *Hybrid Retrieval*. Hasil pencarian kemudian diurutkan kembali menggunakan *Cross-Encoder Reranking* untuk memperoleh konteks yang lebih relevan sebelum diberikan kepada Large Language Model (LLM).

Project ini dikembangkan sebagai tugas mandiri mata kuliah **Sistem Temu Kembali Informasi (STKI), Pertemuan 14**.

## Demo Project

🎥 **Video Demonstrasi:**

[![Video Demo Chatbot RAG UNM Mini](https://img.youtube.com/vi/l5C5aMKKR6Q/maxresdefault.jpg)](https://youtu.be/l5C5aMKKR6Q)

[Klik di sini untuk menonton video demo](https://youtu.be/l5C5aMKKR6Q)

## Fitur Utama

- **20 Dokumen Akademik:** Menggunakan korpus yang berisi 20 dokumen informasi akademik UNM.
- **Hybrid Retrieval:** Menggabungkan pencarian BM25 dan pencarian semantik menggunakan ChromaDB.
- **Reciprocal Rank Fusion (RRF):** Menggabungkan hasil pencarian dari dua metode retrieval dengan parameter k = 60.
- **Cross-Encoder Reranking:** Mengurutkan kembali 8 kandidat dokumen berdasarkan relevansi terhadap pertanyaan.
- **Prioritas Dokumen Terbaru:** Memberikan bonus skor pada dokumen dengan tahun terbit 2026.
- **Anti-Hallucination Prompt:** Membatasi jawaban agar hanya menggunakan informasi dari dokumen yang berhasil diambil.
- **Fallback Response:** Memberikan respons alternatif apabila informasi tidak tersedia dalam konteks.
- **LLM Integration:** Mendukung OpenAI API menggunakan model GPT-4o-mini maupun generator ekstraktif lokal.
- **Evaluasi RAG:** Menggunakan empat metrik evaluasi, yaitu Faithfulness, Answer Relevance, Context Precision, dan Context Recall.
- **Interactive Chatbot:** Menggunakan Gradio sebagai antarmuka percakapan.

## Arsitektur Sistem

Sistem memiliki dua tahapan utama, yaitu Indexing dan Query & Generation.

### 1. Indexing

Sebanyak 20 dokumen akademik UNM disiapkan dan dilengkapi dengan metadata berupa sumber dokumen, nomor halaman, dan tahun terbit.

Dokumen kemudian disimpan dalam dua bentuk indeks:

- **BM25Okapi:** Untuk pencarian berbasis kata kunci.
- **ChromaDB:** Untuk penyimpanan embedding semantik berdimensi 384 menggunakan model `paraphrase-multilingual-MiniLM-L12-v2`.

### 2. Query & Generation

Ketika pengguna mengajukan pertanyaan, sistem menjalankan tahapan berikut:

1. **Hybrid Retrieval:** Melakukan pencarian secara paralel menggunakan BM25 dan ChromaDB.
2. **Reciprocal Rank Fusion:** Menggabungkan hasil pencarian menjadi 8 kandidat dokumen terbaik.
3. **Cross-Encoder Reranking:** Mengurutkan kembali kandidat berdasarkan relevansi menggunakan `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`.
4. **Context Selection:** Memilih 3 dokumen teratas sebagai konteks jawaban.
5. **Prompt Engineering:** Menyusun prompt dengan instruksi anti-halusinasi.
6. **Answer Generation:** Menghasilkan jawaban berdasarkan konteks menggunakan OpenAI API atau generator lokal.

## Teknologi yang Digunakan

| Teknologi | Kegunaan |
|---|---|
| Python | Bahasa pemrograman utama |
| Google Colab / Jupyter Notebook | Lingkungan pengembangan |
| Sentence Transformers | Pembuatan embedding dan reranking |
| BM25Okapi | Lexical Retrieval |
| ChromaDB | Vector Database |
| Reciprocal Rank Fusion | Penggabungan hasil retrieval |
| Cross-Encoder | Pemeringkatan ulang dokumen |
| OpenAI API | Generasi jawaban menggunakan LLM |
| Pandas & NumPy | Pengolahan data dan evaluasi |
| Gradio | Antarmuka chatbot |

## Dataset

Korpus terdiri dari 20 dokumen akademik UNM dengan cakupan informasi:

- Panduan Akademik UNM.
- Kalender Akademik 2026/2027.
- Panduan dan biaya wisuda.
- Panduan Uang Kuliah Tunggal (UKT).
- Panduan Beasiswa.
- Panduan Skripsi Fakultas Teknik.
- Panduan Kuliah Kerja Nyata (KKN).
- Panduan Magang MBKM.
- Panduan Cuti Akademik.
- Panduan Perpustakaan.
- Informasi Layanan BAAK UNM.

Dataset telah ditanamkan langsung di dalam notebook sehingga tidak memerlukan pengunduhan dataset terpisah.

## Instalasi dan Penggunaan

### 1. Persiapan

Project dapat dijalankan menggunakan Google Colab atau Jupyter Notebook.

Install seluruh library yang dibutuhkan dengan perintah berikut:

```bash
pip install sentence-transformers rank-bm25 chromadb openai pandas numpy gradio
```

### 2. Menjalankan Notebook

1. Clone repository atau unduh file notebook.
2. Buka `Pertemuan_14_RAG_Chatbot_UNM.ipynb` menggunakan Google Colab.
3. Jalankan setiap cell secara berurutan.
4. Tunggu proses pemuatan model embedding dan cross-encoder selesai.
5. Jalankan cell terakhir untuk mengaktifkan antarmuka chatbot Gradio.

### 3. Konfigurasi OpenAI API (Opsional)

Sistem mendukung penggunaan OpenAI API dengan model `gpt-4o-mini`.

Jika ingin menggunakan OpenAI API, atur environment variable berikut:

```python
import os

os.environ["OPENAI_API_KEY"] = "YOUR_OPENAI_API_KEY"
```

Jika API key tidak tersedia, sistem secara otomatis menggunakan generator ekstraktif lokal berbasis konteks sehingga pipeline tetap dapat dijalankan tanpa OpenAI API.

### 4. Mengakses Chatbot

Setelah cell terakhir dijalankan, Gradio akan menghasilkan tautan akses chatbot.

Gunakan tautan tersebut untuk mencoba chatbot dan mengajukan pertanyaan seputar informasi akademik UNM.

Contoh pertanyaan:

- Berapa batas SKS maksimal untuk mahasiswa baru UNM?
- Kapan batas akhir pengisian KRS semester Genap 2026/2027?
- Berapa biaya pendaftaran wisuda UNM terbaru?
- Berapa minimal SKS untuk memprogramkan skripsi di Fakultas Teknik UNM?
- Berapa harga tiket parkir mobil di Menara Pinisi UNM?

## Evaluasi Sistem

Evaluasi dilakukan menggunakan 10 pertanyaan pengujian yang terdiri dari:

- 9 pertanyaan faktual yang jawabannya tersedia dalam korpus.
- 1 pertanyaan di luar korpus (*Out-of-Distribution / Out-of-Corpus*).

Empat metrik yang digunakan:

| Metrik | Keterangan |
|---|---|
| Faithfulness | Mengukur kesesuaian jawaban dengan konteks yang tersedia. |
| Answer Relevance | Mengukur relevansi jawaban terhadap pertanyaan pengguna. |
| Context Precision | Mengukur ketepatan dokumen yang berhasil diambil. |
| Context Recall | Mengukur keberhasilan sistem menemukan dokumen target. |

Berdasarkan hasil evaluasi manual yang tercantum dalam laporan, diperoleh rata-rata sebagai berikut:

| Metrik | Hasil |
|---|---:|
| Faithfulness | 1.00 |
| Answer Relevance | 1.00 |
| Context Precision | 1.00 |
| Context Recall | 1.00 |

**Catatan:** Nilai tersebut merupakan hasil evaluasi manual berdasarkan laporan tugas, bukan jaminan bahwa setiap pertanyaan baru akan memperoleh skor yang sama.

## Struktur Repository

```text
Chatbot-RAG-UNM-Mini/
│
├── Pertemuan_14_RAG_Chatbot_UNM.ipynb
├── README.md
└── Laporan Tugas Mandiri Pertemuan 14.pdf
```

## Identitas Pengembang

**Nama:** Asyraf Pramudya Azhar AB

**NIM:** 240210501047

**Program Studi:** Teknik Komputer

**Universitas:** Universitas Negeri Makassar

**Mata Kuliah:** Sistem Temu Kembali Informasi (STKI)

---

*Project ini dikembangkan untuk memenuhi Tugas Mandiri Pertemuan 14 pada mata kuliah Sistem Temu Kembali Informasi.*