# Sistem Temu Kembali Informasi (STKI) — Implementasi & Eksperimen (Pertemuan 9–14)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Sentence-Transformers](https://img.shields.io/badge/HuggingFace-Sentence--Transformers-FFD21E)
![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-purple)
![Gradio](https://img.shields.io/badge/UI-Gradio-orange)

Repositori ini mendokumentasikan rangkaian implementasi, studi kasus, tugas mandiri, serta laporan evaluasi untuk mata kuliah **Sistem Temu Kembali Informasi (STKI)** pada **Pertemuan 9 hingga Pertemuan 14**. Seluruh eksperimen disusun secara bertahap mulai dari arsitektur pencarian leksikal tradisional hingga sistem temu kembali informasi modern berbasis *Dense Retrieval*, *Hybrid Retrieval*, *Cross-Encoder Reranking*, dan *Retrieval-Augmented Generation* (RAG).

---

## Identitas Akademik

| Keterangan | Detail |
| :--- | :--- |
| **Nama Mahasiswa** | Asyraf Pramudya Azhar AB |
| **NIM** | 240210501047 |
| **Kelas** | Tekom STKI B |
| **Mata Kuliah** | Sistem Temu Kembali Informasi (STKI) |
| **Institusi** | Program Studi Teknik Komputer, Fakultas Teknik, Universitas Negeri Makassar (UNM) |
| **Video Demo (Pertemuan 14)** | (https://youtu.be/l5C5aMKKR6Q) |

---

## Deskripsi Proyek

Proyek ini bertujuan untuk merancang, mengimplementasikan, dan mengevaluasi berbagai paradigma temu kembali informasi pada korpus berbahasa Indonesia (dokumen berita, abstrak jurnal akademik, judul skripsi, serta peraturan akademik UNM). Secara garis besar, ruang lingkup proyek mencakup enam tahapan utama:

1. **Perluasan Kueri dan Umpan Balik Relevansi** (*Query Expansion & Relevance Feedback*).
2. **Pengindeksan dan Mesin Pencari Mini** (*Positional Inverted Index, Gap Encoding, Boolean & Phrase Search*).
3. **Pemeringkatan Probabilistik** (*Okapi BM25 & BM25F*).
4. **Pencarian Semantik Berbasis Vektor Padat** (*Dense Retrieval & Sentence-BERT*).
5. **Pencarian Hibrida, Pengurutan Ulang, dan Evaluasi Terukur** (*Reciprocal Rank Fusion, Cross-Encoder Reranking, Precision@k, Recall@k, MRR, nDCG@k*).
6. **Pembangunan Chatbot Akademik Berbasis RAG** (*Chatbot RAG UNM Mini* dengan perlindungan anti-halusinasi dan antarmuka interaktif).

---

## Struktur Repositori

> **Catatan:** Sesuaikan nama berkas `.ipynb` di bawah ini apabila terdapat penyesuaian penamaan berkas pada direktori lokal Anda.

```text
.
├── Pertemuan_09_Query_Expansion_Relevance_Feedback.ipynb
├── Pertemuan_10_Indexing_Inverted_Index.ipynb
├── Pertemuan_11_Model_Probabilistik_BM25.ipynb
├── Pertemuan_12_Dense_Retrieval_Embedding.ipynb
├── Pertemuan_13_Hybrid_Retrieval_Reranking_Evaluasi.ipynb
├── Pertemuan_14_RAG_Chatbot_UNM_Mini.ipynb
├── Laporan Tugas Mandiri Pertemuan 12 - Dense Retrieval vs BM25.pdf
├── Laporan Tugas Mandiri Pertemuan 14 - Chatbot RAG UNM Mini.pdf
└── README.md
```

---

## Ringkasan Modul (Pertemuan 9–14)

### 1. Pertemuan 9 — *Query Expansion & Relevance Feedback*
* **Konsep & Perhitungan:** Perbandingan *Global Query Expansion* dan *Local Query Expansion*, verifikasi algoritma **Rocchio** ($\alpha = 1.0, \beta = 0.75, \gamma = 0.15$) beserta *clipping* vektor non-negatif, serta analisis risiko *query drift* pada *Pseudo-Relevance Feedback* (PRF).
* **Implementasi:** Ekspansi kueri global berbasis kamus sinonim (maksimal 2 sinonim per token) dan pengujian signifikansi statistik (*Paired t-test*) terhadap peningkatan MAP (`0.55` menjadi `0.68`, meningkat `23,6%`).
* **Studi Kasus Repository Skripsi:** Perbandingan Baseline, Global QE, dan Local PRF tervalidasi menggunakan TF-IDF & *Cosine Similarity* pada 10 judul skripsi untuk kueri `"skripsi jaringan"`.

### 2. Pertemuan 10 — *Indexing & Inverted Index*
* **Konsep & Implementasi Dasar:** Perbandingan *Forward Index* vs *Inverted Index*, pembangunan *Positional Inverted Index* (`Doc ID, TF, Positions`), *Phrase Search*, serta kompresi indeks menggunakan *Gap Encoding* (`encode` dan `decode`).
* **Studi Kasus Mini Search Engine:** Sistem pencarian pada **100 dokumen berita** berbahasa Indonesia lintas 5 kategori (*Teknologi, Pendidikan, Olahraga, Ekonomi, Kuliner*) dengan *preprocessing*, pencarian Boolean (`AND`, `OR`, `NOT`), *Phrase Search*, dan pemeringkatan TF-IDF + *Cosine Similarity*. Mencapai **MAP sebesar 0,673** dengan latensi pencarian **0,77–1,29 ms** (di bawah target `< 100 ms`).

### 3. Pertemuan 11 — Model Probabilistik & Okapi BM25
* **Implementasi dari Nol:** Pembangunan fungsi Okapi BM25 menggunakan varian IDF RSJ non-negatif (`+ 1` di dalam logaritma) agar stabil pada korpus berukuran kecil.
* **Eksperimen & Studi Kasus:**
  * *Tuning* parameter saturasi $k_1 \in \{0.0, 1.2, 10.0\}$ dan normalisasi panjang $b = 0.75$.
  * Implementasi **BM25F** pada studi kasus *E-Commerce* (bobot judul $3\times$ bobot isi) untuk mengatasi *keyword stuffing*.
  * Evaluasi normalisasi panjang dokumen pada skenario Portal Jurnal UNM.
* **Tugas Mandiri:** Analisis perubahan peringkat 5 dokumen berita antara $k_1 = 1.2$ dan $k_1 = 0$ (pembuktian penyusutan BM25 menjadi model biner ketika $k_1 = 0$).

### 4. Pertemuan 12 — *Dense Retrieval & Embedding* (+ Laporan PDF)
* **Konsep & Utilitas:** Analisis kedekatan semantik, penanganan *vocabulary mismatch*, perhitungan *Cosine Similarity*, serta fungsi *word chunking* (300 kata dengan *overlap* 50 kata).
* **Tugas Mandiri & Laporan (`Laporan Tugas Mandiri Pertemuan 12 - Dense Retrieval vs BM25.pdf`):**
  * Komparasi **BM25 Manual** ($k_1 = 1.2, b = 0.75$) melawan **Dense Retrieval** berbasis *Sentence-BERT* (`paraphrase-multilingual-MiniLM-L12-v2`, 384 dimensi) pada **10 abstrak jurnal akademik (J1–J10)** dengan **3 kueri bahasa sehari-hari**.
  * Membuktikan bahwa *Dense Retrieval* mampu menjembatani sinonim, singkatan, dan parafrasa (contohnya pada kueri `"pengaruh AI buat nilai anak SMK"`, dokumen target `J1` memperoleh skor `0,000` pada BM25 namun menempati peringkat 1 pada *Dense Retrieval* dengan skor *Cosine Similarity* `0,670`).

### 5. Pertemuan 13 — *Hybrid Retrieval, Reranking,* dan Evaluasi *Dense Retrieval*
* **Analisis Reranking:** Simulasi keunggulan *Cross-Encoder* dibanding BM25 dan *Bi-Encoder* dalam menangani negasi dan spesifikasi entitas (meningkatkan MRR dari `0,333` pada BM25 dan `0,500` pada *Dense* menjadi `1,000`).
* **Verifikasi Metrik:** Implementasi dan validasi *Reciprocal Rank Fusion* (RRF, $k = 60$), *Precision@k*, *Recall@k*, *MRR*, *MAP*, dan *nDCG@k*.
* **Tugas Mandiri:** Evaluasi terukur antara **BM25**, **Dense**, dan **Hybrid (RRF) + Cross-Encoder Reranking** pada 10 abstrak jurnal dengan 5 kueri uji berlabel relevansi bertingkat (skala 0–3), lengkap dengan visualisasi grafik perbandingan menggunakan `matplotlib`.

### 6. Pertemuan 14 — *Chatbot RAG UNM Mini* (+ Laporan PDF)
* **Prompt Engineering & Evaluasi RAG:** Perancangan template prompt anti-halusinasi (pembatasan konteks ketat, sitasi sumber & halaman wajib, perhitungan eksplisit, serta pesan *fallback* resmi ke `baak@unm.ac.id`) dan verifikasi metrik *Faithfulness* serta *Answer Relevance*.
* **Tugas Mandiri & Laporan (`Laporan Tugas Mandiri Pertemuan 14 - Chatbot RAG UNM Mini.pdf`):**
  * Implementasi **Chatbot RAG UNM Mini** menggunakan **20 dokumen peraturan akademik UNM (D01–D20)**, termasuk satu dokumen lama tahun 2019 (`D06`) untuk menguji penyelesaian konflik regulasi lintas tahun terhadap dokumen tahun 2026 (`D07`).
  * Menggabungkan indeks leksikal (`BM25Okapi`) dan vektor semantik (`ChromaDB`), *Hybrid Retrieval* (RRF, $k=60$), *Cross-Encoder Reranking* dengan prioritas metadata tahun terbaru ($\ge 2026$, bonus `+0,25`), serta ambang batas relevansi (`min_rerank_threshold = -2.0`) guna menolak pertanyaan di luar korpus.
  * Mendukung integrasi **OpenAI API (`gpt-4o-mini`)** melalui variabel lingkungan `OPENAI_API_KEY` serta **mode ekstraktif lokal** sebagai cadangan (*fallback*) tanpa API key.
  * Dilengkapi antarmuka interaktif berbasis terminal (CLI) dan antarmuka web menggunakan **Gradio**.

---

## Arsitektur Utama: Chatbot RAG UNM Mini (Pertemuan 14)

```text
                         [ Pertanyaan Pengguna ]
                                    │
                  ┌─────────────────┴─────────────────┐
                  ▼                                   ▼
      [ Lexical Retrieval ]               [ Dense Retrieval ]
       BM25Okapi (Top-10)                  ChromaDB + Bi-Encoder
                                      (paraphrase-multilingual-MiniLM-L12-v2)
                  │                                   │
                  └─────────────────┬─────────────────┘
                                    ▼
                    [ Reciprocal Rank Fusion (RRF, k=60) ]
                             (Top-8 Kandidat)
                                    │
                                    ▼
             [ Cross-Encoder Reranking + Prioritas Tahun (>= 2026) ]
                (cross-encoder/mmarco-mMiniLMv2-L12-H384-v1)
                             (Top-3 Chunk)
                                    │
                     ┌──────────────┴──────────────┐
           Skor < -2.0                             Skor >= -2.0
                     ▼                             ▼
       [ Fallback Resmi ke BAAK ]        [ Prompt Anti-Halusinasi ]
        (baak@unm.ac.id)                           │
                                                   ▼
                                         [ LLM / Ekstraktif Lokal ]
                                                   │
                                                   ▼
                                     [ Jawaban + Sitasi Sumber & Hal. ]
```

---

## Ringkasan Hasil Evaluasi Kunci

### 1. Evaluasi *Repository* Skripsi (Pertemuan 9)
| Metode | Precision@5 | Recall@5 | Average Precision (AP) |
| :--- | :---: | :---: | :---: |
| Baseline (Tanpa QE) | 0,40 | 0,29 | 0,24 |
| Global Query Expansion | 1,00 | 0,71 | 0,98 |
| Local PRF (Tervalidasi) | 0,80 | 0,57 | 0,51 |

### 2. Perbandingan BM25 vs Dense vs Hybrid + Rerank (Pertemuan 13 — 5 Kueri, 10 Jurnal)
| Sistem | Precision@5 | Recall@10 | MRR | nDCG@10 |
| :--- | :---: | :---: | :---: | :---: |
| BM25 | 0,44 | 1,00 | 1,00 | 0,9496 |
| Dense (*Bi-Encoder*) | 0,40 | 1,00 | 1,00 | 0,9815 |
| Hybrid (RRF) + *Rerank* | 0,40 | 1,00 | 1,00 | 0,9714 |

### 3. Evaluasi Manual Chatbot RAG UNM Mini (Pertemuan 14 — 10 Pertanyaan Uji)
| Metrik Evaluasi RAG | Skor Rata-Rata (9 Kueri In-Corpus + 1 Out-of-Corpus) |
| :--- | :---: |
| **Faithfulness** | **1,00** |
| **Answer Relevance** | **1,00** |
| **Context Precision** | **1,00** |
| **Context Recall** | **1,00** |

---

## Prasyarat dan Dependensi

### Lingkungan Sistem
* **Python:** Versi `3.10` atau lebih baru (diuji pada `Python 3.10.11`).
* **Jupyter Notebook / JupyterLab** atau Visual Studio Code dengan ekstensi Jupyter.
* Koneksi internet pada eksekusi awal untuk mengunduh bobot model dari Hugging Face Hub.

### Pustaka Python (*Dependencies*)
| Pustaka | Kegunaan Utama | Digunakan pada Pertemuan |
| :--- | :--- | :---: |
| `numpy` | Operasi vektor, matriks, dan manipulasi array numerik | 9, 10, 12, 13, 14 |
| `pandas` | Pengolahan tabel dan penyajian ringkasan hasil evaluasi | 11, 12, 13, 14 |
| `scipy` | Pengujian signifikansi statistik (*Paired t-test*) | 9 |
| `scikit-learn` | Vektorisasi TF-IDF (`TfidfVectorizer`) dan `cosine_similarity` | 9, 10, 12, 13 |
| `matplotlib` | Visualisasi grafik batang perbandingan metrik evaluasi | 13 |
| `rank-bm25` | Implementasi algoritma leksikal `BM25Okapi` | 13, 14 |
| `sentence-transformers` | Model *Bi-Encoder* (`SentenceTransformer`) dan `CrossEncoder` | 12, 13, 14 |
| `chromadb` | Basis data vektor (*vector store*) untuk pencarian semantik | 14 |
| `openai` | Integrasi opsional LLM OpenAI (`gpt-4o-mini`) pada modul RAG | 14 |
| `gradio` | Antarmuka web interaktif untuk demo *Chatbot RAG UNM Mini* | 14 |

### Model Pralatih (*Pretrained Models*)
* **Bi-Encoder (Embedding 384 dimensi):** `paraphrase-multilingual-MiniLM-L12-v2`
* **Cross-Encoder (Reranker Multilingual):** `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`

---

## Panduan Instalasi dan Penggunaan

### 1. Kloning Repositori
```bash
git clone [https://github.com/](https://github.com/)<username-anda>/<nama-repositori>.git
cd <nama-repositori>
```

### 2. Pembuatan *Virtual Environment* (Disarankan)
```bash
python -m venv venv
```
Aktifkan *virtual environment*:
* **Windows (PowerShell/CMD):**
  ```bash
  venv\Scripts\activate
  ```
* **Linux / macOS:**
  ```bash
  source venv/bin/activate
  ```

### 3. Instalasi Seluruh Dependensi
```bash
pip install numpy pandas scipy scikit-learn matplotlib rank-bm25 sentence-transformers chromadb openai gradio jupyter
```

### 4. Konfigurasi Opsional OpenAI API Key (Khusus Pertemuan 14)
Apabila ingin menjalankan pembangkitan jawaban menggunakan model `gpt-4o-mini`, tetapkan variabel lingkungan `OPENAI_API_KEY`. Jika tidak ditetapkan, sistem secara otomatis berjalan pada **mode generator ekstraktif lokal** berbasis konteks.

* **Windows (CMD):**
  ```cmd
  set OPENAI_API_KEY=sk-xxxxxxxxxxxx
  ```
* **Windows (PowerShell):**
  ```powershell
  $env:OPENAI_API_KEY="sk-xxxxxxxxxxxx"
  ```
* **Linux / macOS:**
  ```bash
  export OPENAI_API_KEY="sk-xxxxxxxxxxxx"
  ```

### 5. Menjalankan Notebook
```bash
jupyter notebook
```
Buka berkas `.ipynb` sesuai pertemuan yang diinginkan dan jalankan sel secara berurutan. Pada sel terakhir **Pertemuan 14**, antarmuka web **Gradio** akan aktif secara lokal (misalnya pada `http://127.0.0.1:7861`) untuk pengujian interaktif *Chatbot RAG UNM Mini*.

---

## Referensi

1. Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press.
2. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space (Word2Vec)*. arXiv preprint.
3. Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. Proceedings of EMNLP-IJCNLP.
4. Karpukhin, V., Oguz, B., Min, S., Lewis, P., Wu, L., Edunov, S., Chen, D., & Yih, W. (2020). *Dense Passage Retrieval for Open-Domain Question Answering*. Proceedings of EMNLP.
5. Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS.
6. Gao, Y., Xiong, Y., Gao, X., Jia, K., Pan, J., Bi, Y., et al. (2023). *Retrieval-Augmented Generation for Large Language Models: A Survey*. arXiv preprint.
7. Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2023). *RAGAS: Automated Evaluation of Retrieval Augmented Generation*. arXiv preprint.