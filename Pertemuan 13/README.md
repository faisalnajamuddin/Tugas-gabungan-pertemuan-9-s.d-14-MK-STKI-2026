# Pertemuan 13: Hybrid Retrieval, Reranking, dan Evaluasi Dense Retrieval

Folder ini memuat implementasi teknik penggabungan hasil pencarian (**Hybrid Retrieval** dengan *Reciprocal Rank Fusion*), pengurutan ulang menggunakan **Cross-Encoder Reranker**, serta evaluasi kuantitatif komprehensif untuk mata kuliah **Sistem Temu Kembali Informasi (STKI)**.

## Isi Direktori

```text
.
├── Pertemuan_13_Hybrid_Retrieval_Reranking_Evaluasi.ipynb
└── README.md
```

## Ruang Lingkup Materi & Eksperimen

1. **Latihan di Kelas: Simulasi Juri Reranker**
   * Pengujian kueri `"cara daftar wisuda UNM yang telat"` pada 5 dokumen kandidat (`A–E`, himpunan relevan `{A, C}`).
   * Menunjukkan kegagalan BM25 (tertipu kata eksak dari universitas lain dan kalimat negasi) serta kelemahan *Bi-Encoder* terhadap kata negasi (`"tidak telat"`), yang berhasil diperbaiki oleh *Cross-Encoder* sehingga **MRR meningkat dari `0,333` (BM25) dan `0,500` (Dense) menjadi `1,000`**.

2. **Verifikasi Rumus Penggabungan & Metrik Evaluasi**
   * Implementasi fungsi *Reciprocal Rank Fusion* (`rrf_fusion`, $k = 60$).
   * Implementasi metrik evaluasi standar temu kembali informasi: `precision_at_k`, `recall_at_k`, `reciprocal_rank`, `average_precision`, serta `ndcg_at_k` (varian modern dan varian slide).

3. **Tugas Mandiri: Evaluasi BM25 vs. Dense vs. Hybrid + Rerank**
   * **Korpus & Kueri:** 10 abstrak jurnal (`J1–J10`) yang dievaluasi terhadap 5 kueri uji menggunakan label relevansi bertingkat (*graded relevance* skala `0` hingga `3`).
   * **Arsitektur yang Dibandingkan:**
     * **BM25:** `BM25Okapi`
     * **Dense:** `paraphrase-multilingual-MiniLM-L12-v2` + *Cosine Similarity*
     * **Hybrid + Rerank:** RRF ($k = 60$) diikuti pengurutan ulang menggunakan `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`
   * Dilengkapi visualisasi grafik batang perbandingan menggunakan `matplotlib`.

## Ringkasan Hasil Evaluasi Tugas Mandiri

| Sistem | Precision@5 | Recall@10 | MRR | nDCG@10 |
| :--- | :---: | :---: | :---: | :---: |
| BM25 | 0,44 | 1,00 | 1,00 | 0,9496 |
| Dense (*Bi-Encoder*) | 0,40 | 1,00 | 1,00 | 0,9815 |
| Hybrid (RRF) + *Rerank* | 0,40 | 1,00 | 1,00 | 0,9714 |

## Dependensi & Model Pralatih

* **Pustaka Python:** `sentence-transformers`, `rank-bm25`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`
* **Bi-Encoder:** `paraphrase-multilingual-MiniLM-L12-v2`
* **Cross-Encoder:** `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`

Instalasi pustaka:
```bash
pip install sentence-transformers rank-bm25 scikit-learn pandas numpy matplotlib jupyter
```

## Cara Menjalankan

```bash
jupyter notebook Pertemuan_13_Hybrid_Retrieval_Reranking_Evaluasi.ipynb
```