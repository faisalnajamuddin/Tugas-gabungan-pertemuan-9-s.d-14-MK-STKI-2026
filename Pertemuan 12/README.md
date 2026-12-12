# Pertemuan 12: Dense Retrieval dan Embedding

Folder ini memuat implementasi notebook dan laporan tugas mandiri mengenai perbandingan pencarian leksikal (**BM25 Manual**) dan pencarian semantik (**Dense Retrieval** berbasis *Sentence-BERT*) untuk mengatasi permasalahan *vocabulary mismatch* pada mata kuliah **Sistem Temu Kembali Informasi (STKI)**.

## Isi Direktori

```text
.
├── Pertemuan_12_Dense_Retrieval_Embedding.ipynb
├── Laporan Tugas Mandiri Pertemuan 12 - Dense Retrieval vs BM25.pdf
└── README.md
```

## Ruang Lingkup Materi & Eksperimen

1. **Latihan di Kelas**
   * Analisis kedekatan makna semantik vs. leksikal (*vocabulary mismatch* dan homonim) serta kriteria pemilihan BM25 dibanding *Dense Retrieval*.
   * Verifikasi *Cosine Similarity* vektor 2D (`Cosine(Q, D1) = 0,9986` dan `Cosine(Q, D2) = 0,7071`).
   * Implementasi fungsi pemecahan teks (`chunk_text`) berukuran 300 kata dengan *overlap* 50 kata (memecah 700 kata menjadi 3 *chunk*).

2. **Studi Kasus: Portal Jurnal UNM**
   * Pengujian kueri `"pengaruh AI terhadap hasil belajar"` pada 3 judul dokumen.
   * Pada Dokumen A (*"Dampak Kecerdasan Buatan pada Prestasi Akademik"*), BM25 menghasilkan skor `0,0000`, sedangkan *Dense Retrieval* berhasil menangkap kesamaan maknanya dengan skor *Cosine Similarity* `0,7044`.

3. **Tugas Mandiri & Laporan PDF: BM25 Manual vs. Dense Retrieval**
   * **Korpus:** 10 abstrak jurnal ilmiah formal lintas topik informatika dan pendidikan (`J1–J10`).
   * **Metode:** BM25 Manual ($k_1 = 1.2, b = 0.75$) dibandingkan dengan *Dense Retrieval* menggunakan model pralatih `paraphrase-multilingual-MiniLM-L12-v2` (vektor 384 dimensi) dan *Cosine Similarity*.
   * **Kueri Uji:** 3 kueri dalam bahasa sehari-hari (non-jurnal) untuk menguji ketahanan terhadap perbedaan kosakata.

## Ringkasan Hasil Tugas Mandiri

| Kueri Bahasa Sehari-hari | Target Relevan | Temuan Utama Perbandingan |
| :--- | :---: | :--- |
| `cara bikin anak sekolah tidak bosan belajar lewat HP` | `J2`, `J10` | *Dense Retrieval* menangkap kedekatan makna `"HP"` $\leftrightarrow$ `"mobile Android"` dan `"tidak bosan"` $\leftrightarrow$ `"menurunkan kejenuhan"`. |
| `biar komputer bisa menebak nilai IPK anak kuliah` | `J3` | BM25 bias oleh kata umum `"komputer"` pada `J10`, sementara *Dense Retrieval* memahami `"menebak"` $\leftrightarrow$ `"prediksi"` dan `"IPK"` $\leftrightarrow$ `"indeks prestasi kumulatif"`. |
| `pengaruh AI buat nilai anak SMK` | `J1` | BM25 memberi skor **`0,000`** pada `J1` karena ketiadaan kata persis, sedangkan *Dense Retrieval* menempatkan `J1` di **peringkat 1** (skor `0,670`). |

## Dependensi & Model Pralatih

* **Pustaka Python:** `sentence-transformers`, `scikit-learn`, `pandas`, `numpy`
* **Model Embedding:** `paraphrase-multilingual-MiniLM-L12-v2`

Instalasi pustaka:
```bash
pip install sentence-transformers scikit-learn pandas numpy jupyter
```

## Cara Menjalankan

```bash
jupyter notebook Pertemuan_12_Dense_Retrieval_Embedding.ipynb
```