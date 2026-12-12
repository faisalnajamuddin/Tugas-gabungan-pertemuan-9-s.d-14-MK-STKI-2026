# Pertemuan 9: Query Expansion & Relevance Feedback

Folder ini memuat implementasi, analisis teoretis, pengujian signifikansi statistik, serta studi kasus mengenai **Query Expansion** dan **Relevance Feedback** pada mata kuliah **Sistem Temu Kembali Informasi (STKI)**.

## Isi Direktori

```text
.
├── Pertemuan_09_Query_Expansion_Relevance_Feedback.ipynb
└── README.md
```

## Ruang Lingkup Materi & Eksperimen

1. **Latihan Soal (Konsep & Implementasi Dasar)**
   * **Global vs. Local Query Expansion:** Perbandingan sumber istilah tambahan, ketergantungan terhadap hasil pencarian awal, risiko ambiguitas/query drift, beserta contoh penerapannya.
   * **Perhitungan Algoritma Rocchio:** Verifikasi vektor kueri baru untuk $Q_{old} = [0.5, 0.5, 0]$, $D_r = [1, 0, 0]$, dan $D_{nr} = [0, 0, 1]$ dengan parameter $\alpha = 1.0$, $\beta = 0.75$, dan $\gamma = 0.15$. Menghasilkan vektor mentah `[1.25, 0.5, -0.15]` dan vektor non-negatif (*clipped*) `[1.25, 0.5, 0.0]`.
   * **Analisis Pseudo-Relevance Feedback (PRF):** Ekstraksi kandidat istilah tambahan berdasarkan frekuensi kata dari Top-3 dokumen awal untuk kueri `"baju koko"` serta identifikasi risiko *query drift*.
   * **Implementasi Global Query Expansion:** Fungsi `expand_query` berbasis kamus sinonim dengan pembatasan maksimal 2 sinonim per token dan penghapusan duplikasi kata.

2. **Evaluasi Hasil Query Expansion (Opsional)**
   * Perhitungan peningkatan relatif *Mean Average Precision* (MAP) dari `0.55` menjadi `0.68` sebesar **23,6%**.
   * Simulasi pengujian signifikansi statistik menggunakan *Paired t-test* (`scipy.stats.ttest_rel`) dengan hasil $t = 15.5380$ dan $p\text{-value} = 0.0001$ (signifikan pada $\alpha = 0.05$).

3. **Studi Kasus: Repository Skripsi**
   * Pengujian kueri `"skripsi jaringan"` pada 10 dokumen judul skripsi (7 dokumen relevan) menggunakan TF-IDF dan *Cosine Similarity*.
   * Membandingkan metode **Baseline**, **Global QE** (kamus sinonim jaringan komputer), dan **Local PRF Tervalidasi** (dilengkapi *blacklist* untuk mencegah *query drift* ke topik *jaringan syaraf tiruan*).

## Ringkasan Hasil Studi Kasus Repository Skripsi

| Metode | Precision@5 | Recall@5 | Average Precision (AP) |
| :--- | :---: | :---: | :---: |
| Baseline (Tanpa QE) | 0,40 | 0,29 | 0,24 |
| Global Query Expansion | 1,00 | 0,71 | 0,98 |
| Local PRF (Tervalidasi) | 0,80 | 0,57 | 0,51 |

## Dependensi

* Python 3.10+
* `numpy`
* `scipy`
* `scikit-learn`

Instalasi pustaka:
```bash
pip install numpy scipy scikit-learn jupyter
```

## Cara Menjalankan

```bash
jupyter notebook Pertemuan_09_Query_Expansion_Relevance_Feedback.ipynb
```