# Pertemuan 10: Indexing & Inverted Index

Folder ini berisi jawaban latihan konsep dan implementasi struktur indeks dasar serta pembangunan **Mini Search Engine** pada 100 dokumen berita berbahasa Indonesia untuk mata kuliah **Sistem Temu Kembali Informasi (STKI)**.

## Isi Direktori

```text
.
├── Pertemuan_10_Indexing_Inverted_Index.ipynb
└── README.md
```

## Ruang Lingkup Materi & Eksperimen

1. **Latihan Soal (Soal 1–4)**
   * **Forward Index vs. Inverted Index:** Analisis perbedaan pemetaan indeks dan alasan keunggulan kompleksitas pencarian Inverted Index ($O(1)$ atau $O(\log V)$) dibanding pemindaian linear.
   * **Positional Inverted Index:** Pembangunan indeks terbalik lengkap dengan *Term Frequency* (TF) dan daftar posisi kata (`Doc ID, TF, Positions`) pada korpus uji.
   * **Phrase Search:** Implementasi pencarian frasa berurutan (`phrase_search`) yang memeriksa keterurutan indeks posisi token secara presisi.
   * **Kompresi Indeks (Gap Encoding):** Implementasi fungsi `gap_encode` dan `gap_decode` pada *postings list* `[5, 15, 20, 50, 100]` menjadi `[5, 10, 5, 30, 50]`.

2. **Studi Kasus: Mini Search Engine (100 Dokumen Berita)**
   * **Korpus:** 100 dokumen berita berbahasa Indonesia yang terbagi ke dalam 5 kategori (*teknologi, pendidikan, olahraga, ekonomi, kuliner*) lintas 5 wilayah (*Makassar, Gowa, Maros, Parepare, Palopo*).
   * **Tahapan Sistem:** *Preprocessing* teks (case folding, pembersihan tanda baca, tokenisasi, penghapusan *stopword*), pembangunan *Positional Inverted Index*, pencarian Boolean (`AND`, `OR`, `NOT`), *Phrase Search*, serta pemeringkatan menggunakan TF-IDF dan *Cosine Similarity*.

## Ringkasan Hasil Pengujian Mini Search Engine

* **Boolean AND** (`"kecerdasan AND buatan"`): 10 dokumen ditemukan.
* **Boolean NOT** (`"makassar NOT coto"`): 35 dokumen ditemukan.
* **Phrase Search** (`"coto makassar"`): 5 dokumen ditemukan.

| Kueri Uji | Kategori Target | Waktu Pencarian | Average Precision (AP) |
| :--- | :--- | :---: | :---: |
| `kecerdasan buatan kampus` | Teknologi | 1,29 ms | 0,403 |
| `portal jurnal mahasiswa unm` | Pendidikan | 1,10 ms | 0,750 |
| `latihan lari maraton makassar` | Olahraga | 0,77 ms | 0,771 |
| `coto makassar pisang epe` | Kuliner | 0,78 ms | 0,767 |
| **Mean Average Precision (MAP)** | — | **< 100 ms** | **0,673** |

## Dependensi

* Python 3.10+
* `numpy`
* `scikit-learn`

Instalasi pustaka:
```bash
pip install numpy scikit-learn jupyter
```

## Cara Menjalankan

```bash
jupyter notebook Pertemuan_10_Indexing_Inverted_Index.ipynb
```