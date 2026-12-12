# Pertemuan 11: Model Probabilistik & Okapi BM25

Folder ini mendokumentasikan implementasi algoritma **Okapi BM25** dan **BM25F** dari nol (*from scratch*), eksperimen penyetelan (*tuning*) parameter, studi kasus domain, serta tugas mandiri analisis perubahan peringkat untuk mata kuliah **Sistem Temu Kembali Informasi (STKI)**.

## Isi Direktori

```text
.
├── Pertemuan_11_Model_Probabilistik_BM25.ipynb
└── README.md
```

## Ruang Lingkup Materi & Eksperimen

1. **Implementasi Okapi BM25 dari Nol**
   * Menggunakan rumus IDF varian *Robertson–Sparck Jones* (RSJ) non-negatif (`+ 1` di dalam logaritma) agar bobot tetap stabil pada koleksi dokumen berukuran kecil.

2. **Eksperimen Kelas: Tuning Parameter $k_1$ dan $b$**
   * Pengujian nilai $k_1 \in \{0.0, 1.2, 10.0\}$ dengan $b = 0.75$ pada kueri `"laptop murah"`.
   * Menunjukkan pengaruh saturasi *Term Frequency* (TF): $k_1 = 0$ menghilangkan efek TF dan normalisasi panjang, $k_1 = 1.2$ memberikan keseimbangan optimal, sedangkan $k_1 = 10$ melonggarkan batas saturasi pengulangan kata.

3. **Studi Kasus 1: E-Commerce (`BM25F`)**
   * Pencarian produk untuk kueri `"laptop gaming murah"` dengan pembobotan *field* berbeda (bobot judul = $3\times$ bobot isi).
   * Hasil peringkat `Produk B (1,1462) > Produk A (0,9799) > Produk C (0,4448)` membuktikan bahwa saturasi TF dan bobot judul mampu menekan praktik *keyword stuffing*.

4. **Studi Kasus 2: Portal Jurnal UNM**
   * Evaluasi normalisasi panjang dokumen ($b = 0.75$) pada kueri `"temu kembali"`.
   * Jurnal A yang padat meraih skor `1,6621`, mengungguli Jurnal B yang sangat panjang (`0,5659`) dan Jurnal C tanpa kata kueri (`0,0000`).

5. **Tugas Mandiri: Analisis 5 Berita ($k_1 = 1.2$ vs. $k_1 = 0$)**
   * Pengujian kueri `"kecerdasan buatan pendidikan"` pada 5 dokumen berita dengan variasi panjang dokumen dan frekuensi kata.

## Ringkasan Hasil Tugas Mandiri (5 Berita)

| Berita | Panjang (Kata) | BM25 ($k_1=1.2, b=0.75$) | Peringkat ($k_1=1.2$) | BM25 ($k_1=0, b=0.75$) | Peringkat ($k_1=0$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Berita 5 | 14 | 1,2260 | 1 | 0,8630 | 1 |
| Berita 3 | 10 | 1,0156 | 2 | 0,8630 | 1 |
| Berita 2 | 14 | 0,9268 | 3 | 0,5754 | 4 |
| Berita 1 | 27 | 0,6690 | 4 | 0,8630 | 1 |
| Berita 4 | 14 | 0,3017 | 5 | 0,2877 | 5 |

Saat $k_1 = 0$, suku pembobotan TF dan normalisasi panjang tereduksi menjadi nilai biner sehingga BM25 berubah menjadi penjumlahan IDF biner (*Binary Independence Model*).

## Dependensi

* Python 3.10+
* `pandas`

Instalasi pustaka:
```bash
pip install pandas jupyter
```

## Cara Menjalankan

```bash
jupyter notebook Pertemuan_11_Model_Probabilistik_BM25.ipynb
```