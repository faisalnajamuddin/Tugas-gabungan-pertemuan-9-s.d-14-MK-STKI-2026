"""
Tugas Pertemuan 11 - Sistem Temu Kembali Informasi
Menghitung BM25 untuk 5 berita (k1 = 1,2 dan k1 = 0; b = 0,75).

IDF yang dipakai: ln(1 + (N - n + 0,5) / (n + 0,5))  (varian Lucene, selalu positif)
Jalankan: python bm25_tugas.py
"""
import math
from collections import Counter

DOCS = {
    "D1": "banjir makassar rendam ribuan rumah warga",
    "D2": "banjir bandang landa makassar banjir meluas banjir",
    "D3": "harga beras naik di makassar",
    "D4": "pemkot makassar siapkan penanganan banjir dan normalisasi drainase kota",
    "D5": "timnas menang telak",
}
QUERY = "banjir makassar".split()


def bm25(docs, query, k1, b, verbose=False):
    names = list(docs)
    tf = {n: Counter(docs[n].split()) for n in names}
    N = len(names)
    panjang = {n: sum(tf[n].values()) for n in names}
    avgdl = sum(panjang.values()) / N

    idf = {}
    for t in query:
        n_t = sum(1 for n in names if tf[n][t] > 0)
        idf[t] = math.log(1 + (N - n_t + 0.5) / (n_t + 0.5))

    if verbose:
        print(f"N = {N}, avgdl = {avgdl}")
        for t in query:
            print(f"IDF({t}) = {idf[t]:.3f}")

    skor = {}
    for n in names:
        L = 1 - b + b * panjang[n] / avgdl
        s = 0.0
        for t in query:
            f = tf[n][t]
            if f:
                s += idf[t] * f * (k1 + 1) / (f + k1 * L)
        skor[n] = s
    return sorted(skor.items(), key=lambda x: -x[1])


def cetak(judul, hasil):
    print(f"\n{judul}")
    print("Rank | Dok | Skor")
    for i, (n, s) in enumerate(hasil, 1):
        print(f"{i:>4} | {n}  | {s:.3f}")


if __name__ == "__main__":
    cetak("k1 = 1,2 ; b = 0,75", bm25(DOCS, QUERY, 1.2, 0.75, verbose=True))
    cetak("k1 = 0 ; b = 0,75", bm25(DOCS, QUERY, 0.0, 0.75))
