import math
import re
from collections import Counter

STOPWORDS = {
    "dan", "di", "yang", "untuk", "pada", "dengan", "serta", "dari", "dalam", "ke"
}


def preprocess(teks):
    tokens = re.findall(r"\w+", teks.lower())
    return [t for t in tokens if t not in STOPWORDS]


# Representasi produk sesuai skenario ilustrasi pada slide
produk = {
    "A": {
        "judul": "Promo Laptop Laptop Laptop Laptop Laptop Diskon",
        "isi": (
            "Jual laptop laptop laptop laptop laptop murah gaming "
            "spesifikasi standar untuk pemakaian harian dan tugas kantor"
        ),
    },
    "B": {
        "judul": "Laptop Gaming Murah RTX untuk Mahasiswa",
        "isi": (
            "Laptop gaming murah dengan performa stabil sistem pendingin "
            "baik dan layar tajam untuk kuliah"
        ),
    },
    "C": {
        "judul": "Laptop Gaming Performa Tinggi Seri Pro",
        "isi": (
            "Laptop gaming dengan prosesor cepat kartu grafis khusus "
            "dan layar tajam untuk kebutuhan desain berat"
        ),
    },
}


def hitung_bm25f(koleksi, query, k1=1.2, b=0.75, bobot_judul=2.5, bobot_isi=1.0):
    # Praproses tiap field secara konsisten
    terproses = {}
    for kode, doc in koleksi.items():
        terproses[kode] = {
            "judul": preprocess(doc["judul"]),
            "isi": preprocess(doc["isi"]),
        }

    n_dok = len(terproses)
    avgdl_judul = sum(len(d["judul"]) for d in terproses.values()) / n_dok
    avgdl_isi = sum(len(d["isi"]) for d in terproses.values()) / n_dok

    query_terms = list(dict.fromkeys(preprocess(query)))

    # Hitung DF dan IDF positif berbasis RSJ untuk setiap term query
    idf = {}
    for term in query_terms:
        df = sum(
            1 for d in terproses.values()
            if term in d["judul"] or term in d["isi"]
        )
        idf[term] = math.log(((n_dok - df + 0.5) / (df + 0.5)) + 1.0)

    hasil = {}
    for kode, d in terproses.items():
        tf_judul = Counter(d["judul"])
        tf_isi = Counter(d["isi"])

        # Normalisasi panjang masing-masing field
        norm_judul = 1 - b + b * (len(d["judul"]) / avgdl_judul)
        norm_isi = 1 - b + b * (len(d["isi"]) / avgdl_isi)

        skor_total = 0.0
        rincian = {}
        for term in query_terms:
            # Gabungkan bukti antarfield sebelum saturasi TF (BM25F)
            tf_gabungan = (
                bobot_judul * (tf_judul[term] / norm_judul)
                + bobot_isi * (tf_isi[term] / norm_isi)
            )
            if tf_gabungan > 0:
                kontribusi = idf[term] * (tf_gabungan * (k1 + 1)) / (tf_gabungan + k1)
            else:
                kontribusi = 0.0
            rincian[term] = kontribusi
            skor_total += kontribusi

        hasil[kode] = {"skor": skor_total, "rincian": rincian}

    return hasil, idf


if __name__ == "__main__":
    query = "laptop gaming murah"
    hasil, idf = hitung_bm25f(produk, query)
    ranking = sorted(hasil.items(), key=lambda x: x[1]["skor"], reverse=True)

    print(f"Query: '{query}'")
    print("IDF  :", {t: round(v, 4) for t, v in idf.items()})
    print("\nUrutan Ranking (Target: B -> A -> C):")
    for peringkat, (kode, info) in enumerate(ranking, 1):
        rincian_str = ", ".join(f"{t}={v:.4f}" for t, v in info["rincian"].items())
        print(f"{peringkat}. Produk {kode} | Skor: {info['skor']:.4f} ({rincian_str})")