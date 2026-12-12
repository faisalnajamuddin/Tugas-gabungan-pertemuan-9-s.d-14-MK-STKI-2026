import math
import re
from collections import Counter

STOPWORDS = {
    "dan", "di", "yang", "untuk", "pada", "dengan", "serta", "dari", "dalam", "ke"
}


def preprocess(teks):
    tokens = re.findall(r"\w+", teks.lower())
    return [t for t in tokens if t not in STOPWORDS]


# Satu bagian padat (setara 5 halaman) untuk topik temu kembali
teks_relevan = (
    "Sistem temu kembali informasi membantu pengguna menemukan artikel ilmiah secara cepat. "
    "Model temu kembali berbasis BM25 menggunakan pembobotan IDF serta saturasi frekuensi kata. "
    "Normalisasi panjang dokumen menjaga kepadatan bukti pada temu kembali informasi akademik. "
    "Pengujian sistem temu kembali pada portal jurnal menunjukkan peningkatan presisi pencarian. "
    "Evaluasi ranking menggunakan MAP dan NDCG memastikan dokumen relevan berada di urutan teratas."
)

# Bab lain di luar topik diulang 19 kali agar rasio panjang token mendekati 100 halaman vs 5 halaman
teks_bab_lain = (
    "Perancangan jaringan komputer kampus memerlukan pengaturan routing dan keamanan paket data. "
    "Pengelolaan basis data relasional menjaga konsistensi transaksi serta integritas tabel akademik. "
    "Pemrograman perangkat mikrokontroler mendukung pemantauan sensor suhu dan kelembapan ruangan. "
    "Evaluasi antarmuka aplikasi web berfokus pada kemudahan navigasi dan kecepatan akses layanan. "
    "Manajemen sistem operasi mengatur alokasi memori serta penjadwalan proses pada server lokal. "
) * 19

jurnal = {
    "A": {
        "judul": "Sistem Temu Kembali Informasi Berbasis BM25 pada Portal Jurnal",
        "isi": teks_relevan,
    },
    "B": {
        "judul": "Kumpulan Laporan Penelitian Teknologi Informasi dan Rekayasa Sistem Komputer",
        "isi": teks_relevan + " " + teks_bab_lain,
    },
    "C": {
        "judul": "Analisis Kinerja Jaringan Komputer Menggunakan Protokol Routing Dinamis",
        "isi": (
            "Pengujian protokol routing dinamis dilakukan pada topologi jaringan kampus skala menengah. "
            "Parameter latensi dan throughput diukur untuk menilai kestabilan pengiriman paket data. "
            "Konfigurasi firewall diterapkan guna membatasi akses tidak sah pada server internal. "
            "Pemantauan trafik jaringan membantu administrator mendeteksi anomali sejak tahap awal. "
            "Hasil eksperimen menunjukkan peningkatan efisiensi jalur komunikasi antar gedung."
        ),
    },
}


def hitung_bm25f_jurnal(koleksi, query, k1=1.2, b=0.75, bobot_judul=2.5, bobot_isi=1.0):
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

        len_isi = len(d["isi"])
        norm_judul = 1 - b + b * (len(d["judul"]) / avgdl_judul)
        norm_isi = 1 - b + b * (len_isi / avgdl_isi)

        skor_total = 0.0
        for term in query_terms:
            tf_gabungan = (
                bobot_judul * (tf_judul[term] / norm_judul)
                + bobot_isi * (tf_isi[term] / norm_isi)
            )
            if tf_gabungan > 0:
                skor_total += idf[term] * (tf_gabungan * (k1 + 1)) / (tf_gabungan + k1)

        hasil[kode] = {
            "skor": skor_total,
            "token_isi": len_isi,
            "faktor_panjang_isi": norm_isi,
        }

    return hasil, idf, avgdl_isi


if __name__ == "__main__":
    query = "temu kembali"
    hasil, idf, avgdl_isi = hitung_bm25f_jurnal(jurnal, query)
    ranking = sorted(hasil.items(), key=lambda x: x[1]["skor"], reverse=True)

    print(f"Query     : '{query}'")
    print(f"avgdl_isi : {avgdl_isi:.2f} token")
    print("IDF       :", {t: round(v, 4) for t, v in idf.items()})
    print("\nUrutan Ranking (Target: A -> B -> C):")
    for peringkat, (kode, info) in enumerate(ranking, 1):
        print(
            f"{peringkat}. Jurnal {kode} | Skor: {info['skor']:.4f} | "
            f"Token isi: {info['token_isi']} | Faktor panjang (L): {info['faktor_panjang_isi']:.3f}"
        )