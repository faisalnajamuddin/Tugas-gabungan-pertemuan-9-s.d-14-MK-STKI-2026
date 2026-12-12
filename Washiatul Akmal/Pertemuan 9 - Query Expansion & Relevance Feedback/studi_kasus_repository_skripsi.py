import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

docs = {
    "D1": "Skripsi keamanan jaringan komputer kampus",
    "D2": "Skripsi manajemen jaringan komputer sekolah",
    "D3": "Skripsi jaringan syaraf tiruan klasifikasi citra",
    "D4": "Analisis kualitas jaringan nirkabel gedung",
    "D5": "Monitoring bandwidth jaringan lokal kantor",
    "D6": "Perancangan arsitektur network berbasis SDN",
    "D7": "Implementasi protokol komunikasi data serial",
    "D8": "Optimasi topologi LAN menggunakan VLAN",
    "D9": "Konfigurasi routing WAN antar cabang perusahaan",
    "D10": "Sistem keamanan server dan firewall komputer",
    "D11": "Penerapan syaraf tiruan untuk prediksi harga",
    "D12": "Klasifikasi teks berbasis syaraf tiruan mendalam",
    "D13": "Aplikasi mobile pemesanan makanan berbasis android",
    "D14": "Sistem informasi akademik berbasis web",
}

# dokumen yang relevan dengan topik jaringan komputer
qrel = {"D1", "D2", "D4", "D5", "D6", "D7", "D8", "D9", "D10"}
query_awal = "skripsi jaringan"

doc_ids = list(docs.keys())
vec = TfidfVectorizer()
tfidf_docs = vec.fit_transform(docs.values())


def cari(query):
    q_vec = vec.transform([query])
    skor = cosine_similarity(q_vec, tfidf_docs)[0]
    urutan = np.argsort(skor)[::-1]
    return [(doc_ids[i], float(skor[i])) for i in urutan if skor[i] > 0]


def ambil_istilah_prf(top_docs, query, limit=5):
    kata_query = set(query.lower().split())
    stopwords = {"dan", "untuk", "berbasis", "antar", "pada", "di"}
    teks = [docs[d] for d, _ in top_docs]

    v = TfidfVectorizer()
    mat = v.fit_transform(teks)
    fitur = v.get_feature_names_out()
    bobot = np.asarray(mat.sum(axis=0)).ravel()

    istilah = [
        fitur[i] for i in np.argsort(bobot)[::-1]
        if fitur[i] not in kata_query and fitur[i] not in stopwords
    ]
    return istilah[:limit]


def evaluasi(hasil, relevan):
    ditemukan = [d for d, _ in hasil]
    if not ditemukan:
        return 0.0, 0.0, 0.0

    cocok = [d for d in ditemukan if d in relevan]
    precision = len(cocok) / len(ditemukan)
    recall = len(cocok) / len(relevan)

    hit = 0
    total_p = 0.0
    for idx, doc_id in enumerate(ditemukan, 1):
        if doc_id in relevan:
            hit += 1
            total_p += hit / idx
    ap = total_p / len(relevan)

    return precision, recall, ap


# jalankan tiap skenario
hasil_baseline = cari(query_awal)

query_global = query_awal + " network komunikasi data LAN WAN"
hasil_global = cari(query_global)

istilah_prf = ambil_istilah_prf(hasil_baseline[:3], query_awal)
hasil_prf_mentah = cari(query_awal + " " + " ".join(istilah_prf))

# saring istilah yang mengarah ke topik jaringan syaraf tiruan
drift = {"syaraf", "tiruan", "klasifikasi", "citra"}
istilah_valid = [k for k in istilah_prf if k not in drift]
hasil_prf_valid = cari(query_awal + " " + " ".join(istilah_valid))

hasil_gabungan = cari(query_global + " " + " ".join(istilah_valid))

print("PRF mentah :", istilah_prf)
print("PRF valid  :", istilah_valid)
print()

daftar_uji = [
    ("Baseline", hasil_baseline),
    ("Global QE", hasil_global),
    ("PRF tanpa validasi", hasil_prf_mentah),
    ("PRF dengan validasi", hasil_prf_valid),
    ("Global + PRF valid", hasil_gabungan),
]

for nama, hasil in daftar_uji:
    p, r, m = evaluasi(hasil, qrel)
    ids = [d for d, _ in hasil]
    print(f"{nama} -> jumlah: {len(ids)}, P: {p:.3f}, R: {r:.3f}, MAP: {m:.3f}, dok: {ids}")