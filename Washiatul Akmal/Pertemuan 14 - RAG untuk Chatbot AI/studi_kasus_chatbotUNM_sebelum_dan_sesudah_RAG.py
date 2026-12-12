import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Koleksi chunk dari Panduan Wisuda UNM 2026
CHUNKS_UNM = [
    {
        "id": "C1",
        "sumber": "Panduan Wisuda UNM 2026",
        "halaman": 1,
        "isi": "Pelaksanaan wisuda UNM tahun 2026 diselenggarakan pada tiga periode, yaitu Maret, Juli, dan November di Pelataran Menara Pinisi.",
    },
    {
        "id": "C2",
        "sumber": "Panduan Wisuda UNM 2026",
        "halaman": 3,
        "isi": "Syarat pendaftaran wisuda UNM mewajibkan mahasiswa melakukan upload artikel jurnal hasil skripsi ke portal jurnal terakreditasi SINTA serta melampirkan bukti unggah.",
    },
    {
        "id": "C3",
        "sumber": "Panduan Wisuda UNM 2026",
        "halaman": 3,
        "isi": "Syarat administrasi wisuda UNM berikutnya adalah mengurus surat keterangan bebas pustaka dari UPT Perpustakaan UNM dan perpustakaan fakultas.",
    },
    {
        "id": "C4",
        "sumber": "Panduan Wisuda UNM 2026",
        "halaman": 3,
        "isi": "Calon wisudawan UNM wajib mengisi formulir tracer study secara daring pada portal alumni sebagai salah satu syarat pendaftaran wisuda.",
    },
    {
        "id": "C5",
        "sumber": "Panduan Wisuda UNM 2026",
        "halaman": 5,
        "isi": "Pengambilan toga dan perlengkapan wisuda dilayani di masing-masing fakultas paling lambat tiga hari sebelum pelaksanaan gladi bersih.",
    },
    {
        "id": "C6",
        "sumber": "Panduan Wisuda UNM 2026",
        "halaman": 7,
        "isi": "Pengambilan ijazah dan transkrip nilai asli dilakukan di bagian akademik fakultas dengan membawa bukti penyerahan tanda terima wisuda.",
    },
]


def retrieve_top_k(query, chunks, model, k=3):
    teks_chunks = [c["isi"] for c in chunks]
    emb_chunks = model.encode(teks_chunks, normalize_embeddings=True)
    emb_query = model.encode([query], normalize_embeddings=True)

    skor = cosine_similarity(emb_query, emb_chunks)[0]
    indeks_top = np.argsort(skor)[::-1][:k]
    return [(chunks[i], float(skor[i])) for i in indeks_top]


def chatbot_sebelum_rag(query):
    # Jawaban generik tanpa akses dokumen kampus; syarat khusus UNM tidak tercakup
    return (
        "Secara umum, syarat mengikuti wisuda adalah telah lulus seluruh mata kuliah, "
        "melunasi pembayaran UKT, serta mengumpulkan naskah skripsi yang telah disahkan."
    )


def bangun_prompt_rag(query, retrieved_chunks):
    konteks = "\n".join(
        f"- [{c['sumber']} Hal. {c['halaman']}] {c['isi']}"
        for c, _ in retrieved_chunks
    )
    return (
        "Jawab pertanyaan mahasiswa hanya berdasarkan konteks dokumen berikut "
        "dan cantumkan sumber beserta nomor halamannya.\n\n"
        f"Konteks:\n{konteks}\n\n"
        f"Pertanyaan: {query}"
    )


def chatbot_dengan_rag(query, retrieved_chunks):
    # Menyusun jawaban berbasis chunk hasil retrieval (dapat diganti panggilan API LLM)
    poin = [f"- {c['isi']}" for c, _ in retrieved_chunks]
    referensi = sorted(
        {f"{c['sumber']} Hal. {c['halaman']}" for c, _ in retrieved_chunks}
    )
    return (
        "Berdasarkan dokumen resmi kampus, syarat pendaftaran wisuda UNM meliputi:\n"
        + "\n".join(poin)
        + "\nSumber rujukan: "
        + ", ".join(referensi)
        + "."
    )


if __name__ == "__main__":
    query = "Apa saja syarat pendaftaran wisuda di UNM tahun 2026?"
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

    print(f"Query: {query}\n")

    print("1. SEBELUM RAG (Jawaban Generik)")
    print(chatbot_sebelum_rag(query))

    hasil_retrieval = retrieve_top_k(query, CHUNKS_UNM, model, k=3)
    print("\n2. PROSES RETRIEVAL RAG (Top-3 Chunk)")
    for rank, (chunk, skor) in enumerate(hasil_retrieval, 1):
        print(
            f"  {rank}. {chunk['id']} ({chunk['sumber']} Hal. {chunk['halaman']}) "
            f"| Cosine: {skor:.4f}"
        )

    print("\n3. DENGAN RAG (Jawaban Berbasis Dokumen)")
    print(chatbot_dengan_rag(query, hasil_retrieval))