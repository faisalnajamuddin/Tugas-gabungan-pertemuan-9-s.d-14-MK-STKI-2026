import csv
import os
import numpy as np
import streamlit as st
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Chatbot RAG UNM Mini", layout="wide")

docs = [
    "Universitas Negeri Makassar (UNM) memiliki beberapa kampus di Makassar dan sekitarnya, antara lain Kampus Parangtambung, Kampus Gunung Sari, Kampus Banta-Bantaeng, Kampus Tidung, dan Kampus Bone/Parepare sesuai fakultas masing-masing.",
    "Program Studi Teknik Informatika dan Ilmu Komputer berada di bawah Fakultas Matematika dan Ilmu Pengetahuan Alam (FMIPA) UNM dengan materi praktikum pemrograman, jaringan komputer, basis data, kecerdasan buatan, dan sistem temu kembali informasi.",
    "Pengisian Kartu Rencana Studi (KRS) mahasiswa UNM dilakukan secara daring melalui portal akademik kampus pada rentang waktu yang telah ditetapkan pada kalender akademik.",
    "Jumlah maksimal SKS yang dapat diambil mahasiswa pada tiap semester umumnya menyesuaikan Indeks Prestasi Semester (IPS) sebelumnya serta persetujuan Dosen Penasihat Akademik (PA).",
    "Dosen Penasihat Akademik (PA) bertugas membimbing mahasiswa saat perwalian KRS, memantau kemajuan studi, dan memberi arahan akademik selama masa kuliah.",
    "Perpustakaan UNM menyediakan layanan peminjaman koleksi buku, akses repository karya ilmiah dan skripsi mahasiswa, ruang baca, serta fasilitas pendukung riset sivitas akademika.",
    "Pembayaran Uang Kuliah Tunggal (UKT) pada awal semester dilakukan melalui kanal bank mitra resmi yang bekerja sama dengan UNM sesuai jadwal pembayaran.",
    "Mahasiswa yang menghadapi kendala finansial dapat mengajukan peninjauan UKT, cicilan, atau program beasiswa sesuai ketentuan dan jadwal pengumuman kemahasiswaan UNM.",
    "Program Kreativitas Mahasiswa (PKM) dan Program Pembinaan Mahasiswa Wirausaha (P2MW) menjadi wadah pembinaan serta pendanaan ide riset, inovasi, dan usaha mahasiswa.",
    "Mahasiswa yang menyusun skripsi wajib melalui tahapan akademik seperti seminar proposal, seminar hasil, dan ujian tutup atau skripsi sesuai pedoman fakultas.",
    "Kuliah Kerja Nyata (KKN) merupakan kegiatan pengabdian kepada masyarakat yang diikuti mahasiswa setelah memenuhi syarat minimal SKS dan ketentuan akademik.",
    "Kalender akademik UNM memuat jadwal masa perkuliahan efektif, pengisian KRS, Ujian Tengah Semester (UTS), Ujian Akhir Semester (UAS), penginputan nilai, dan masa libur.",
    "Kartu Tanda Mahasiswa (KTM) berlaku sebagai identitas resmi mahasiswa UNM untuk administrasi akademik, layanan perpustakaan, serta kegiatan kemahasiswaan.",
    "Pengajuan surat keterangan aktif kuliah, surat pengantar penelitian atau observasi, dan legalisir dokumen akademik dilakukan melalui layanan administrasi jurusan atau fakultas atau portal terkait.",
    "Kelembagaan mahasiswa di UNM meliputi Badan Eksekutif Mahasiswa (BEM), Dewan Mahasiswa atau MPM, Himpunan Mahasiswa Jurusan (HMJ), dan Unit Kegiatan Mahasiswa (UKM).",
    "Sarana prasarana pendukung di kampus meliputi ruang kelas, laboratorium praktikum, tempat ibadah, kantin kampus, area parkir, serta gedung atau aula pertemuan.",
    "Etika akademik dan integritas ilmiah mewajibkan mahasiswa menjauhi plagiarisme, pemalsuan data, serta pelanggaran tata tertib selama kuliah maupun penulisan tugas akhir.",
    "Mahasiswa yang berhalangan kuliah sementara dan ingin mengambil cuti akademik harus mengajukan permohonan resmi sesuai jadwal dan aturan UNM.",
    "Wisuda UNM dilaksanakan secara berkala bagi mahasiswa yang telah menuntaskan seluruh SKS, lulus ujian skripsi, dan memenuhi syarat yudisium fakultas.",
    "Pengumuman resmi terkait jadwal akademik, beasiswa, administrasi, dan layanan kemahasiswaan diinformasikan melalui kanal resmi UNM dan fakultas.",
]

questions = [
    "Di mana saja lokasi kampus UNM dan fakultas apa yang menaungi prodi Teknik Informatika?",
    "Bagaimana proses pengisian KRS dan apa tugas Dosen Penasihat Akademik?",
    "Apa saja layanan utama yang ada di perpustakaan UNM?",
    "Bagaimana cara membayar UKT dan apa pilihan bantuan jika mahasiswa terkendala biaya?",
    "Apa program pendanaan mahasiswa untuk kegiatan riset, inovasi, atau wirausaha?",
    "Apa saja tahapan penyusunan skripsi sampai wisuda di UNM?",
    "Apa fungsi KTM dan bagaimana mengurus surat pengantar observasi atau keterangan aktif kuliah?",
    "Organisasi kemahasiswaan apa saja yang terdapat di UNM?",
    "Bagaimana cara mengajukan cuti akademik sementara di UNM?",
    "Bagaimana ketentuan UNM mengenai plagiarisme dan kejujuran akademik?",
]


@st.cache_resource
def load_retrievers():
    tokenized = [d.lower().split() for d in docs]
    bm25_idx = BM25Okapi(tokenized)
    bi_enc = SentenceTransformer("all-MiniLM-L6-v2")
    embs = bi_enc.encode(docs, normalize_embeddings=True)
    cross_enc = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return bm25_idx, bi_enc, embs, cross_enc


bm25, bi_encoder, doc_embs, cross_encoder = load_retrievers()


def rrf_merge(bm25_order: list[int], dense_order: list[int], k: int = 60) -> list[int]:
    scores: dict[int, float] = {}
    for rank, doc_idx in enumerate(bm25_order, start=1):
        scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (k + rank)
    for rank, doc_idx in enumerate(dense_order, start=1):
        scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (k + rank)
    return [doc_idx for doc_idx, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]


def retrieve_and_answer(query: str, top_k: int = 3):
    b_scores = bm25.get_scores(query.lower().split())
    bm25_order = [int(i) for i in np.argsort(b_scores)[::-1]]

    q_emb = bi_encoder.encode([query], normalize_embeddings=True)
    d_scores = cosine_similarity(q_emb, doc_embs)[0]
    dense_order = [int(i) for i in np.argsort(d_scores)[::-1]]

    candidates = rrf_merge(bm25_order, dense_order, k=60)[:6]
    pairs = [(query, docs[idx]) for idx in candidates]
    ce_scores = cross_encoder.predict(pairs)
    reranked = sorted(zip(candidates, ce_scores), key=lambda x: x[1], reverse=True)[:top_k]

    context_lines = "\n".join([f"[D{idx + 1}] {docs[idx]}" for idx, _ in reranked])
    prompt = (
        "Anda adalah asisten informasi mini UNM. Jawab pertanyaan pengguna HANYA berdasarkan konteks "
        "dokumen di bawah ini dengan bahasa Indonesia yang jelas dan ringkas. Sertakan rujukan [D#].\n\n"
        f"KONTEKS:\n{context_lines}\n\nPERTANYAAN:\n{query}\n\nJAWABAN:"
    )

    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        try:
            from google import genai
            client = genai.Client(api_key=api_key)
            resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
            if resp.text:
                return resp.text.strip(), reranked, prompt
        except Exception as exc:
            st.warning(f"Fallback ekstraktif dipakai karena kendala API: {exc}")

    ringkasan = " ".join([f"{docs[idx]} [D{idx + 1}]" for idx, _ in reranked[:2]])
    return f"Berdasarkan dokumen UNM yang relevan: {ringkasan}", reranked, prompt


st.title("Chatbot RAG UNM Mini")
st.caption("Hybrid Retrieval (BM25 + Dense via RRF) + Cross-Encoder Reranking + Prompt & Generation")

pilihan_q = st.selectbox("Pilih salah satu dari 10 pertanyaan uji (atau ketik sendiri di bawah):", ["(Ketik pertanyaan sendiri)"] + questions)
query_input = st.text_input(
    "Pertanyaan:",
    value="" if pilihan_q == "(Ketik pertanyaan sendiri)" else pilihan_q,
)

if st.button("Jalankan RAG") and query_input.strip():
    answer, top_docs, prompt_txt = retrieve_and_answer(query_input.strip(), top_k=3)
    st.subheader("Jawaban Chatbot")
    st.write(answer)

    st.subheader("Top-3 Dokumen Setelah Reranking")
    for rank_i, (d_idx, sc) in enumerate(top_docs, start=1):
        st.write(f"**#{rank_i} — D{d_idx + 1}** (Skor Cross-Encoder: `{sc:.3f}`): {docs[d_idx]}")

    with st.expander("Lihat Prompt Lengkap"):
        st.code(prompt_txt, language="text")

if st.button("Proses Semua 10 Pertanyaan & Simpan ke hasil_rag_unm.csv"):
    export_rows = []
    for i, q in enumerate(questions, start=1):
        ans, top_docs, _ = retrieve_and_answer(q, top_k=3)
        top_str = ", ".join([f"D{d_idx + 1}({sc:.2f})" for d_idx, sc in top_docs])
        export_rows.append({
            "no": f"Q{i}",
            "pertanyaan": q,
            "top3_dokumen": top_str,
            "jawaban_chatbot": ans,
            "evaluasi_manual": "",
            "catatan_manual": "",
        })
    with open("hasil_rag_unm.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["no", "pertanyaan", "top3_dokumen", "jawaban_chatbot", "evaluasi_manual", "catatan_manual"],
        )
        writer.writeheader()
        writer.writerows(export_rows)
    st.success("Berhasil menyimpan 10 pertanyaan ke hasil_rag_unm.csv!")
    st.dataframe(export_rows, use_container_width=True)