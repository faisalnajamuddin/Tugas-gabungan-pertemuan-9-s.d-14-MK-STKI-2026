"""
Website Chatbot RAG UNM Mini (Streamlit)

Pipeline: Chunking -> Indexing (embedding + Chroma) -> Hybrid Retrieval (BM25 + Dense, RRF)
          -> Rerank (cross-encoder) -> Augmentation (prompt) -> Generation (LLM)

Jalankan:  streamlit run app.py
"""
import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st

# ----------------------------- Konfigurasi -----------------------------
DATA_DIR = Path("data")
DB_DIR = "chroma_db"
COLLECTION = "unm_docs"

EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"        # mendukung Bahasa Indonesia
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"  # reranker multibahasa

CHUNK_WORDS = 400     # target 300-500 kata
OVERLAP_WORDS = 50    # overlap 50 kata
TOP_K_EACH = 10       # kandidat dari BM25 dan dense
TOP_K_RERANK = 8      # kandidat yang masuk reranker
TOP_K_FINAL = 3       # chunk final ke prompt
RRF_K = 60


PROVIDERS = {
    "OpenAI": {"base_url": None, "model": "gpt-4o-mini"},
    "Groq (gratis)": {"base_url": "https://api.groq.com/openai/v1", "model": "llama-3.3-70b-versatile"},
    "Gemini (gratis)": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-2.0-flash",
    },
    "Tanpa LLM (hanya lihat konteks)": {"base_url": None, "model": ""},
}

PROMPT_TEMPLATE = """Kamu adalah Chatbot UNM yang membantu mahasiswa.
Gunakan HANYA informasi dari Konteks di bawah ini untuk menjawab.
Jika jawaban tidak ada di Konteks, katakan: "Maaf, informasi itu tidak ada di dokumen yang saya punya. Silakan hubungi BAAK di baak@unm.ac.id."
Jangan menambahkan informasi dari pengetahuanmu sendiri.
Jawab singkat dalam maksimal tiga poin. Jika ada perhitungan, tunjukkan langkahnya.
Selalu sebutkan sumbernya di akhir jawaban (nama dokumen dan halaman).

Konteks:
{context}

Pertanyaan: {question}

Jawaban:"""

SCORE_COLS = ["faithfulness", "answer_relevance", "context_precision", "context_recall"]


# ----------------------------- Model (di-cache) -----------------------------
@st.cache_resource(show_spinner="Memuat model embedding...")
def get_embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBED_MODEL)


@st.cache_resource(show_spinner="Memuat model reranker...")
def get_reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANK_MODEL)


def tokenize(text):
    return re.findall(r"\w+", text.lower())


# ----------------------------- Loading dan chunking -----------------------------
def load_document(path: Path):
    """Kembalikan list (teks, nomor_halaman)."""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return [(p.extract_text() or "", i + 1) for i, p in enumerate(reader.pages)]
    return [(path.read_text(encoding="utf-8"), 1)]


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    return [re.sub(r"\s+", " ", s).strip() for s in parts if s and s.strip()]


def chunk_document(path: Path):
    """Chunk ~400 kata, overlap 50 kata, dipotong di batas kalimat."""
    sents = []  # (kalimat, halaman)
    for text, page in load_document(path):
        for s in split_sentences(text):
            sents.append((s, page))

    m = re.search(r"(20\d{2})", path.stem)
    year = int(m.group(1)) if m else 0

    chunks, cur, cur_words = [], [], 0

    def emit():
        if not cur:
            return
        p0, p1 = cur[0][1], cur[-1][1]
        chunks.append(
            {
                "text": " ".join(s for s, _ in cur),
                "source": path.name,
                "page": str(p0) if p0 == p1 else f"{p0}-{p1}",
                "year": year,
            }
        )

    for sent, page in sents:
        w = len(sent.split())
        if cur_words + w > CHUNK_WORDS and cur:
            emit()
            keep, kw = [], 0  # overlap ~50 kata dari kalimat terakhir
            for item in reversed(cur):
                keep.insert(0, item)
                kw += len(item[0].split())
                if kw >= OVERLAP_WORDS:
                    break
            cur, cur_words = keep, kw
        cur.append((sent, page))
        cur_words += w
    emit()
    return chunks


def list_documents():
    DATA_DIR.mkdir(exist_ok=True)
    return sorted(p for p in DATA_DIR.glob("*") if p.suffix.lower() in {".txt", ".pdf"})


# ----------------------------- Indexing -----------------------------
def build_index():
    import chromadb

    files = list_documents()
    if not files:
        raise RuntimeError(f"Tidak ada file .pdf/.txt di folder {DATA_DIR}/")

    chunks = []
    for f in files:
        chunks.extend(chunk_document(f))

    texts = [c["text"] for c in chunks]
    vectors = get_embedder().encode(texts, normalize_embeddings=True)

    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    col.add(
        ids=[f"c{i}" for i in range(len(chunks))],
        documents=texts,
        embeddings=vectors.tolist(),
        metadatas=[{"source": c["source"], "page": c["page"], "year": c["year"]} for c in chunks],
    )
    return len(files), len(chunks)


def index_exists():
    import chromadb

    try:
        col = chromadb.PersistentClient(path=DB_DIR).get_collection(COLLECTION)
        return col.count() > 0
    except Exception:
        return False


# ----------------------------- Retrieval -----------------------------
class Retriever:
    def __init__(self):
        import chromadb
        from rank_bm25 import BM25Okapi

        self.col = chromadb.PersistentClient(path=DB_DIR).get_collection(COLLECTION)
        data = self.col.get(include=["documents", "metadatas"])
        self.ids, self.docs, self.metas = data["ids"], data["documents"], data["metadatas"]
        self.pos = {cid: i for i, cid in enumerate(self.ids)}
        self.bm25 = BM25Okapi([tokenize(d) for d in self.docs])

    def bm25_search(self, query, k):
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.ids[i] for i in order]

    def dense_search(self, query, k):
        qv = get_embedder().encode([query], normalize_embeddings=True).tolist()
        return self.col.query(query_embeddings=qv, n_results=min(k, len(self.ids)))["ids"][0]

    def hybrid(self, query):
        """Reciprocal Rank Fusion dari BM25 dan dense retrieval."""
        fused = {}
        for ranking in (self.bm25_search(query, TOP_K_EACH), self.dense_search(query, TOP_K_EACH)):
            for rank, cid in enumerate(ranking, start=1):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank)
        return sorted(fused, key=fused.get, reverse=True)

    def retrieve(self, query):
        cands = [self.pos[c] for c in self.hybrid(query)[:TOP_K_RERANK]]
        scores = get_reranker().predict([(query, self.docs[i]) for i in cands])
        ranked = sorted(zip(cands, scores), key=lambda x: x[1], reverse=True)[:TOP_K_FINAL]
        return [
            {
                "text": self.docs[i],
                "source": self.metas[i]["source"],
                "page": self.metas[i]["page"],
                "score": float(s),
            }
            for i, s in ranked
        ]


@st.cache_resource(show_spinner="Memuat index...")
def get_retriever(version: int):
    # `version` hanya dipakai agar cache dibuang setelah index dibangun ulang.
    return Retriever()


# ----------------------------- Augmentation + Generation -----------------------------
def build_prompt(question, chunks):
    context = "\n\n".join(f"[Sumber: {c['source']}, hal. {c['page']}]\n{c['text']}" for c in chunks)
    return PROMPT_TEMPLATE.format(context=context, question=question)


def generate(prompt, chunks, provider, model, api_key):
    cfg = PROVIDERS[provider]
    if provider.startswith("Tanpa LLM"):
        top = chunks[0]
        return (
            "*(Mode tanpa LLM: berikut potongan dokumen teratas)*\n\n"
            f"{top['text'][:700]}...\n\nSumber: {top['source']}, hal. {top['page']}"
        )
    if not api_key:
        return "API key belum diisi. Isi di sidebar, atau pilih mode 'Tanpa LLM'."
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=cfg["base_url"])
    resp = client.chat.completions.create(
        model=model or cfg["model"],
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return resp.choices[0].message.content.strip()


def answer(question, retriever, provider, model, api_key):
    chunks = retriever.retrieve(question)
    prompt = build_prompt(question, chunks)
    try:
        text = generate(prompt, chunks, provider, model, api_key)
    except Exception as e:  # key salah, kuota habis, model tidak ada, dll.
        text = f"Terjadi kesalahan saat memanggil LLM: {e}"
    return text, chunks


def show_sources(chunks):
    with st.expander("Lihat sumber dokumen"):
        for c in chunks:
            st.markdown(f"**{c['source']}**, hal. {c['page']} (skor rerank {c['score']:.2f})")
            st.caption(c["text"][:500] + ("..." if len(c["text"]) > 500 else ""))


# ----------------------------- Halaman -----------------------------
st.set_page_config(page_title="Chatbot UNM", page_icon="🎓", layout="wide")
st.title("🎓 Chatbot UNM")
st.caption("Tanya seputar dokumen kampus. Jawaban dibuat dari dokumen yang diindeks, bukan dari tebakan model.")

if "index_version" not in st.session_state:
    st.session_state.index_version = 0
if "messages" not in st.session_state:
    st.session_state.messages = []

# ----- Sidebar -----
with st.sidebar:
    st.header("⚙️ Pengaturan")

    provider = st.selectbox("Penyedia LLM", list(PROVIDERS.keys()))
    model = st.text_input("Nama model", value=PROVIDERS[provider]["model"], key=f"model_{provider}")
    env_key = os.getenv("OPENAI_API_KEY", "") if provider == "OpenAI" else ""
    api_key = st.text_input("API key", value=env_key, type="password", help="Tidak disimpan ke file.")

    st.divider()
    st.subheader("📚 Dokumen")
    uploads = st.file_uploader("Tambah dokumen (PDF/TXT)", type=["pdf", "txt"], accept_multiple_files=True)
    if uploads:
        DATA_DIR.mkdir(exist_ok=True)
        for up in uploads:
            (DATA_DIR / up.name).write_bytes(up.getbuffer())
        st.success(f"{len(uploads)} file disimpan. Klik tombol di bawah untuk memperbarui index.")

    docs = list_documents()
    st.write(f"Jumlah dokumen di `data/`: **{len(docs)}**")
    with st.expander("Daftar dokumen"):
        for d in docs:
            st.write("•", d.name)

    if st.button("🔄 Bangun / perbarui index", use_container_width=True):
        try:
            with st.spinner("Membangun index..."):
                n_docs, n_chunks = build_index()
            st.session_state.index_version += 1
            st.success(f"Index selesai: {n_docs} dokumen, {n_chunks} chunk.")
        except Exception as e:
            st.error(str(e))

    if st.button("🗑️ Hapus riwayat chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

ready = index_exists()
if not ready:
    st.warning("Index belum ada. Taruh dokumen di folder `data/`, lalu klik **Bangun / perbarui index** di sidebar.")

tab_chat, tab_eval = st.tabs(["💬 Chatbot", "📊 Evaluasi"])

# ----- Tab Chatbot -----
with tab_chat:
    if not st.session_state.messages:
        st.info("Contoh pertanyaan: *Berapa ukuran margin pengetikan skripsi?* atau *Bagaimana cara mendapatkan kode verifikasi registrasi?*")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("chunks"):
                show_sources(msg["chunks"])

    question = st.chat_input("Tulis pertanyaan Anda...", disabled=not ready)
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Mencari dokumen dan menyusun jawaban..."):
                retriever = get_retriever(st.session_state.index_version)
                text, chunks = answer(question, retriever, provider, model, api_key)
            st.markdown(text)
            show_sources(chunks)
        st.session_state.messages.append({"role": "assistant", "content": text, "chunks": chunks})

# ----- Tab Evaluasi -----
with tab_eval:
    st.subheader("Evaluasi manual 10 pertanyaan")
    st.write(
        "Jalankan semua pertanyaan, lalu isi skor 0 sampai 1 pada tabel: "
        "**Faithfulness**, **Answer Relevance**, **Context Precision**, **Context Recall**."
    )

    q_file = Path("pertanyaan.csv")
    uploaded_q = st.file_uploader("Atau unggah pertanyaan.csv sendiri", type=["csv"], key="q_upload")
    if uploaded_q is not None:
        df_q = pd.read_csv(uploaded_q)
    elif q_file.exists():
        df_q = pd.read_csv(q_file)
    else:
        df_q = None
        st.info("Letakkan `pertanyaan.csv` (kolom: id, pertanyaan, jenis, kunci_jawaban) di folder aplikasi.")

    if df_q is not None and st.button("▶️ Jalankan evaluasi", disabled=not ready):
        retriever = get_retriever(st.session_state.index_version)
        rows, bar = [], st.progress(0.0)
        for i, (_, r) in enumerate(df_q.iterrows(), start=1):
            text, chunks = answer(r["pertanyaan"], retriever, provider, model, api_key)
            rows.append(
                {
                    **r.to_dict(),
                    "jawaban_chatbot": text,
                    "sumber_chunk": " | ".join(f"{c['source']} hal.{c['page']}" for c in chunks),
                    **{c: None for c in SCORE_COLS},
                    "catatan": "",
                }
            )
            bar.progress(i / len(df_q))
        st.session_state.eval_df = pd.DataFrame(rows)

    if "eval_df" in st.session_state:
        df_eval = st.session_state.eval_df
        locked = [c for c in df_eval.columns if c not in SCORE_COLS + ["catatan"]]
        edited = st.data_editor(
            df_eval,
            disabled=locked,
            use_container_width=True,
            column_config={
                c: st.column_config.NumberColumn(c, min_value=0.0, max_value=1.0, step=0.1) for c in SCORE_COLS
            },
            key="eval_editor",
        )
        scored = edited[SCORE_COLS].apply(pd.to_numeric, errors="coerce")
        if scored.notna().any().any():
            st.markdown("**Rata-rata skor**")
            st.dataframe(scored.mean().round(2).to_frame("rata-rata").T, use_container_width=True)
            if "jenis" in edited.columns:
                st.markdown("**Per jenis pertanyaan**")
                st.dataframe(
                    pd.concat([edited["jenis"], scored], axis=1).groupby("jenis").mean().round(2),
                    use_container_width=True,
                )
        st.download_button(
            "⬇️ Unduh hasil_evaluasi.csv",
            edited.to_csv(index=False).encode("utf-8"),
            file_name="hasil_evaluasi.csv",
            mime="text/csv",
        )
