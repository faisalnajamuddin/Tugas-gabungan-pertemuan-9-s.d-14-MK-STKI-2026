import os
import re
import json
from pathlib import Path

import requests
import streamlit as st
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

APP_DIR = Path(__file__).parent
DOC_DIR = APP_DIR / "dokumen"
DOC_DIR.mkdir(exist_ok=True)

st.set_page_config(page_title="Chatbot UNM RAG", page_icon="🎓", layout="wide")
st.title("🎓 Chatbot UNM — Retrieval-Augmented Generation")
st.caption("Hybrid Retrieval (BM25 + OpenAI Embeddings) • LLM Reranking • Jawaban bersumber dari dokumen")

def tokenize(text):
    return re.findall(r"\b[a-zA-Z0-9À-ÿ]+\b", text.lower())

def read_pdf(path):
    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)

def load_documents(uploaded_files):
    docs = []
    for file in DOC_DIR.iterdir():
        if file.is_file() and file.suffix.lower() in {".txt", ".pdf"}:
            try:
                content = read_pdf(file) if file.suffix.lower() == ".pdf" else file.read_text(encoding="utf-8", errors="ignore")
                if content.strip():
                    docs.append((file.name, content))
            except Exception as exc:
                st.warning(f"Gagal membaca {file.name}: {exc}")
    for file in uploaded_files or []:
        try:
            suffix = Path(file.name).suffix.lower()
            if suffix == ".pdf":
                import io
                reader = PdfReader(io.BytesIO(file.getvalue()))
                content = "\n".join(page.extract_text() or "" for page in reader.pages)
            elif suffix == ".txt":
                content = file.getvalue().decode("utf-8", errors="ignore")
            else:
                continue
            if content.strip():
                docs.append((file.name, content))
        except Exception as exc:
            st.warning(f"Gagal membaca unggahan {file.name}: {exc}")
    # Avoid duplicate names when folder and uploader overlap.
    unique = {}
    for name, content in docs:
        unique[name] = content
    return list(unique.items())

def chunk_text(text, chunk_words=400, overlap=50):
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(1, chunk_words - overlap)
    for start in range(0, len(words), step):
        piece = " ".join(words[start:start + chunk_words]).strip()
        if piece:
            chunks.append(piece)
        if start + chunk_words >= len(words):
            break
    return chunks

def api_post(endpoint, api_key, payload):
    response = requests.post(
        "https://api.openai.com/v1/" + endpoint,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=120,
    )
    if not response.ok:
        try:
            detail = response.json().get("error", {}).get("message", response.text)
        except Exception:
            detail = response.text
        raise RuntimeError(f"OpenAI API ({response.status_code}): {detail}")
    return response.json()

def embed_texts(texts, api_key, model):
    vectors = []
    batch_size = 64
    for start in range(0, len(texts), batch_size):
        result = api_post("embeddings", api_key, {
            "model": model,
            "input": texts[start:start + batch_size]
        })
        vectors.extend([item["embedding"] for item in result["data"]])
    return vectors

def cosine(a, b):
    dot = sum(x*y for x, y in zip(a, b))
    na = sum(x*x for x in a) ** 0.5
    nb = sum(y*y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0

def build_index(documents, api_key, embedding_model):
    records = []
    for filename, content in documents:
        for number, chunk in enumerate(chunk_text(content), start=1):
            records.append({"source": filename, "chunk": number, "text": chunk})
    if not records:
        raise ValueError("Tidak ada teks yang dapat diindeks. Periksa PDF hasil scan; PDF harus memiliki teks yang bisa diekstrak.")
    vectors = embed_texts([r["text"] for r in records], api_key, embedding_model)
    for record, vector in zip(records, vectors):
        record["embedding"] = vector
    corpus = [tokenize(r["text"]) for r in records]
    bm25 = BM25Okapi(corpus)
    return {"records": records, "bm25": bm25}

def retrieve(question, index, api_key, embedding_model, top_k=10):
    records = index["records"]
    q_tokens = tokenize(question)
    bm25_scores = index["bm25"].get_scores(q_tokens)
    bm25_order = sorted(range(len(records)), key=lambda i: bm25_scores[i], reverse=True)[:top_k]
    q_vector = embed_texts([question], api_key, embedding_model)[0]
    dense_scores = [cosine(q_vector, r["embedding"]) for r in records]
    dense_order = sorted(range(len(records)), key=lambda i: dense_scores[i], reverse=True)[:top_k]

    # Reciprocal Rank Fusion combines lexical and semantic rankings.
    fused = {}
    for ranking in (bm25_order, dense_order):
        for rank, idx in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (60 + rank)
    ordered = sorted(fused, key=fused.get, reverse=True)[:top_k]
    return [records[i] for i in ordered]

def rerank(question, candidates, api_key, chat_model, keep=4):
    compact = [
        {"id": i, "source": item["source"], "chunk": item["chunk"], "text": item["text"][:1800]}
        for i, item in enumerate(candidates)
    ]
    prompt = (
        "Pilih dan urutkan potongan dokumen yang paling relevan untuk menjawab pertanyaan. "
        "Gunakan hanya isi potongan. Kembalikan JSON valid berupa {\"ids\":[nomor,...]} "
        f"dengan maksimal {keep} nomor, urut dari paling relevan.\n\n"
        f"PERTANYAAN: {question}\n\nKANDIDAT:\n{json.dumps(compact, ensure_ascii=False)}"
    )
    result = api_post("chat/completions", api_key, {
        "model": chat_model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "Kamu adalah mesin reranking dokumen. Balas hanya JSON."},
            {"role": "user", "content": prompt}
        ]
    })
    data = json.loads(result["choices"][0]["message"]["content"])
    ids = data.get("ids", [])
    selected = [candidates[i] for i in ids if isinstance(i, int) and 0 <= i < len(candidates)]
    return selected[:keep] if selected else candidates[:keep]

def answer_question(question, contexts, api_key, chat_model):
    context_text = "\n\n".join(
        f"[Sumber: {x['source']} | Chunk: {x['chunk']}]\n{x['text']}"
        for x in contexts
    )
    system = (
        "Kamu adalah Chatbot UNM yang membantu menjawab pertanyaan berdasarkan dokumen. "
        "Jawab dalam bahasa Indonesia. Gunakan hanya informasi pada KONTEKS. "
        "Jika informasi tidak tersedia atau tidak cukup, katakan bahwa informasi tersebut "
        "tidak ditemukan dalam dokumen yang tersedia. Jangan mengarang aturan, tanggal, biaya, "
        "atau prosedur. Cantumkan sumber nama dokumen dan nomor chunk pada bagian Sumber."
    )
    result = api_post("chat/completions", api_key, {
        "model": chat_model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": f"KONTEKS:\n{context_text}\n\nPERTANYAAN:\n{question}"}
        ]
    })
    return result["choices"][0]["message"]["content"]

with st.sidebar:
    st.header("⚙️ Pengaturan")
    api_key = st.text_input("OpenAI API Key", type="password", help="Kunci API dipakai untuk embeddings, reranking, dan jawaban.")
    embedding_model = st.text_input("Embedding model", value="text-embedding-3-small")
    chat_model = st.text_input("Chat model", value="gpt-4o-mini")
    st.divider()
    st.write("Dokumen lokal:", str(DOC_DIR))
    st.caption("Letakkan PDF/TXT di folder dokumen, atau unggah melalui panel utama.")

st.subheader("1. Masukkan dokumen")
uploaded = st.file_uploader(
    "Unggah dokumen resmi UNM (PDF/TXT). Kamu dapat memilih beberapa file sekaligus.",
    type=["pdf", "txt"],
    accept_multiple_files=True
)
documents = load_documents(uploaded)
st.write(f"Dokumen yang terbaca: **{len(documents)}**")
if documents:
    with st.expander("Lihat nama dokumen"):
        for name, content in documents:
            st.write(f"- {name} ({len(content.split())} kata)")

if st.button("🔎 Buat / Perbarui Index", type="primary", disabled=not bool(api_key) or not bool(documents)):
    with st.spinner("Membuat chunk dan embedding dokumen..."):
        try:
            st.session_state["rag_index"] = build_index(documents, api_key, embedding_model)
            st.session_state["index_model"] = embedding_model
            st.success(f"Index selesai: {len(st.session_state['rag_index']['records'])} chunk dari {len(documents)} dokumen.")
        except Exception as exc:
            st.error(str(exc))

st.divider()
st.subheader("2. Ajukan pertanyaan")
question = st.chat_input("Contoh: Apa persyaratan pendaftaran wisuda UNM?")
if question:
    if not api_key:
        st.error("Masukkan OpenAI API Key pada sidebar terlebih dahulu.")
    elif "rag_index" not in st.session_state:
        st.error("Buat index dokumen terlebih dahulu.")
    elif st.session_state.get("index_model") != embedding_model:
        st.error("Model embedding berubah. Buat ulang index terlebih dahulu.")
    else:
        st.chat_message("user").write(question)
        with st.spinner("Mencari konteks, melakukan reranking, dan menyusun jawaban..."):
            try:
                candidates = retrieve(question, st.session_state["rag_index"], api_key, embedding_model, top_k=10)
                selected = rerank(question, candidates, api_key, chat_model, keep=4)
                response = answer_question(question, selected, api_key, chat_model)
                st.chat_message("assistant").write(response)
                with st.expander("Lihat konteks yang ditemukan"):
                    for item in selected:
                        st.markdown(f"**{item['source']} — Chunk {item['chunk']}**")
                        st.write(item["text"])
                        st.divider()
            except Exception as exc:
                st.error(str(exc))

st.caption("Catatan: gunakan dokumen resmi dan mutakhir. Jawaban chatbot dibatasi pada konteks dokumen yang berhasil diekstrak.")
