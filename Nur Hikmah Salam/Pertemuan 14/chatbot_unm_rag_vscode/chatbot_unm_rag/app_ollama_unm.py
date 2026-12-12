import csv
import html as _html
import io
import json
import re
from pathlib import Path

import numpy as np
import requests
import streamlit as st
from pypdf import PdfReader
from rank_bm25 import BM25Okapi


# =========================================================
# KONFIGURASI
# =========================================================

OLLAMA_URL = "http://localhost:11434"
CHAT_MODEL = "qwen2.5:3b"
EMBED_MODEL = "nomic-embed-text"

APP_DIR = Path(__file__).parent
DOC_DIR = APP_DIR / "dokumen"
DOC_DIR.mkdir(exist_ok=True)

DEFAULT_EVAL_CASES = [
    {
        "id": "Q01",
        "question": "Apa visi Universitas Negeri Makassar?",
        "expected_sources": ["02"],
    },
    {
        "id": "Q02",
        "question": "Kapan IKIP Ujung Pandang berubah menjadi UNM, dan lewat keputusan apa?",
        "expected_sources": ["03"],
    },
    {
        "id": "Q03",
        "question": "Berapa denda keterlambatan pengembalian buku di perpustakaan UNM?",
        "expected_sources": ["15"],
    },
    {
        "id": "Q04",
        "question": "Bagaimana cara mendaftar anggota perpustakaan UNM, dan apakah berbayar?",
        "expected_sources": ["11"],
    },
    {
        "id": "Q05",
        "question": "Bebas pustaka gimana caranya?",
        "expected_sources": ["12"],
    },
    {
        "id": "Q06",
        "question": "Apakah perpustakaan UNM buka hari Sabtu?",
        "expected_sources": ["14"],
    },
    {
        "id": "Q07",
        "question": "Apa saja persyaratan yang dicantumkan untuk jalur SNBT UNM?",
        "expected_sources": ["08"],
    },
    {
        "id": "Q08",
        "question": "Apa perbedaan fokus visi Fakultas Ekonomi dan Bisnis dengan Fakultas Ilmu Keolahragaan?",
        "expected_sources": ["18", "19"],
    },
    {
        "id": "Q09",
        "question": "Kapan tanggal pengisian KRS semester genap 2026?",
        "expected_sources": ["04", "05"],
    },
    {
        "id": "Q10",
        "question": "Berapa biaya pendaftaran Seleksi Mandiri UNM?",
        "expected_sources": ["09"],
    },
]

st.set_page_config(
    page_title="Chatbot Akademik UNM",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# FUNGSI OLLAMA
# =========================================================

def ollama_post(endpoint, payload, timeout=300):
    try:
        response = requests.post(
            OLLAMA_URL + endpoint,
            json=payload,
            timeout=timeout
        )
        response.raise_for_status()
        return response.json()

    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            "Ollama belum berjalan. Silakan buka aplikasi Ollama."
        )

    except requests.exceptions.HTTPError:
        raise RuntimeError(
            f"Terjadi kesalahan Ollama: {response.text}"
        )


def embed(text):
    data = ollama_post(
        "/api/embeddings",
        {
            "model": EMBED_MODEL,
            "prompt": text
        },
        180
    )

    if "embedding" not in data:
        raise RuntimeError("Embedding tidak berhasil dibuat.")

    return data["embedding"]


def generate(messages, temperature=0.1):
    data = ollama_post(
        "/api/chat",
        {
            "model": CHAT_MODEL,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature
            }
        }
    )

    return data.get("message", {}).get("content", "").strip()


# =========================================================
# PEMBACAAN DOKUMEN
# =========================================================

def read_file(file):
    ext = Path(file.name).suffix.lower()

    if ext == ".pdf":
        reader = PdfReader(file)

        return "\n\n".join(
            f"[Halaman {i}]\n{page.extract_text() or ''}"
            for i, page in enumerate(reader.pages, 1)
        )

    raw = file.getvalue()

    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue

    return ""


def chunks_from(text, source, size=900, overlap=150):
    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text.replace("\x00", " ")
    ).strip()

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + size, len(text))
        part = text[start:end].strip()

        if len(part) >= 80:
            chunks.append({
                "text": part,
                "source": source
            })

        if end == len(text):
            break

        start = end - overlap

    return chunks


# =========================================================
# PEMBUATAN INDEX RAG
# =========================================================

def build_index(files, progress):
    docs = []

    for file in files:
        try:
            content = read_file(file)

            if content.strip():
                docs.extend(
                    chunks_from(content, file.name)
                )

        except Exception as error:
            st.warning(
                f"Gagal membaca {file.name}: {error}"
            )

    if not docs:
        raise RuntimeError(
            "Tidak ada teks yang berhasil dibaca dari dokumen."
        )

    vectors = []

    for i, doc in enumerate(docs):
        vectors.append(embed(doc["text"]))

        progress.progress(
            (i + 1) / len(docs),
            text=f"Membuat embedding {i+1}/{len(docs)}"
        )

    mat = np.array(vectors, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    norm_vectors = mat / norms

    tokens = [
        re.findall(r"\w+", doc["text"].lower())
        for doc in docs
    ]

    return {
        "docs": docs,
        "vectors": vectors,
        "norm_vectors": norm_vectors,
        "bm25": BM25Okapi(tokens)
    }


# =========================================================
# HYBRID RETRIEVAL
# =========================================================

def retrieve(question, index, top_k=8):
    tokens = re.findall(r"\w+", question.lower())

    lexical = index["bm25"].get_scores(tokens)

    lexical_order = sorted(
        range(len(lexical)),
        key=lambda i: lexical[i],
        reverse=True
    )

    q_vec = np.array(embed(question), dtype=np.float32)
    q_norm = np.linalg.norm(q_vec)

    if q_norm > 0:
        if "norm_vectors" in index:
            dense = index["norm_vectors"] @ (q_vec / q_norm)
        else:
            mat = np.array(index["vectors"], dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1)
            norms[norms == 0] = 1.0
            dense = (mat @ (q_vec / q_norm)) / norms
    else:
        dense = np.zeros(len(index["docs"]), dtype=np.float32)

    dense_order = sorted(
        range(len(dense)),
        key=lambda i: float(dense[i]),
        reverse=True
    )

    # Reciprocal Rank Fusion
    scores = {}

    for order in (lexical_order, dense_order):
        for rank, position in enumerate(order, 1):
            scores[position] = (
                scores.get(position, 0.0)
                + 1.0 / (60.0 + rank)
            )

    selected = sorted(
        scores,
        key=scores.get,
        reverse=True
    )[:max(12, top_k * 2)]

    return [
        {
            **index["docs"][i],
            "score": scores[i]
        }
        for i in selected
    ]


# =========================================================
# RERANKING
# =========================================================

def rerank(question, candidates, top_k=4):
    if len(candidates) <= top_k:
        return candidates

    blocks = []

    for i, doc in enumerate(candidates):
        blocks.append(
            f"[{i}] Sumber: {doc['source']}\n"
            f"Isi: {doc['text'][:700]}"
        )

    prompt = (
        "Pilih indeks dokumen yang paling relevan "
        "untuk menjawab pertanyaan.\n"
        f"Kembalikan hanya array JSON maksimal {top_k} indeks.\n"
        "Contoh: [2,0,3]\n\n"
        f"PERTANYAAN: {question}\n\n"
        + "\n\n".join(blocks)
    )

    try:
        result = generate(
            [
                {
                    "role": "system",
                    "content": (
                        "Kamu adalah pemeringkat dokumen. "
                        "Jawab hanya dengan JSON."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            0
        )

        match = re.search(r"\[[\s\S]*?\]", result)

        if match:
            ids = json.loads(match.group())

            selected = [
                candidates[i]
                for i in ids
                if isinstance(i, int)
                and 0 <= i < len(candidates)
            ]

            if selected:
                return selected[:top_k]

    except Exception:
        pass

    return candidates[:top_k]


# =========================================================
# GENERASI JAWABAN
# =========================================================

def answer(question, context_docs):
    context = "\n\n".join(
        f"[Sumber: {doc['source']}]\n{doc['text']}"
        for doc in context_docs
    )

    return generate(
        [
            {
                "role": "system",
                "content": (
                    "Kamu adalah Chatbot Akademik "
                    "Universitas Negeri Makassar (UNM). "
                    "Jawab menggunakan bahasa Indonesia yang "
                    "jelas, sopan, dan mudah dipahami. "
                    "Gunakan HANYA informasi dari konteks dokumen. "
                    "Jangan mengarang fakta, nama, tanggal, atau angka. "
                    "Jika informasi tidak tersedia, katakan: "
                    "'Informasi tersebut tidak ditemukan "
                    "dalam dokumen yang tersedia.' "
                    "Sebutkan nama dokumen sumber."
                )
            },
            {
                "role": "user",
                "content": (
                    f"KONTEKS DOKUMEN:\n{context}\n\n"
                    f"PERTANYAAN:\n{question}\n\n"
                    "Berikan jawaban berdasarkan konteks."
                )
            }
        ],
        0.1
    )


# =========================================================
# EVALUASI BATCH (10 PERTANYAAN)
# =========================================================

def _extract_doc_code(source_name):
    stem = Path(str(source_name)).stem.strip()
    match_d = re.match(r"^(D\d+)\b", stem, flags=re.IGNORECASE)
    if match_d:
        return match_d.group(1).upper()
    match_num = re.match(r"^(\d{1,3})(?:[_\-\s]|$)", stem)
    if match_num:
        return f"{int(match_num.group(1)):02d}"
    return stem


def evaluate_single_case(case, index, top_k_eval=3):
    q_id = case.get("id", "").strip() or "Q"
    question = case.get("question", "").strip()
    expected_raw = case.get("expected_sources", [])
    expected_norm = {
        _extract_doc_code(s).lower()
        for s in expected_raw
        if str(s).strip()
    }

    candidates = retrieve(question, index)
    reranked = rerank(question, candidates, top_k=max(top_k_eval, 4))
    top_docs = reranked[:top_k_eval]

    found_labels = []
    found_norm = []
    for d in top_docs:
        code = _extract_doc_code(d["source"])
        found_labels.append(code)
        found_norm.append(code.lower())

    if expected_norm:
        relevant_in_top = sum(1 for item in found_norm if item in expected_norm)
        precision = relevant_in_top / len(top_docs) if top_docs else 0.0
        matched_expected = len(set(found_norm) & expected_norm)
        recall = matched_expected / len(expected_norm)
    else:
        precision = None
        recall = None

    if precision is None or recall is None:
        status = "Perlu acuan"
    elif precision >= 0.67 and recall >= 0.67:
        status = "Cukup baik"
    else:
        status = "Perlu diperiksa"

    row = {
        "ID": q_id,
        "Pertanyaan": question,
        "Dokumen ditemukan": ", ".join(found_labels),
        "Dokumen acuan": ", ".join(_extract_doc_code(s) for s in expected_raw) if expected_raw else "-",
        "Context Precision": f"{precision * 100:.0f}%" if precision is not None else "-",
        "Context Recall": f"{recall * 100:.0f}%" if recall is not None else "-",
        "precision_val": precision,
        "recall_val": recall,
        "Status": status,
    }

    detail = {
        "id": q_id,
        "question": question,
        "top_docs": top_docs,
    }

    return row, detail


# =========================================================
# SESSION STATE
# =========================================================

if "rag_index" not in st.session_state:
    st.session_state.rag_index = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "document_names" not in st.session_state:
    st.session_state.document_names = []

if "eval_cases" not in st.session_state:
    st.session_state.eval_cases = [
        dict(c, expected_sources=list(c["expected_sources"]))
        for c in DEFAULT_EVAL_CASES
    ]

if "eval_batch_result" not in st.session_state:
    st.session_state.eval_batch_result = None


# =========================================================
# TAMPILAN (CSS) — hanya mengubah gaya visual, bukan logika
# =========================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"], .stMarkdown, .stTextInput, .stButton {
        font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
    }

    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1180px; }
    #MainMenu, footer { visibility: hidden; }

    /* ---------- Sidebar ---------- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f8faff 0%, #eef2ff 100%);
        border-right: 1px solid #e0e7ff;
    }
    .brand {
        display: flex; align-items: center; gap: .75rem;
        padding: .4rem .2rem 0 .2rem;
    }
    .brand .logo {
        width: 46px; height: 46px; border-radius: 14px;
        background: linear-gradient(135deg, #f59e0b, #ea580c);
        display: flex; align-items: center; justify-content: center;
        font-size: 1.5rem; box-shadow: 0 6px 16px rgba(234,88,12,.35);
    }
    .brand .name { font-weight: 800; font-size: 1.25rem; color: #1e3a8a; line-height: 1.1; }
    .brand .sub  { font-size: .72rem; color: #6b7280; line-height: 1.3; }

    section[data-testid="stSidebar"] .stRadio > label { display: none; }
    section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] { gap: .3rem; }
    section[data-testid="stSidebar"] .stRadio label[data-baseweb="radio"] {
        background: transparent; border-radius: 12px; padding: .55rem .8rem;
        transition: all .15s ease; width: 100%; border: 1px solid transparent;
    }
    section[data-testid="stSidebar"] .stRadio label[data-baseweb="radio"]:hover {
        background: #e0e7ff;
    }
    section[data-testid="stSidebar"] .stRadio label[data-baseweb="radio"]:has(input:checked) {
        background: linear-gradient(135deg, #1e3a8a, #4338ca);
        box-shadow: 0 6px 14px rgba(67,56,202,.30);
    }
    section[data-testid="stSidebar"] .stRadio label[data-baseweb="radio"]:has(input:checked) * {
        color: #ffffff !important; font-weight: 600;
    }
    .side-title {
        font-size: .72rem; letter-spacing: .08em; font-weight: 700;
        color: #6366f1; text-transform: uppercase; margin: .8rem 0 .3rem 0;
    }
    .status-pill {
        display: inline-block; padding: .35rem .8rem; border-radius: 999px;
        font-size: .8rem; font-weight: 600; margin-top: .2rem;
    }
    .status-ok   { background: #dcfce7; color: #166534; }
    .status-warn { background: #fef3c7; color: #92400e; }

    /* ---------- Hero & header halaman ---------- */
    .hero {
        background: linear-gradient(135deg, #1e3a8a 0%, #3730a3 55%, #6d28d9 100%);
        border-radius: 22px; padding: 2.3rem 2.6rem; color: #ffffff;
        box-shadow: 0 18px 40px rgba(55,48,163,.28); position: relative; overflow: hidden;
        margin-bottom: 1.6rem;
    }
    .hero::after {
        content: ""; position: absolute; right: -60px; top: -60px; width: 240px; height: 240px;
        border-radius: 50%; background: radial-gradient(circle, rgba(245,158,11,.55), transparent 70%);
    }
    .hero .badge {
        display: inline-block; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.28);
        padding: .25rem .8rem; border-radius: 999px; font-size: .78rem; font-weight: 600;
        margin-bottom: .9rem; color: #ffffff;
    }
    .hero h1 { color: #ffffff; font-size: 2.3rem; font-weight: 800; margin: 0 0 .5rem 0; padding: 0; }
    .hero p  { color: rgba(255,255,255,.90); font-size: 1rem; margin: 0; max-width: 760px; line-height: 1.6; }

    .page-head {
        background: linear-gradient(135deg, #1e3a8a 0%, #4338ca 100%);
        border-radius: 18px; padding: 1.4rem 1.8rem; margin-bottom: 1.3rem;
        box-shadow: 0 10px 26px rgba(67,56,202,.22);
    }
    .page-head h2 { color: #ffffff; margin: 0; font-size: 1.6rem; font-weight: 800; padding: 0; }
    .page-head p  { color: rgba(255,255,255,.88); margin: .35rem 0 0 0; font-size: .95rem; }

    /* ---------- Kartu statistik & fitur ---------- */
    .stat-card {
        background: #ffffff; border: 1px solid #e5e7eb; border-radius: 18px;
        padding: 1.2rem 1.4rem; box-shadow: 0 4px 14px rgba(17,24,39,.06);
        border-left: 5px solid #6366f1;
    }
    .stat-card.a2 { border-left-color: #f59e0b; }
    .stat-card.a3 { border-left-color: #10b981; }
    .stat-card .label { color: #6b7280; font-size: .85rem; font-weight: 600; }
    .stat-card .value { color: #1e3a8a; font-size: 2.3rem; font-weight: 800; line-height: 1.2; }

    .feature-card {
        background: #ffffff; border: 1px solid #e5e7eb; border-radius: 18px;
        padding: 1.3rem 1.4rem; box-shadow: 0 4px 14px rgba(17,24,39,.05);
        margin-bottom: .6rem;
    }
    .feature-card .icon {
        width: 46px; height: 46px; border-radius: 14px; display: flex; align-items: center;
        justify-content: center; font-size: 1.4rem; margin-bottom: .7rem;
        background: linear-gradient(135deg, #e0e7ff, #ede9fe);
    }
    .feature-card h4 { color: #1e3a8a; margin: 0 0 .35rem 0; font-size: 1.1rem; font-weight: 700; }
    .feature-card p  { color: #4b5563; margin: 0; font-size: .92rem; line-height: 1.55; }

    .section-title { color: #1e3a8a; font-weight: 800; font-size: 1.35rem; margin: 1.6rem 0 .8rem 0; }

    /* ---------- Chat ---------- */
    div[data-testid="stChatMessage"] {
        border-radius: 18px; padding: 1rem 1.2rem; margin-bottom: .8rem;
        border: 1px solid #e5e7eb; box-shadow: 0 3px 10px rgba(17,24,39,.04);
    }
    div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background: #eef2ff; border-color: #c7d2fe;
    }
    div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
        background: #ffffff;
    }
    div[data-testid="stChatInput"] { border-radius: 16px; }
    .chip {
        display: inline-block; background: #fff7ed; color: #9a3412; border: 1px solid #fed7aa;
        border-radius: 999px; padding: .15rem .7rem; font-size: .78rem; font-weight: 600; margin: 0 .3rem .3rem 0;
    }
    .hint-box {
        background: #f8fafc; border: 1px dashed #c7d2fe; border-radius: 16px;
        padding: 1rem 1.2rem; color: #475569; font-size: .92rem;
    }

    /* ---------- Tombol, expander, lainnya ---------- */
    .stButton > button {
        border-radius: 12px; font-weight: 600; padding: .55rem 1.1rem;
        border: 1px solid #c7d2fe; transition: all .15s ease;
    }
    .stButton > button:hover { transform: translateY(-1px); box-shadow: 0 6px 14px rgba(67,56,202,.18); }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #1e3a8a, #4338ca); border: none; color: #ffffff;
    }
    div[data-testid="stExpander"] { border-radius: 14px; border: 1px solid #e5e7eb; }
    div[data-testid="stFileUploader"] section { border-radius: 16px; border: 2px dashed #a5b4fc; background: #f8faff; }
    div[data-testid="stMetric"] {
        background: #ffffff; border: 1px solid #e5e7eb; border-radius: 16px; padding: .9rem 1.1rem;
        box-shadow: 0 3px 10px rgba(17,24,39,.05);
    }
    div[data-testid="stMetricValue"] { color: #1e3a8a; font-weight: 800; }
    hr { margin: 1.2rem 0; }
    </style>
    """,
    unsafe_allow_html=True
)


def page_head(icon, title, subtitle):
    st.markdown(
        f"""
        <div class="page-head">
            <h2>{icon} {_html.escape(title)}</h2>
            <p>{_html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def stat_card(label, value, style=""):
    return (
        f'<div class="stat-card {style}">'
        f'<div class="label">{_html.escape(label)}</div>'
        f'<div class="value">{value}</div></div>'
    )


def feature_card(icon, title, text):
    return (
        '<div class="feature-card">'
        f'<div class="icon">{icon}</div>'
        f'<h4>{_html.escape(title)}</h4>'
        f'<p>{_html.escape(text)}</p></div>'
    )


def go_to(page):
    """Dipanggil tombol di Dashboard untuk berpindah menu."""
    st.session_state["menu"] = page


# =========================================================
# SIDEBAR DAN NAVIGASI
# =========================================================

with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="logo">🎓</div>
            <div>
                <div class="name">UNM RAG</div>
                <div class="sub">Sistem Chatbot Akademik<br>Universitas Negeri Makassar</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    menu = st.radio(
        "MENU UTAMA",
        [
            "🏠 Dashboard",
            "💬 Chatbot UNM",
            "📚 Koleksi Dokumen",
            "📊 Evaluasi",
            "ℹ️ Tentang Sistem"
        ],
        label_visibility="visible",
        key="menu"
    )

    st.divider()

    st.markdown('<div class="side-title">⚙️ Konfigurasi Model</div>', unsafe_allow_html=True)

    st.write("**Model Chatbot**")
    st.code(CHAT_MODEL)

    st.write("**Model Embedding**")
    st.code(EMBED_MODEL)

    st.write("**Server Ollama**")
    st.code(OLLAMA_URL)

    if st.button("🔄 Periksa Koneksi Ollama"):
        try:
            embed("Tes koneksi.")
            st.success("Ollama berhasil terhubung.")
        except Exception as error:
            st.error(str(error))

    st.divider()

    if st.session_state.rag_index:
        st.markdown('<span class="status-pill status-ok">● Index dokumen aktif</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-pill status-warn">● Index belum tersedia</span>', unsafe_allow_html=True)

    st.caption("Chatbot Akademik UNM | 2026")


# =========================================================
# DASHBOARD
# =========================================================

if menu == "🏠 Dashboard":

    st.markdown(
        """
        <div class="hero">
            <span class="badge">Retrieval-Augmented Generation • Hybrid Search • Rerank</span>
            <h1>🎓 Dashboard Chatbot Akademik UNM</h1>
            <p>Selamat datang di <b>Chatbot Akademik Universitas Negeri Makassar</b>.
            Sistem ini merupakan aplikasi pencarian informasi akademik berbasis
            Retrieval-Augmented Generation (RAG) yang menggunakan dokumen sebagai
            sumber pengetahuan.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    total_docs = len(st.session_state.document_names)

    total_chunks = (
        len(st.session_state.rag_index["docs"])
        if st.session_state.rag_index else 0
    )

    total_questions = len(st.session_state.chat_history)

    col1, col2, col3 = st.columns(3)

    col1.markdown(stat_card("📄 Dokumen Diunggah", total_docs), unsafe_allow_html=True)
    col2.markdown(stat_card("🧩 Potongan Teks", total_chunks, "a2"), unsafe_allow_html=True)
    col3.markdown(stat_card("💬 Pertanyaan", total_questions, "a3"), unsafe_allow_html=True)

    st.markdown('<div class="section-title">🚀 Fitur Utama</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            feature_card(
                "💬", "Chatbot Akademik",
                "Ajukan pertanyaan mengenai informasi akademik "
                "Universitas Negeri Makassar berdasarkan dokumen."
            ),
            unsafe_allow_html=True
        )
        st.button(
            "Buka Chatbot ➜", key="go_chat",
            on_click=go_to, args=("💬 Chatbot UNM",)
        )

        st.markdown(
            feature_card(
                "📚", "Manajemen Dokumen",
                "Unggah dokumen PDF, TXT, atau Markdown "
                "sebagai sumber pengetahuan chatbot."
            ),
            unsafe_allow_html=True
        )
        st.button(
            "Buka Koleksi Dokumen ➜", key="go_docs",
            on_click=go_to, args=("📚 Koleksi Dokumen",)
        )

    with col2:
        st.markdown(
            feature_card(
                "🔎", "Pencarian Hybrid",
                "Menggabungkan pencarian BM25 dan embedding "
                "untuk menemukan informasi relevan."
            ),
            unsafe_allow_html=True
        )
        st.button(
            "Pelajari Cara Kerja ➜", key="go_about",
            on_click=go_to, args=("ℹ️ Tentang Sistem",)
        )

        st.markdown(
            feature_card(
                "📊", "Evaluasi",
                "Uji kemampuan chatbot dalam menjawab "
                "pertanyaan berdasarkan dokumen."
            ),
            unsafe_allow_html=True
        )
        st.button(
            "Buka Evaluasi ➜", key="go_eval",
            on_click=go_to, args=("📊 Evaluasi",)
        )

    st.write("")

    st.info(
        "Untuk memulai, buka menu Koleksi Dokumen, "
        "unggah dokumen, lalu klik Buat / Perbarui Index."
    )


# =========================================================
# KOLEKSI DOKUMEN
# =========================================================

elif menu == "📚 Koleksi Dokumen":

    page_head(
        "📚", "Koleksi Dokumen Akademik",
        "Unggah dokumen yang akan digunakan sebagai basis pengetahuan chatbot."
    )

    uploaded_files = st.file_uploader(
        "Pilih dokumen PDF, TXT, atau MD",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True
    )

    if uploaded_files:
        st.write("### Dokumen yang dipilih")

        for file in uploaded_files:
            st.write(
                f"📄 {file.name} — "
                f"{file.size / 1024:.2f} KB"
            )

    if st.button(
        "🔍 Buat / Perbarui Index",
        type="primary",
        disabled=not uploaded_files
    ):
        try:
            with st.spinner("Memproses dokumen..."):
                embed("Tes koneksi model embedding.")

                progress = st.progress(0)

                new_index = build_index(
                    uploaded_files,
                    progress
                )

                st.session_state.rag_index = new_index

                st.session_state.document_names = [
                    file.name for file in uploaded_files
                ]

                st.session_state.chat_history = []
                st.session_state.eval_batch_result = None

                progress.empty()

            st.success(
                f"Berhasil! "
                f"{len(new_index['docs'])} potongan teks "
                "telah diindeks."
            )

        except Exception as error:
            st.error(str(error))

    st.divider()

    st.subheader("Status Index")

    if st.session_state.rag_index:
        st.success("Index berhasil dibuat dan siap digunakan.")

        st.metric(
            "Total Potongan Teks",
            len(st.session_state.rag_index["docs"])
        )

        for name in st.session_state.document_names:
            st.write(f"📄 {name}")

        if st.button("🗑️ Hapus Index"):
            st.session_state.rag_index = None
            st.session_state.document_names = []
            st.session_state.chat_history = []
            st.session_state.eval_batch_result = None

            st.rerun()

    else:
        st.info(
            "Belum ada dokumen yang diindeks. "
            "Silakan unggah dokumen terlebih dahulu."
        )


# =========================================================
# CHATBOT
# =========================================================

elif menu == "💬 Chatbot UNM":

    page_head(
        "💬", "Chatbot Akademik UNM",
        "Tanyakan informasi akademik berdasarkan dokumen yang telah diunggah."
    )

    if not st.session_state.rag_index:
        st.warning(
            "Index belum tersedia. Silakan unggah dan "
            "indeks dokumen melalui menu Koleksi Dokumen."
        )

    else:
        st.success(
            f"Chatbot siap digunakan. "
            f"{len(st.session_state.rag_index['docs'])} "
            "potongan teks tersedia."
        )

        if not st.session_state.chat_history:
            st.markdown(
                '<div class="hint-box">👋 Belum ada percakapan. '
                'Ketik pertanyaan pada kolom di bagian bawah halaman, '
                'misalnya tentang prosedur, syarat, atau jadwal akademik '
                'yang ada pada dokumen.</div>',
                unsafe_allow_html=True
            )

        for item in st.session_state.chat_history:
            with st.chat_message("user"):
                st.write(item["question"])

            with st.chat_message("assistant"):
                st.write(item["answer"])

                chips = "".join(
                    f'<span class="chip">📄 {_html.escape(src)}</span>'
                    for src in dict.fromkeys(d["source"] for d in item["sources"])
                )
                st.markdown(chips, unsafe_allow_html=True)

                with st.expander("📖 Lihat sumber jawaban"):
                    for doc in item["sources"]:
                        st.markdown(f"**{doc['source']}**")
                        st.write(doc["text"])

        question = st.chat_input(
            "Tuliskan pertanyaan tentang UNM..."
        )

        if question:
            try:
                with st.spinner(
                    "Mencari informasi dan menyusun jawaban..."
                ):
                    candidates = retrieve(
                        question,
                        st.session_state.rag_index
                    )

                    selected = rerank(
                        question,
                        candidates,
                        4
                    )

                    result = answer(question, selected)

                st.session_state.chat_history.append({
                    "question": question,
                    "answer": result,
                    "sources": selected
                })

                st.rerun()

            except Exception as error:
                st.error(str(error))

        if st.button("🧹 Bersihkan Riwayat Percakapan"):
            st.session_state.chat_history = []
            st.rerun()


# =========================================================
# EVALUASI
# =========================================================

elif menu == "📊 Evaluasi":

    page_head(
        "📊", "Evaluasi Chatbot",
        "Jalankan 10 pertanyaan uji, periksa dokumen yang diambil, lalu ekspor hasil evaluasi retrieval."
    )

    if not st.session_state.rag_index:
        st.warning(
            "Silakan buat index dokumen terlebih dahulu."
        )

    else:
        top_col1, top_col2 = st.columns([3, 1])

        with top_col1:
            st.subheader("Evaluasi Batch (10 Pertanyaan)")
            st.caption(
                "Daftar 10 pertanyaan uji dan dokumen acuan sudah dimuat otomatis. "
                "Klik Jalankan 10 pertanyaan untuk menghitung Context Precision dan Context Recall."
            )

        with top_col2:
            st.write("")
            run_batch = st.button(
                "▶ Jalankan 10 pertanyaan",
                type="primary",
                use_container_width=True
            )

        with st.expander("📝 Atur 10 Pertanyaan & Dokumen Acuan (Opsional)"):
            uploaded_eval_json = st.file_uploader(
                "Muat daftar pertanyaan & acuan dari file JSON (opsional)",
                type=["json"],
                key="eval_json_uploader"
            )
            if uploaded_eval_json is not None:
                try:
                    loaded = json.loads(uploaded_eval_json.getvalue().decode("utf-8"))
                    if isinstance(loaded, list) and loaded:
                        normalized = []
                        for idx, item in enumerate(loaded[:10], 1):
                            q_text = str(item.get("question", "")).strip()
                            if not q_text:
                                continue
                            exp = item.get("expected_sources", [])
                            if isinstance(exp, str):
                                exp = [x.strip() for x in exp.split(",") if x.strip()]
                            normalized.append({
                                "id": str(item.get("id", f"Q{idx:02d}")).strip(),
                                "question": q_text,
                                "expected_sources": exp,
                            })
                        if normalized:
                            st.session_state.eval_cases = normalized
                            st.success(f"Memuat {len(normalized)} pertanyaan uji dari JSON.")
                except Exception as err:
                    st.error(f"Gagal membaca JSON: {err}")

            edited_cases = []
            for idx, case in enumerate(st.session_state.eval_cases[:10]):
                c1, c2, c3 = st.columns([1, 4, 2])
                q_id = c1.text_input("ID", value=case.get("id", f"Q{idx+1:02d}"), key=f"ev_id_{idx}")
                q_str = c2.text_input("Pertanyaan", value=case.get("question", ""), key=f"ev_q_{idx}")
                exp_str = c3.text_input(
                    "Acuan (pisah koma)",
                    value=", ".join(case.get("expected_sources", [])),
                    placeholder="02 atau 18, 19",
                    key=f"ev_exp_{idx}"
                )
                edited_cases.append({
                    "id": q_id.strip() or f"Q{idx+1:02d}",
                    "question": q_str.strip(),
                    "expected_sources": [x.strip() for x in exp_str.split(",") if x.strip()]
                })
            st.session_state.eval_cases = edited_cases

        if run_batch:
            try:
                cases_to_run = [c for c in st.session_state.eval_cases[:10] if c["question"]]
                prog = st.progress(0)
                partial_rows = []
                partial_details = []

                total_c = max(1, len(cases_to_run))
                for i, c in enumerate(cases_to_run):
                    row, detail = evaluate_single_case(c, st.session_state.rag_index, top_k_eval=3)
                    partial_rows.append(row)
                    partial_details.append(detail)
                    prog.progress((i + 1) / total_c, text=f"Menguji {c['id']} ({i+1}/{total_c})...")

                prog.empty()

                valid_p = [r["precision_val"] for r in partial_rows if r["precision_val"] is not None]
                valid_r = [r["recall_val"] for r in partial_rows if r["recall_val"] is not None]

                st.session_state.eval_batch_result = {
                    "summary": {
                        "avg_precision": (sum(valid_p) / len(valid_p)) if valid_p else None,
                        "avg_recall": (sum(valid_r) / len(valid_r)) if valid_r else None,
                        "tested_count": len(partial_rows),
                        "total_cases": len(cases_to_run),
                    },
                    "rows": partial_rows,
                    "details": partial_details,
                }
            except Exception as error:
                st.error(str(error))

        if st.session_state.eval_batch_result:
            batch = st.session_state.eval_batch_result
            summary = batch["summary"]
            rows = batch["rows"]

            m1, m2, m3 = st.columns(3)
            m1.metric(
                "Context Precision rata-rata",
                f"{summary['avg_precision'] * 100:.1f}%" if summary["avg_precision"] is not None else "-",
                help="Proporsi konteks relevan di Top-3"
            )
            m2.metric(
                "Context Recall rata-rata",
                f"{summary['avg_recall'] * 100:.1f}%" if summary["avg_recall"] is not None else "-",
                help="Cakupan dokumen acuan yang ditemukan"
            )
            m3.metric(
                "Pertanyaan diuji",
                f"{summary['tested_count']} / {summary['total_cases']}",
                help="Hasil retrieval terakhir"
            )

            res_head_l, res_head_r = st.columns([3, 1])
            with res_head_l:
                st.markdown("### Hasil pengujian retrieval")
                st.caption("Bandingkan dokumen Top-3 dengan dokumen acuan.")
            with res_head_r:
                csv_buf = io.StringIO()
                writer = csv.writer(csv_buf)
                writer.writerow([
                    "ID", "Pertanyaan", "Dokumen ditemukan",
                    "Dokumen acuan", "Context Precision", "Context Recall", "Status"
                ])
                for r in rows:
                    writer.writerow([
                        r["ID"], r["Pertanyaan"], r["Dokumen ditemukan"],
                        r["Dokumen acuan"], r["Context Precision"], r["Context Recall"], r["Status"]
                    ])

                st.download_button(
                    label="⬇ Ekspor CSV",
                    data=csv_buf.getvalue().encode("utf-8-sig"),
                    file_name="evaluasi_retrieval_unm.csv",
                    mime="text/csv",
                    use_container_width=True
                )

            display_rows = [
                {
                    "ID": r["ID"],
                    "Pertanyaan": r["Pertanyaan"],
                    "Dokumen ditemukan": r["Dokumen ditemukan"],
                    "Dokumen acuan": r["Dokumen acuan"],
                    "Context Precision": r["Context Precision"],
                    "Context Recall": r["Context Recall"],
                    "Status": r["Status"],
                }
                for r in rows
            ]
            st.dataframe(display_rows, use_container_width=True, hide_index=True)

            with st.expander("🔍 Detail Chunk yang Diambil per Pertanyaan"):
                for item in batch["details"]:
                    st.markdown(f"**{item['id']} — {item['question']}**")
                    for rank_idx, doc in enumerate(item["top_docs"], 1):
                        st.caption(f"Rank #{rank_idx} | Sumber: {doc['source']} | RRF: {doc.get('score', 0.0):.5f}")
                        st.write(doc["text"][:400] + ("..." if len(doc["text"]) > 400 else ""))
                    st.divider()

        st.divider()

        st.subheader("Uji Pertanyaan Manual")

        test_question = st.text_input(
            "Masukkan pertanyaan pengujian",
            placeholder="Contoh: Apa visi Universitas Negeri Makassar?"
        )

        if st.button(
            "Jalankan Pengujian",
            type="primary",
            disabled=not test_question.strip()
        ):
            try:
                with st.spinner("Melakukan pengujian..."):
                    candidates = retrieve(
                        test_question,
                        st.session_state.rag_index
                    )

                    selected = rerank(
                        test_question,
                        candidates,
                        4
                    )

                    result = answer(
                        test_question,
                        selected
                    )

                st.subheader("Hasil Jawaban")
                st.write(result)

                st.subheader("Dokumen yang Ditemukan")

                for i, doc in enumerate(selected, 1):
                    with st.expander(
                        f"{i}. {doc['source']}"
                    ):
                        st.write(doc["text"])
                        st.caption(
                            f"Skor RRF: {doc['score']:.5f}"
                        )

            except Exception as error:
                st.error(str(error))

        st.divider()

        st.subheader("Statistik Penggunaan")

        col1, col2 = st.columns(2)

        col1.metric(
            "Jumlah Pertanyaan Chat",
            len(st.session_state.chat_history)
        )

        col2.metric(
            "Jumlah Potongan Dokumen",
            len(st.session_state.rag_index["docs"])
        )

        st.caption(
            "Evaluasi ini merupakan pengujian manual, "
            "bukan pengukuran akurasi otomatis."
        )


# =========================================================
# TENTANG SISTEM
# =========================================================

elif menu == "ℹ️ Tentang Sistem":

    page_head(
        "ℹ️", "Tentang Chatbot Akademik UNM",
        "Chatbot Akademik Universitas Negeri Makassar berbasis Retrieval-Augmented Generation (RAG)."
    )

    st.markdown(
        """
        ### 🎓 Chatbot Akademik Universitas Negeri Makassar

        Aplikasi ini dikembangkan sebagai sistem pencarian
        dan penyedia informasi akademik berbasis dokumen.

        ### Teknologi yang digunakan

        | Teknologi | Fungsi |
        |---|---|
        | Python | Bahasa pemrograman |
        | Streamlit | Antarmuka aplikasi |
        | Ollama | Menjalankan model AI lokal |
        | Qwen 2.5 3B | Model bahasa untuk jawaban |
        | Nomic Embed Text | Membuat embedding |
        | BM25 | Pencarian berdasarkan kata kunci |
        | Vector Search | Pencarian berdasarkan kemiripan semantik |
        | RRF | Menggabungkan hasil pencarian |
        | Reranking | Memilih dokumen paling relevan |
        | PyPDF | Membaca dokumen PDF |

        ### Alur kerja sistem

1. Pengguna mengunggah dokumen.
2. Sistem membaca dan memecah dokumen menjadi beberapa bagian.
3. Sistem membuat embedding.
4. Sistem melakukan pencarian hybrid.
5. Sistem melakukan reranking.
6. Model AI menyusun jawaban berdasarkan konteks dokumen.

        ### Keunggulan

- Menggunakan model AI lokal.
- Tidak memerlukan OpenAI API Key.
- Dokumen menjadi sumber pengetahuan chatbot.
- Menggabungkan pencarian kata kunci dan semantik.
- Mendukung dokumen PDF, TXT, dan Markdown.

        ---
        **Chatbot Akademik Universitas Negeri Makassar**

        Sistem berbasis Retrieval-Augmented Generation (RAG).
        """
    )

st.divider()

st.caption(
    "Chatbot Akademik UNM | Local RAG System | "
    "Python + Streamlit + Ollama"
)