import os
import re
import time

import streamlit as st

from rag_engine import UNMRAG

st.set_page_config(
    page_title="Chatbot RAG UNM Mini",
    page_icon=":material/school:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────
# API key: ambil dari environment, atau dari .streamlit/secrets.toml bila ada.
# Backend UNMRAG tidak diubah; kita hanya memastikan variabel environment terisi.
# ──────────────────────────────────────────────────────────────────────────
for _key in ("GEMINI_API_KEY",):
    if not os.environ.get(_key):
        try:
            if _key in st.secrets:
                os.environ[_key] = str(st.secrets[_key])
        except Exception:
            pass  # tidak ada secrets.toml: biarkan backend melaporkan sendiri

# ──────────────────────────────────────────────────────────────────────────
# State
# ──────────────────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "theme" not in st.session_state:
    st.session_state.theme = "light"


def set_theme(name: str):
    st.session_state.theme = name


def set_pending(text: str):
    st.session_state.pending = text


def clear_chat():
    st.session_state.messages = []
    st.session_state.pop("pending", None)


theme = st.session_state.theme

# ──────────────────────────────────────────────────────────────────────────
# Design tokens — aksen identik di kedua tema, hanya permukaan yang berubah
# ──────────────────────────────────────────────────────────────────────────
ACCENTS = {
    "a1": "#C2A36B",  # kuningan
    "a2": "#8FA58F",  # sage
    "a3": "#8C9BC2",  # slate
    "on-accent": "#17161A",
}

THEMES = {
    "light": {  # bone
        "bg1": "#E7E0D1",
        "bg2": "#EFEADF",
        "orb1": "rgba(140,155,194,0.42)",
        "orb2": "rgba(143,165,143,0.40)",
        "orb3": "rgba(194,163,107,0.40)",
        "side": "rgba(244,239,227,0.55)",
        "glass": "rgba(251,248,240,0.58)",
        "glass-strong": "rgba(253,251,246,0.80)",
        "border": "rgba(255,255,255,0.75)",
        "edge": "rgba(110,92,62,0.14)",
        "text": "#2B2822",
        "sub": "#716A5C",
        "shadow": "0 10px 34px rgba(88,70,40,0.14)",
        "shadow-lift": "0 18px 48px rgba(88,70,40,0.22)",
        "hl": "rgba(255,255,255,0.85)",
        "code": "rgba(120,100,70,0.08)",
        "scheme": "light",
    },
    "dark": {  # hitam keabu-abuan
        "bg1": "#0F0F11",
        "bg2": "#1A1A1D",
        "orb1": "rgba(140,155,194,0.22)",
        "orb2": "rgba(143,165,143,0.18)",
        "orb3": "rgba(194,163,107,0.18)",
        "side": "rgba(26,26,29,0.58)",
        "glass": "rgba(54,54,60,0.46)",
        "glass-strong": "rgba(66,66,73,0.62)",
        "border": "rgba(255,255,255,0.12)",
        "edge": "rgba(255,255,255,0.06)",
        "text": "#ECE9E3",
        "sub": "#A09C94",
        "shadow": "0 12px 40px rgba(0,0,0,0.50)",
        "shadow-lift": "0 20px 56px rgba(0,0,0,0.62)",
        "hl": "rgba(255,255,255,0.14)",
        "code": "rgba(255,255,255,0.05)",
        "scheme": "dark",
    },
}

tokens = {**ACCENTS, **THEMES[theme]}
root_vars = ":root{" + ";".join(f"--{k}:{v}" for k, v in tokens.items()) + "}"

# ──────────────────────────────────────────────────────────────────────────
# Ikon SVG (menggantikan emoji)
# ──────────────────────────────────────────────────────────────────────────
ICON_PATHS = {
    "cap": '<path d="M22 10 12 5 2 10l10 5z"/><path d="M6 12v5c3 2 9 2 12 0v-5"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/>',
    "merge": '<circle cx="18" cy="18" r="3"/><circle cx="6" cy="6" r="3"/><path d="M6 21V9a9 9 0 0 0 9 9"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.2"/>',
    "spark": '<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"/><path d="M19 16v4M17 18h4"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/>',
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6M8 13h8M8 17h5"/>',
}


def icon(name: str, size: int = 18, stroke: float = 1.8) -> str:
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="currentColor" stroke-width="{stroke}" stroke-linecap="round" '
        f'stroke-linejoin="round" aria-hidden="true">{ICON_PATHS[name]}</svg>'
    )


def html(block: str) -> str:
    """Rapatkan HTML supaya Markdown tidak menganggapnya blok kode."""
    return "".join(line.strip() for line in block.strip().splitlines())


# ──────────────────────────────────────────────────────────────────────────
# CSS
# ──────────────────────────────────────────────────────────────────────────
STATIC_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root{
    --ease: cubic-bezier(0.32, 0.72, 0, 1);          /* iOS sheet easing */
    --spring: cubic-bezier(0.34, 1.35, 0.64, 1);     /* spring ringan */
    --grad: linear-gradient(135deg, var(--a3), var(--a2) 55%, var(--a1));
    color-scheme: var(--scheme);
}

/* ── Dasar ─────────────────────────────────────────────────── */
.stApp{
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Plus Jakarta Sans", "Segoe UI", sans-serif;
    color: var(--text);
    background: linear-gradient(160deg, var(--bg1) 0%, var(--bg2) 100%);
    isolation: isolate;
    transition: background 0.7s var(--ease), color 0.5s var(--ease);
}
/* ═══ MORPH 1 — Liquid mesh background ═══════════════════════════
   Tiga orb (--orb1..3) berubah bentuk secara kontinu lewat tiga mekanisme:
   (a) transform: translate + scale NON-seragam (scaleX != scaleY) + rotate,
   (b) background-size yang berubah per layer gradient, sehingga tiap orb
       melar/menyusut pada sumbu berbeda,
   (c) background-position yang bergeser, supaya orb saling mendekat dan
       warnanya menyatu seperti cairan.
   Durasi panjang + alternate = gerakan lambat, tidak mengganggu bacaan. */
.stApp::before{
    content: "";
    position: fixed; inset: -20%;             /* ruang ekstra agar tepi tak terlihat saat rotasi */
    z-index: -1; pointer-events: none;
    background:
        radial-gradient(38% 38% at 18% 22%, var(--orb1), transparent 70%),
        radial-gradient(34% 34% at 82% 18%, var(--orb2), transparent 70%),
        radial-gradient(42% 42% at 72% 86%, var(--orb3), transparent 70%);
    background-repeat: no-repeat;
    filter: blur(22px);                       /* turun dari 34px: blur besar = GPU paling mahal di layer ini */
    transform-origin: 50% 50%;
    will-change: transform;                   /* hanya transform: tidak lagi animasikan size/position (paint-heavy) */
    backface-visibility: hidden;              /* promosikan ke layer GPU sendiri, cegah flicker saat scale/rotate */
    animation: orbMorph 36s ease-in-out infinite alternate;
}
/* Hanya transform yang dianimasikan — compositor-only, tidak memicu paint ulang
   tiga radial-gradient tiap frame. Non-uniform scale + rotate tetap terasa
   organik karena posisi relatif ketiga orb di dalam layer ikut terdistorsi. */
@keyframes orbMorph{
    0%{   transform: translate3d(-3%, -2%, 0) scale(1, 1) rotate(0deg); }
    25%{  transform: translate3d(2%, -1%, 0) scale(1.14, 0.92) rotate(6deg); }
    50%{  transform: translate3d(4%, 3%, 0) scale(0.94, 1.16) rotate(-5deg); }
    75%{  transform: translate3d(-2%, 4%, 0) scale(1.1, 0.96) rotate(8deg); }
    100%{ transform: translate3d(-4%, 1%, 0) scale(0.96, 1.1) rotate(-3deg); }
}

header[data-testid="stHeader"]{ background: transparent; }
/* Sembunyikan hanya menu & tombol Deploy. JANGAN sembunyikan stToolbar utuh:
   tombol untuk membuka kembali sidebar berada di dalamnya. */
[data-testid="stToolbarActions"], [data-testid="stMainMenu"], .stAppDeployButton,
[data-testid="stDecoration"], footer{ display: none !important; }

/* Tombol buka/tutup sidebar: pil kaca yang selalu terlihat */
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarCollapseButton"]{
    display: flex !important; visibility: visible !important; opacity: 1 !important;
}
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"]{
    z-index: 999;
    animation: morphIn 0.7s var(--spring) both;
    --morph-r-from: 24px 8px 24px 8px;
    --morph-r-to: 14px;
}
[data-testid="stExpandSidebarButton"] button, [data-testid="stSidebarCollapsedControl"] button,
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapseButton"] button{
    color: var(--text) !important;
}
[data-testid="stExpandSidebarButton"] svg, [data-testid="stSidebarCollapsedControl"] svg,
[data-testid="stSidebarCollapseButton"] svg{ color: var(--text) !important; fill: currentColor; }

.stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4{ color: var(--text); }
[data-testid="stCaptionContainer"], .stApp small{ color: var(--sub) !important; }

.main .block-container{
    max-width: 880px;
    padding-top: 1.6rem;
    padding-bottom: 7rem;
}

/* ── Kepala halaman ────────────────────────────────────────── */
.app-head{ display: flex; align-items: center; gap: 14px; margin-bottom: 4px; }
.logo{
    width: 46px; height: 46px; flex-shrink: 0;
    display: grid; place-items: center;
    border-radius: var(--logo-r, 15px);
    background: var(--grad);
    /* MORPH 2 — radius & transform memakai kurva spring */
    transition: border-radius 0.75s var(--spring), transform 0.75s var(--spring),
                box-shadow 0.5s var(--ease);
    /* will-change sengaja tidak dipasang: logo jarang berubah (hanya saat
       hover/klik), jadi mempromosikannya ke layer GPU permanen hanya
       memboroskan memori tanpa manfaat nyata. */
    color: var(--on-accent);
    box-shadow: 0 8px 22px rgba(140,155,194,0.35), inset 0 1px 0 rgba(255,255,255,0.55);
}
.app-title{
    font-size: 1.65rem; font-weight: 800; letter-spacing: -0.025em; line-height: 1.15;
    color: var(--text);
}
.app-sub{ color: var(--sub); font-size: 0.86rem; margin: 2px 0 0; }

/* ═══ MORPH 2 — Logo: kotak membulat -> bentuk daun asimetris ═════ */
.logo:hover, .sb-brand .logo:hover{
    border-radius: 22px 10px 22px 10px;
    transform: rotate(-5deg) scale(1.1);
    box-shadow: 0 14px 30px rgba(140,155,194,0.45), inset 0 1px 0 rgba(255,255,255,0.55);
}
.logo:active, .sb-brand .logo:active{
    border-radius: 10px 22px 10px 22px;      /* berbalik arah saat ditekan */
    transform: rotate(3deg) scale(0.95);
    transition-duration: 0.2s;
}

/* ── Empty state ───────────────────────────────────────────── */
.hero{
    margin: 9vh 0 22px;
    animation: rise 0.8s var(--ease) both;
}
.hero-title{
    font-size: clamp(1.9rem, 4.4vw, 2.7rem);
    font-weight: 800; letter-spacing: -0.035em; line-height: 1.1;
    background: var(--grad);
    -webkit-background-clip: text; background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-sub{ color: var(--sub); font-size: 1rem; margin-top: 10px; max-width: 520px; }
@keyframes rise{
    from{ opacity: 0; transform: translateY(18px); filter: blur(6px); }
    to{ opacity: 1; transform: none; filter: none; }
}

/* ── Panel kaca (liquid glass) ─────────────────────────────── */
.glass,
div[data-testid="stChatMessage"],
[data-testid="stExpander"] details,
.sb-card, .stat{
    background: var(--glass);
    backdrop-filter: blur(16px) saturate(150%);
    -webkit-backdrop-filter: blur(16px) saturate(150%);
    border: 1px solid var(--edge);
    box-shadow: var(--shadow), inset 0 1px 0 var(--hl), inset 0 0 0 1px var(--border);
    /* PERF: contain membatasi dampak repaint/reflow panel ini ke dirinya
       sendiri, jadi browser tidak perlu mengecek ulang seluruh halaman tiap
       kali satu bubble/kartu berubah (muncul, hover, dsb). */
    contain: layout style paint;
    transition: background 0.5s var(--ease), border-color 0.5s var(--ease),
                box-shadow 0.45s var(--ease), transform 0.45s var(--ease);
}

/* ── Sidebar ───────────────────────────────────────────────── */
section[data-testid="stSidebar"]{
    background: var(--side);
    backdrop-filter: blur(20px) saturate(150%);
    -webkit-backdrop-filter: blur(20px) saturate(150%);
    border-right: 1px solid var(--edge);
    box-shadow: inset -1px 0 0 var(--border);
    overflow: hidden;                         /* perlu agar morph radius saat panel tumbuh tak bocor */
    transition: background 0.6s var(--ease);
}

/* ═══ MORPH 5 — buka/tutup sidebar ════════════════════════════════
   Streamlit menandai status sidebar lewat atribut aria-expanded pada
   section[data-testid="stSidebar"] itu sendiri (true = terbuka,
   false = tertutup), bukan lewat class terpisah. CSS mengambil durasi
   & easing transisi dari state TUJUAN, bukan state asal — jadi rule
   [aria-expanded="true"] berlaku saat panel MEMBUKA (kasih sedikit
   lenting/overshoot lewat --spring, terasa seperti bongkahan cair yang
   tumbuh), sementara rule [aria-expanded="false"] berlaku saat
   MENUTUP (lebih singkat & tanpa lenting, supaya tidak bergoyang saat
   menghilang). Radius morphing dari kotak penuh (0) menjadi bongkahan
   membulat di tepi (0 34px 34px 0) membuat panel terasa "mencair". */
section[data-testid="stSidebar"][aria-expanded="true"]{
    border-radius: 0 !important;
    transition:
        width 0.62s var(--spring), min-width 0.62s var(--spring),
        transform 0.62s var(--spring), margin-left 0.62s var(--spring),
        border-radius 0.62s var(--spring),
        background 0.5s var(--ease), box-shadow 0.5s var(--ease) !important;
}
section[data-testid="stSidebar"][aria-expanded="false"]{
    border-radius: 0 34px 34px 0 !important;
    transition:
        width 0.4s var(--ease), min-width 0.4s var(--ease),
        transform 0.4s var(--ease), margin-left 0.4s var(--ease),
        border-radius 0.4s var(--ease),
        background 0.5s var(--ease), box-shadow 0.5s var(--ease) !important;
}

/* Isi sidebar: gaussian blur sebelum tajam. Saat membuka, kontennya masih
   buram beberapa saat (transition-delay) sebelum mengetam jadi jelas —
   jadi sesaat SEBELUM panel selesai terbuka, yang terlihat memang masih
   blur. Saat menutup, blur naik cepat (tanpa delay) sehingga blur sudah
   terlihat sebelum panel sepenuhnya hilang. */
section[data-testid="stSidebar"] > div:first-child,
[data-testid="stSidebarContent"]{
    transition: filter 0.3s var(--ease), opacity 0.25s var(--ease), transform 0.35s var(--ease);
}
section[data-testid="stSidebar"][aria-expanded="true"] > div:first-child,
section[data-testid="stSidebar"][aria-expanded="true"] [data-testid="stSidebarContent"]{
    filter: blur(0px);
    opacity: 1;
    transform: none;
    transition: filter 0.5s var(--ease) 0.1s, opacity 0.4s var(--ease) 0.08s,
                transform 0.6s var(--spring);
}
section[data-testid="stSidebar"][aria-expanded="false"] > div:first-child,
section[data-testid="stSidebar"][aria-expanded="false"] [data-testid="stSidebarContent"]{
    filter: blur(14px);
    opacity: 0;
    transform: scale(0.94) translateX(-14px);
    transition: filter 0.26s var(--ease), opacity 0.2s var(--ease) 0.06s,
                transform 0.3s var(--ease);
}

section[data-testid="stSidebar"] > div,
[data-testid="stSidebarContent"]{ background: transparent; }
section[data-testid="stSidebar"] .block-container,
[data-testid="stSidebarUserContent"]{ padding-top: 1.4rem; }

.sb-brand{ display: flex; align-items: center; gap: 12px; margin-bottom: 14px; }
.sb-brand .logo{ width: 42px; height: 42px; --logo-r: 14px; }
.sb-name{ font-weight: 800; font-size: 1.12rem; letter-spacing: -0.02em; color: var(--text); }
.sb-tag{ font-size: 0.78rem; color: var(--sub); }
.sb-intro{ font-size: 0.88rem; line-height: 1.55; color: var(--sub); margin: 0 2px 16px; }

.sb-title{
    font-weight: 700; font-size: 0.95rem; letter-spacing: -0.01em;
    color: var(--text); margin: 18px 2px 10px;
}

.sb-card{ border-radius: 22px; padding: 16px 16px 14px; margin-bottom: 12px; }
.sb-card:hover{ transform: translateY(-2px); box-shadow: var(--shadow-lift), inset 0 1px 0 var(--hl), inset 0 0 0 1px var(--border); }

.pipe-item{ position: relative; display: flex; gap: 12px; padding-bottom: 14px; }
.pipe-item:last-child{ padding-bottom: 0; }
.pipe-item:not(:last-child)::after{
    content: ""; position: absolute; left: 17px; top: 38px; bottom: 2px; width: 2px; border-radius: 2px;
    background: linear-gradient(to bottom, var(--a3), transparent);
    opacity: 0.55;
}
.pipe-ico{
    width: 36px; height: 36px; flex-shrink: 0;
    display: grid; place-items: center;
    border-radius: 12px;
    background: var(--grad);
    color: var(--on-accent);
    box-shadow: 0 5px 14px rgba(140,155,194,0.30), inset 0 1px 0 rgba(255,255,255,0.5);
    /* MORPH 2 — ikon pipeline */
    transition: border-radius 0.7s var(--spring), transform 0.7s var(--spring),
                box-shadow 0.45s var(--ease);
}
.pipe-item:hover .pipe-ico{
    border-radius: 18px 8px 18px 8px;        /* 12px -> bentuk asimetris */
    transform: rotate(-5deg) scale(1.12);
    box-shadow: 0 10px 22px rgba(140,155,194,0.42), inset 0 1px 0 rgba(255,255,255,0.5);
}
.pipe-name{ font-weight: 700; font-size: 0.86rem; color: var(--text); line-height: 1.25; }
.pipe-desc{ font-size: 0.78rem; line-height: 1.45; color: var(--sub); margin-top: 2px; }

.stats{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 12px; }
.stat{ border-radius: 18px; padding: 12px 6px; text-align: center; }
.stat:hover{ transform: translateY(-2px); }
.stat-num{
    font-size: 1.35rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.1;
    background: var(--grad); -webkit-background-clip: text; background-clip: text;
    -webkit-text-fill-color: transparent;
}
.stat-lbl{ font-size: 0.7rem; color: var(--sub); margin-top: 3px; }

.note{ display: flex; gap: 10px; align-items: flex-start; }
.note-ico{ color: var(--a1); margin-top: 1px; flex-shrink: 0; }
.note-txt{ font-size: 0.78rem; line-height: 1.5; color: var(--sub); }
.note-txt b{ color: var(--text); font-weight: 700; }

.sb-label{ font-size: 0.78rem; color: var(--sub); margin: 14px 2px 6px; }

/* ── Tombol ────────────────────────────────────────────────── */
.stButton > button, [data-testid^="stBaseButton"]{
    border-radius: 16px !important;
    border: 1px solid var(--edge) !important;
    background: var(--glass-strong) !important;
    color: var(--text) !important;
    font-weight: 600 !important;
    backdrop-filter: blur(10px) saturate(140%);
    -webkit-backdrop-filter: blur(10px) saturate(140%);
    box-shadow: 0 4px 14px rgba(0,0,0,0.06), inset 0 1px 0 var(--hl);
    /* MORPH 3b — border-radius ikut dianimasikan dengan spring */
    transition: border-radius 0.65s var(--spring), transform 0.55s var(--spring),
                box-shadow 0.35s var(--ease), background 0.35s var(--ease),
                border-color 0.35s var(--ease) !important;
}
/* Hover: sudut berubah asimetris (16px -> 22/10) + sedikit terangkat */
.stButton > button:hover, [data-testid^="stBaseButton"]:hover{
    border-radius: 22px 10px 22px 10px !important;
    transform: translateY(-2px) scale(1.015);
    border-color: var(--a3) !important;
    box-shadow: 0 10px 26px rgba(140,155,194,0.28), inset 0 1px 0 var(--hl);
}
/* Active: bentuk "terpencet", sudut berbalik arah */
.stButton > button:active, [data-testid^="stBaseButton"]:active{
    border-radius: 10px 22px 10px 22px !important;
    transform: scale(0.96);
    transition-duration: 0.18s !important;
}
/* Suggestion chips (class st-key-chip* dibuat Streamlit dari key="chip0".."chip3"):
   morph lebih lebar, menjadi bentuk kapsul miring. Memakai border-radius, bukan
   clip-path, karena clip-path akan memotong bayangan dan efek blur kaca. */
[class*="st-key-chip"] button:hover{
    border-radius: 28px 12px 28px 12px !important;
    transform: translateY(-3px) scale(1.02);
}
[class*="st-key-chip"] button:active{
    border-radius: 12px 28px 12px 28px !important;
}
.stButton > button:focus-visible{ outline: 2px solid var(--a3); outline-offset: 2px; }
.stButton > button[kind="primary"], [data-testid="stBaseButton-primary"]{
    background: var(--grad) !important;
    color: var(--on-accent) !important;
    border-color: transparent !important;
}
.stButton > button[kind="primary"] p, [data-testid="stBaseButton-primary"] p{ color: var(--on-accent) !important; }

/* ── Chat ──────────────────────────────────────────────────── */
div[data-testid="stChatMessage"]{
    border-radius: 24px;
    padding: 10px 14px;
    margin-bottom: 14px;
    /* MORPH 4 — gelembung baru "mengkristal" dari bentuk asimetris ke 24px */
    --morph-r-from: 38px 10px 38px 10px;
    --morph-r-to: 24px;
    animation: morphIn 0.8s var(--spring) both;
}
div[data-testid="stChatMessage"]:hover{
    box-shadow: var(--shadow-lift), inset 0 1px 0 var(--hl), inset 0 0 0 1px var(--border);
}
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]){
    background: linear-gradient(135deg, var(--glass-strong), var(--glass));
}
/* ═══ MORPH 4 — morphIn: dipakai bubble chat & isi expander ══════
   Kombinasi border-radius (via var), scale + translateY, opacity, dan blur.
   Radius awal/akhir diatur per elemen lewat --morph-r-from / --morph-r-to. */
@keyframes morphIn{
    from{
        opacity: 0;
        transform: scale(0.95) translateY(12px);
        filter: blur(8px);
        border-radius: var(--morph-r-from, 38px 10px 38px 10px);
    }
    60%{ filter: blur(1px); }
    to{
        opacity: 1;
        transform: none;
        filter: none;
        border-radius: var(--morph-r-to, 24px);
    }
}
[data-testid^="stChatMessageAvatar"]{
    width: 34px !important; height: 34px !important;
    border-radius: 12px !important;
    border: 1px solid var(--edge);
    background: var(--glass-strong) !important;
    color: var(--text) !important;
}
[data-testid="stChatMessageAvatarAssistant"]{
    background: var(--grad) !important;
    color: var(--on-accent) !important;
    border-color: transparent;
}

/* Input chat: pil kaca melayang */
[data-testid="stBottom"], [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"]{
    background: transparent !important;
}
[data-testid="stChatInput"]{
    background: var(--glass-strong) !important;
    backdrop-filter: blur(18px) saturate(150%);
    -webkit-backdrop-filter: blur(18px) saturate(150%);
    border: 1px solid var(--edge) !important;
    border-radius: 28px !important;
    /* 3 layer (ring kosong, drop+inset gabungan, inset border) — struktur
       DISAMAKAN dengan :focus-within agar interpolasi tetap mulus, tapi
       jumlah layer dipangkas dari 5 ke 3 untuk paint yang lebih ringan. */
    box-shadow:
        0 0 0 0 rgba(140,155,194,0),
        var(--shadow),
        inset 0 1px 0 var(--hl), inset 0 0 0 1px var(--border);
    transition: border-radius 0.7s var(--spring), transform 0.6s var(--spring),
                box-shadow 0.6s var(--ease);
}
[data-testid="stChatInput"] > div{ background: transparent !important; border: none !important; }
/* ═══ MORPH 3a — Focus morphing: pil 28px -> 20px, ekspansi 1.01,
   ring + glow menyala perlahan, bayangan berpindah ke versi "lift" ═══ */
[data-testid="stChatInput"]:focus-within{
    border-radius: 20px !important;
    transform: translateY(-2px) scale(1.01);
    box-shadow:
        0 0 0 3px rgba(140,155,194,0.38),
        var(--shadow-lift),
        inset 0 1px 0 var(--hl), inset 0 0 0 1px var(--border);
}
[data-testid="stChatInput"] textarea{ background: transparent !important; color: var(--text) !important; }
[data-testid="stChatInput"] textarea::placeholder{ color: var(--sub) !important; opacity: 1; }
[data-testid="stChatInputSubmitButton"]{
    background: var(--grad) !important;
    color: var(--on-accent) !important;
    border-radius: 50% !important;
    border: none !important;
    transition: transform 0.4s var(--spring) !important;
}
[data-testid="stChatInputSubmitButton"]:hover{ transform: scale(1.1); }
[data-testid="stChatInputSubmitButton"]:active{ transform: scale(0.92); }

/* Expander */
[data-testid="stExpander"] details{ border-radius: 18px !important; overflow: hidden; }
[data-testid="stExpander"] details:hover{ background: var(--glass-strong); }
[data-testid="stExpander"] summary{ color: var(--text); font-weight: 600; }
[data-testid="stExpander"] summary:hover{ color: var(--text); }
/* MORPH 4 — isi expander muncul dengan morphIn setiap kali dibuka */
[data-testid="stExpander"] details[open] > div{
    --morph-r-from: 28px 8px 28px 8px;
    --morph-r-to: 0px;
    animation: morphIn 0.6s var(--spring) both;
}

/* Kode / prompt */
[data-testid="stCode"], [data-testid="stCode"] pre, pre{
    background: var(--code) !important;
    border-radius: 14px !important;
}
pre code, code{ color: var(--text) !important; }
:not(pre) > code{ background: var(--code) !important; border-radius: 6px; padding: 1px 6px; }

[data-testid="stSpinner"] *{ color: var(--sub) !important; }

/* Kursor mengetik */
.typing-cursor{
    display: inline-block; margin-left: 2px; color: var(--a3);
    animation: blink 1s step-start infinite;
}
@keyframes blink{ 50%{ opacity: 0; } }

/* Scrollbar */
::-webkit-scrollbar{ width: 8px; height: 8px; }
::-webkit-scrollbar-thumb{ background: rgba(140,155,194,0.40); border-radius: 10px; }
::-webkit-scrollbar-thumb:hover{ background: rgba(140,155,194,0.65); }

@media (prefers-reduced-motion: reduce){
    *, *::before, *::after{ animation: none !important; transition-duration: 0.01ms !important; }
    /* Selector atribut di MORPH 5 lebih spesifik dari "*", jadi tanpa baris
       ini durasinya akan menang atas aturan di atas meski sama-sama
       !important. Disamakan di sini supaya buka/tutup sidebar juga langsung
       tanpa animasi saat reduced motion aktif. */
    section[data-testid="stSidebar"][aria-expanded="true"],
    section[data-testid="stSidebar"][aria-expanded="false"],
    section[data-testid="stSidebar"][aria-expanded="true"] > div:first-child,
    section[data-testid="stSidebar"][aria-expanded="true"] [data-testid="stSidebarContent"],
    section[data-testid="stSidebar"][aria-expanded="false"] > div:first-child,
    section[data-testid="stSidebar"][aria-expanded="false"] [data-testid="stSidebarContent"]{
        transition-duration: 0.01ms !important;
        filter: none !important;
    }
}
"""

st.markdown(f"<style>{root_vars}{STATIC_CSS}</style>", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────
# Engine
# ──────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Memuat embedding, indeks, dan reranker...")
def load_engine():
    return UNMRAG()


try:
    rag = load_engine()
except Exception as e:
    st.error(f"Gagal memuat sistem: {e}")
    st.info("Pastikan dependensi terpasang dan koneksi internet tersedia saat model pertama kali diunduh.")
    st.stop()


def typewriter_render(placeholder, full_text: str, max_seconds: float = 5.0, max_updates: int = 28):
    """Menampilkan jawaban kata demi kata dengan kursor, lalu menetap pada
    markdown akhir. PERF: setiap pemanggilan placeholder.markdown() adalah satu
    pesan lewat websocket Streamlit — jumlahnya dibatasi ke max_updates (bukan
    jumlah token) supaya jawaban panjang tidak mengirim ratusan pembaruan.
    Chunk per langkah otomatis membesar pada teks panjang; teks pendek tetap
    terasa mengetik kata demi kata."""
    tokens = re.findall(r"\s+|\S+", full_text)
    n_tokens = len(tokens)
    if n_tokens == 0:
        placeholder.markdown(full_text)
        return
    step = max(3, -(-n_tokens // max_updates))  # ceil-div: jaga total update <= max_updates
    n_steps = -(-n_tokens // step)
    delay = min(0.035, max_seconds / n_steps)
    for i in range(step, n_tokens + step, step):
        placeholder.markdown(
            "".join(tokens[:i]) + "<span class='typing-cursor'>▍</span>",
            unsafe_allow_html=True,
        )
        time.sleep(delay)
    placeholder.markdown(full_text)


# ──────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        html(
            f"""
            <div class="sb-brand">
                <div class="logo">{icon("cap", 22)}</div>
                <div>
                    <div class="sb-name">UNM Mini</div>
                    <div class="sb-tag">Asisten layanan akademik</div>
                </div>
            </div>
            <div class="sb-intro">
                Tanyakan prosedur, syarat, dan layanan akademik. Setiap jawaban disusun
                dari dokumen pengetahuan yang bisa kamu periksa sendiri.
            </div>
            <div class="stats">
                <div class="stat"><div class="stat-num">20</div><div class="stat-lbl">dokumen</div></div>
                <div class="stat"><div class="stat-num">{len(st.session_state.messages)}</div><div class="stat-lbl">pesan</div></div>
                <div class="stat"><div class="stat-num">4</div><div class="stat-lbl">tahap</div></div>
            </div>
            <div class="sb-title">Cara sistem menjawab</div>
            <div class="sb-card">
                <div class="pipe-item">
                    <div class="pipe-ico">{icon("search", 17)}</div>
                    <div>
                        <div class="pipe-name">Pencarian hybrid</div>
                        <div class="pipe-desc">Kata kunci persis lewat BM25, makna kalimat lewat embedding.</div>
                    </div>
                </div>
                <div class="pipe-item">
                    <div class="pipe-ico">{icon("merge", 17)}</div>
                    <div>
                        <div class="pipe-name">Penggabungan hasil</div>
                        <div class="pipe-desc">Dua daftar hasil disatukan dengan Reciprocal Rank Fusion.</div>
                    </div>
                </div>
                <div class="pipe-item">
                    <div class="pipe-ico">{icon("target", 17)}</div>
                    <div>
                        <div class="pipe-name">Penyaringan ulang</div>
                        <div class="pipe-desc">Cross-encoder menilai ulang tiap kandidat terhadap pertanyaanmu.</div>
                    </div>
                </div>
                <div class="pipe-item">
                    <div class="pipe-ico">{icon("spark", 17)}</div>
                    <div>
                        <div class="pipe-name">Penyusunan jawaban</div>
                        <div class="pipe-desc">LLM Gemini menulis jawaban berdasarkan konteks yang terpilih.</div>
                    </div>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    with st.expander("Mengapa tidak satu metode saja?"):
        st.markdown(
            "BM25 unggul pada istilah spesifik seperti nama formulir atau singkatan, "
            "tetapi gagal bila pertanyaan memakai kata yang berbeda. Embedding memahami "
            "maksud kalimat, tetapi bisa meleset pada istilah yang jarang muncul. "
            "Menggabungkan keduanya lalu menyaring ulang memberi konteks yang lebih tepat "
            "sebelum LLM mulai menulis."
        )

    st.markdown('<div class="sb-label">Tampilan</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.button(
            "Terang",
            icon=":material/light_mode:",
            key="theme_light",
            on_click=set_theme,
            args=("light",),
            type="primary" if theme == "light" else "secondary",
            use_container_width=True,
        )
    with c2:
        st.button(
            "Gelap",
            icon=":material/dark_mode:",
            key="theme_dark",
            on_click=set_theme,
            args=("dark",),
            type="primary" if theme == "dark" else "secondary",
            use_container_width=True,
        )

    st.button(
        "Bersihkan percakapan",
        icon=":material/delete_sweep:",
        key="clear",
        on_click=clear_chat,
        use_container_width=True,
    )

    st.markdown(
        html(
            f"""
            <div class="sb-card" style="margin-top:14px;">
                <div class="note">
                    <div class="note-ico">{icon("info", 18)}</div>
                    <div class="note-txt">
                        <b>Catatan</b><br>
                        Dokumen adalah data simulasi pembelajaran, bukan kanal resmi UNM.
                        Verifikasi kebijakan kampus melalui sumber resmi.
                    </div>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

# ──────────────────────────────────────────────────────────────────────────
# Halaman utama
# ──────────────────────────────────────────────────────────────────────────
st.markdown(
    html(
        f"""
        <div class="app-head">
            <div class="logo">{icon("cap", 24)}</div>
            <div>
                <div class="app-title">Chatbot RAG UNM Mini</div>
                <div class="app-sub">Asisten demonstrasi akademik berbasis 20 dokumen pengetahuan. Bukan kanal resmi UNM.</div>
            </div>
        </div>
        """
    ),
    unsafe_allow_html=True,
)

SUGGESTIONS = [
    "Bagaimana prosedur pengisian KRS?",
    "Apa syarat pengajuan cuti akademik?",
    "Bagaimana cara mengurus yudisium?",
    "Kapan dan bagaimana pembayaran UKT?",
]

if not st.session_state.messages and not st.session_state.get("pending"):
    st.markdown(
        html(
            """
            <div class="hero">
                <div class="hero-title">Apa yang ingin kamu ketahui<br>tentang layanan akademik?</div>
                <div class="hero-sub">Tulis pertanyaanmu di bawah, atau mulai dari salah satu contoh berikut.</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
    cols = st.columns(2)
    for i, s in enumerate(SUGGESTIONS):
        with cols[i % 2]:
            st.button(s, key=f"chip{i}", on_click=set_pending, args=(s,), use_container_width=True)

# ── Riwayat chat ─────────────────────────────────────────────────────────
AVATARS = {"user": ":material/person:", "assistant": ":material/school:"}

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Dokumen yang ditemukan"):
                for d in msg["sources"]:
                    st.markdown(f"**{d['id']} — {d['title']}**  \n{d['text']}")

# ── Giliran baru ─────────────────────────────────────────────────────────
typed = st.chat_input("Tanyakan layanan akademik UNM...")
query = typed or st.session_state.pop("pending", None)

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(query)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        with st.spinner("Mencari dokumen dan menyusun jawaban..."):
            result = rag.answer(query)

        answer_slot = st.empty()
        typewriter_render(answer_slot, result["answer"])

        with st.expander("Lihat konteks hasil retrieval"):
            for d in result["contexts"]:
                st.markdown(f"**{d['id']} — {d['title']}** (rerank: {d['rerank_score']:.3f})")
                st.write(d["text"])
            st.caption("Prompt generation")
            st.code(result["prompt"], language="text")

    st.session_state.messages.append(
        {"role": "assistant", "content": result["answer"], "sources": result["contexts"]}
    )
    st.rerun()