"""Aplikasi chat RAG UNM mini. Jalankan:  python p14_chatbot_gradio.py   lalu buka http://127.0.0.1:7860
Pasang dulu:  pip install gradio rank_bm25 scikit-learn   (opsional: sentence-transformers openai)"""
import gradio as gr
from rag_core import jawab, SUMBER, TEKS, de, rr

CONTOH = ["Berapa batas SKS untuk mahasiswa baru?", "Kapan batas pengisian KRS semester Genap?",
          "Apa saja syarat untuk wisuda?", "Berapa biaya wisuda?", "Siapa presiden Indonesia?"]

def respon(pesan, riwayat):
    ans, top, mode = jawab(pesan)
    teks = ans
    if top:
        teks += "\n\n---\n**Sumber yang diambil (Top-3):**\n" + "\n".join(f"- {SUMBER[i]}" for i in top)
    teks += f"\n\n<sub>Generator: {mode}</sub>"
    return teks

demo = gr.ChatInterface(respon, title="Chatbot Layanan Akademik UNM (RAG mini)",
    description=f"Dense: {de.name} | Rerank: {rr.name}. Data: dokumen SIMULASI.", examples=CONTOH)

if __name__ == "__main__":
    demo.launch()
