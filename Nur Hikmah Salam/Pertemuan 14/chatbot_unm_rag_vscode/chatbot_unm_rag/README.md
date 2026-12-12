# Chatbot UNM RAG — versi kompatibel Smart App Control

Versi ini menghindari `chromadb`, `grpcio`, `sentence-transformers`, dan `torch`.
Pipeline:
1. Membaca PDF/TXT
2. Chunking 400 kata, overlap 50 kata
3. OpenAI Embeddings (`text-embedding-3-small`)
4. Hybrid retrieval: BM25 + dense embedding, digabung dengan Reciprocal Rank Fusion
5. LLM reranking untuk memilih 4 konteks terbaik
6. Generasi jawaban dengan konteks saja dan sumber dokumen

## Instalasi di Windows PowerShell

Buka terminal pada folder proyek dan pastikan virtual environment aktif.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Jika `pip.exe` diblokir, gunakan `python -m pip` seperti di atas.

## Penggunaan
1. Masukkan OpenAI API Key di sidebar.
2. Unggah PDF/TXT atau letakkan file di folder `dokumen`.
3. Klik **Buat / Perbarui Index**.
4. Ajukan pertanyaan melalui kotak chat.

## Catatan tugas
- Gunakan 20 dokumen resmi UNM yang benar-benar relevan, bukan file template.
- Uji minimal 10 pertanyaan.
- Simpan bukti pengujian untuk evaluasi manual: ketepatan sumber, relevansi konteks, dan kesesuaian jawaban.
- PDF hasil scan tanpa lapisan teks perlu OCR sebelum dipakai.
- Panggilan embeddings, reranking, dan chat memakai OpenAI API dan dapat menimbulkan biaya sesuai penggunaan akun.
