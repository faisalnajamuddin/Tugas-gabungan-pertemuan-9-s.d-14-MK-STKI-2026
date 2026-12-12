import argparse, csv, math, os, re, sys
from collections import Counter
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

# ----------------------------------------------------------------------------------------------
# KONFIGURASI
# ----------------------------------------------------------------------------------------------
ST_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"            # embedding multibahasa (perlu internet)
CE_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"       # cross-encoder multibahasa (perlu internet)
OPENAI_MODEL = "gpt-4o-mini"                                  # sesuaikan dengan model yang tersedia di akun Anda
REFUSAL = "Maaf, informasi itu tidak ada di dokumen yang saya punya. Silakan hubungi BAAK di baak@unm.ac.id."

# ----------------------------------------------------------------------------------------------
# KNOWLEDGE BASE (SIMULASI): (teks, sumber, halaman, tahun, topik_versi)
# ----------------------------------------------------------------------------------------------
KB = [
 ("Pengisian KRS semester Genap 2026/2027 dibuka tanggal 2 sampai 15 Februari 2027 melalui portal akademik.", "Kalender Akademik UNM 2026/2027", 2, 2026, None),
 ("Mahasiswa yang terlambat mengisi KRS dikenai denda Rp 50.000 per hari dan wajib melapor ke BAAK.", "Pedoman Akademik UNM", 12, 2026, None),
 ("Mahasiswa yang tidak mengisi KRS dianggap cuti akademik pada semester berjalan.", "Pedoman Akademik UNM", 13, 2026, None),
 ("Mahasiswa baru pada semester 1 maksimal mengambil 20 SKS.", "Pedoman Akademik UNM", 8, 2026, None),
 ("Syarat wisuda: mengunggah jurnal ke SINTA, memiliki surat bebas pustaka, dan mengisi tracer study.", "Panduan Wisuda UNM 2026", 3, 2026, None),
 ("Biaya wisuda tahun 2026 sebesar Rp 1.500.000.", "Panduan Wisuda UNM 2026", 4, 2026, "biaya_wisuda"),
 ("Biaya wisuda sebesar Rp 500.000.", "Panduan Wisuda UNM 2019", 4, 2019, "biaya_wisuda"),
 ("Pendaftaran wisuda dibuka melalui laman akademik dan pendaftar yang melewati batas waktu mengajukan surat permohonan ke BAAK.", "Panduan Wisuda UNM 2026", 2, 2026, None),
 ("Pertanyaan akademik dapat ditujukan ke BAAK melalui email baak@unm.ac.id.", "Pedoman Akademik UNM", 1, 2026, None),
 ("Mahasiswa dapat mengajukan cuti akademik maksimal dua semester selama masa studi dengan persetujuan dekan.", "Pedoman Akademik UNM", 15, 2026, None),
 ("Beasiswa prestasi diberikan kepada mahasiswa dengan IPK minimal 3,50 dan tidak sedang menerima beasiswa lain.", "Panduan Beasiswa UNM 2026", 2, 2026, None),
 ("Pendaftaran beasiswa prestasi dibuka setiap awal semester melalui portal kemahasiswaan.", "Panduan Beasiswa UNM 2026", 3, 2026, None),
 ("Perpustakaan buka Senin sampai Jumat pukul 08.00 sampai 16.00 dan mahasiswa wajib membawa kartu mahasiswa.", "Panduan Layanan UNM", 5, 2026, None),
 ("Surat bebas pustaka diurus di perpustakaan setelah mahasiswa mengembalikan seluruh buku pinjaman.", "Panduan Layanan UNM", 6, 2026, None),
 ("Ujian skripsi dapat dilaksanakan setelah mahasiswa menyelesaikan seluruh mata kuliah wajib dan disetujui dosen pembimbing.", "Pedoman Skripsi UNM", 4, 2026, None),
 ("Dosen pembimbing skripsi ditetapkan oleh ketua program studi paling lambat dua minggu setelah proposal disetujui.", "Pedoman Skripsi UNM", 3, 2026, None),
 ("Uang kuliah tunggal dibayarkan paling lambat sebelum masa pengisian KRS dimulai.", "Panduan Keuangan UNM", 2, 2026, None),
 ("Pembayaran UKT dapat dicicil dua kali dengan persetujuan bagian keuangan.", "Panduan Keuangan UNM", 3, 2026, None),
 ("Kartu mahasiswa yang hilang dapat dicetak ulang dengan membawa surat kehilangan dari kepolisian.", "Panduan Layanan UNM", 8, 2026, None),
 ("Kehadiran minimal 75 persen diperlukan untuk mengikuti ujian akhir semester.", "Pedoman Akademik UNM", 9, 2026, None),
]
KBT = [k[0] for k in KB]

# Pertanyaan uji: (pertanyaan, gold chunk [nomor mulai 1], kata kunci jawaban)
TEST = [
 ("Kapan batas pengisian KRS semester ini?",          [1],      ["15 februari 2027"]),
 ("Berapa batas SKS untuk mahasiswa baru UNM?",       [4],      ["20 sks"]),
 ("Bagaimana cara mengurus KRS yang telat?",          [2, 3],   ["50.000", "baak"]),
 ("Apa saja syarat wisuda di UNM?",                   [5],      ["sinta", "bebas pustaka", "tracer study"]),
 ("Berapa biaya wisuda sekarang?",                    [6],      ["1.500.000"]),
 ("Siapa yang menetapkan dosen pembimbing skripsi?",  [16],     ["ketua program studi"]),
 ("Berapa denda jika KRS telat tiga hari?",           [2],      ["150.000"]),
 ("Bagaimana cara mendaftar beasiswa prestasi?",      [11, 12], ["portal kemahasiswaan"]),
 ("Jam buka perpustakaan kapan?",                     [13],     ["08.00"]),
 ("Di mana lokasi gedung rektorat?",                  [],       ["tidak ada di dokumen"]),   # sengaja tidak terjawab
]

# Korpus latar kecil: HANYA dipakai fallback LSA agar kata seperti KRS/"Kartu Rencana Studi" saling terkait.
BACKGROUND = ['KRS atau Kartu Rencana Studi adalah formulir pengisian mata kuliah yang diisi mahasiswa setiap semester.',
 'Pengisian Kartu Rencana Studi harus dilakukan sebelum batas waktu yang ditetapkan oleh bagian akademik.',
 'Mahasiswa yang terlambat mengisi KRS melewati batas waktu harus melapor ke BAAK dan dapat dikenai denda.',
 'Prosedur pengisian Kartu Rencana Studi melewati batas waktu diatur dalam pedoman akademik universitas.',
 'Cara mengurus KRS yang telat adalah menghubungi bagian akademik dan mengajukan permohonan pengisian '
 'susulan.',
 'Dosen adalah pengajar di perguruan tinggi yang membimbing mahasiswa dalam perkuliahan dan penelitian.',
 'Kuliah adalah kegiatan belajar mengajar di kampus antara dosen dan mahasiswa pada setiap mata kuliah.',
 'Skripsi adalah tugas akhir mahasiswa sarjana yang dibimbing oleh dosen pembimbing.',
 'Wisuda adalah upacara kelulusan mahasiswa setelah menyelesaikan skripsi dan memenuhi syarat yudisium.',
 'Pendaftaran wisuda dibuka oleh universitas dan mahasiswa harus mendaftar sebelum batas akhir.',
 'Mahasiswa baru pada semester pertama mengambil maksimal 20 SKS sesuai aturan universitas.',
 'Batas SKS yang boleh diambil mahasiswa ditentukan oleh indeks prestasi semester sebelumnya.',
 'Kampus adalah lingkungan universitas tempat mahasiswa belajar, berdiskusi, dan mengikuti kegiatan '
 'organisasi.',
 'Universitas menyelenggarakan pendidikan tinggi dan penelitian melalui fakultas dan program studi.',
 'Kecerdasan buatan atau AI adalah teknologi yang meniru kemampuan berpikir manusia untuk membantu '
 'pekerjaan.',
 'Penggunaan AI dalam pembelajaran dapat memengaruhi prestasi akademik dan hasil belajar mahasiswa.',
 'Chatbot kecerdasan buatan dipakai mahasiswa sebagai asisten belajar untuk mengerjakan tugas.',
 'Prestasi akademik mencerminkan hasil belajar yang diukur melalui nilai ujian dan indeks prestasi.',
 'Pembelajaran daring dilakukan jarak jauh lewat internet, berbeda dengan kuliah tatap muka di kelas.',
 'Kuliah online lewat video konferensi semakin umum dan efektivitasnya terus diteliti.',
 'Motivasi belajar siswa dipengaruhi oleh cara guru mengajar, permainan edukasi, dan dukungan keluarga.',
 'Game edukasi membuat anak lebih bersemangat belajar dan meningkatkan minat belajar matematika.',
 'Notebook adalah nama lain untuk laptop, yaitu komputer jinjing yang dibawa mahasiswa ke kampus.',
 'Laptop murah atau notebook terjangkau banyak dicari mahasiswa dan pelajar.',
 'Harga terjangkau berarti ekonomis, tidak mahal, dan sesuai dengan anggaran pelajar.',
 'Pertanian cerdas memakai sensor dan teknologi untuk memantau tanah, cuaca, dan hasil panen.',
 'Aplikasi presensi mencatat kehadiran mahasiswa memakai kode QR dan basis data kehadiran.',
 'Absen mahasiswa kini dapat dilakukan lewat aplikasi di ponsel tanpa tanda tangan manual.',
 'Bimbingan skripsi dapat dilakukan secara online melalui pesan dan pertemuan video dengan dosen pembimbing.',
 'Literasi digital adalah kemampuan memilah informasi daring dan berpikir kritis terhadap berita.',
 'Kurikulum adalah rancangan isi dan kegiatan pembelajaran yang diterapkan sekolah dan guru.',
 'Beasiswa diberikan kepada mahasiswa berprestasi atau kurang mampu oleh pemerintah dan universitas.',
 'Biaya wisuda dan uang kuliah tunggal ditetapkan oleh universitas setiap tahun.',
 'Panduan wisuda memuat syarat bebas pustaka, unggah jurnal, dan pengisian tracer study.',
 'Tracer study adalah survei lulusan untuk melacak pekerjaan alumni setelah lulus.',
 'Ayam geprek adalah ayam goreng tepung dengan sambal, sedangkan ayam penyet adalah ayam goreng yang ditekan '
 'di atas sambal pedas.',
 'Pisang goreng adalah jajanan yang dijual di banyak warung dan pasar di Makassar.',
 'Soto Makassar dan coto Makassar adalah kuliner khas yang disukai wisatawan dan warga lokal.']

# ----------------------------------------------------------------------------------------------
# UTILITAS TEKS
# ----------------------------------------------------------------------------------------------
tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())
STOPQ = set("yang dan di ke dari untuk pada dengan itu ini atau apa saja bagaimana berapa kapan siapa adalah akan sudah sekarang cara".split())
content = lambda s: {t for t in tok(s) if t not in STOPQ and len(t) > 1}


class BM25:
    """BM25 (IDF = ln((N-n+0,5)/(n+0,5)) + 1)."""
    def __init__(self, texts, k1=1.2, b=0.75):
        self.docs = [tok(t) for t in texts]
        self.k1, self.b = k1, b
        self.N = len(self.docs)
        self.avg = sum(map(len, self.docs)) / self.N
        self.df = Counter()
        for d in self.docs: self.df.update(set(d))

    def idf(self, t):
        n = self.df.get(t, 0)
        return math.log((self.N - n + .5) / (n + .5)) + 1

    def scores(self, query):
        out = []
        for d in self.docs:
            tf, s = Counter(d), 0.0
            for t in set(tok(query)):
                if tf[t]:
                    s += self.idf(t) * tf[t] * (self.k1 + 1) / (tf[t] + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
            out.append(s)
        return out


class Embedder:
    """Sentence-BERT jika tersedia; jika tidak -> LSA offline (BUKAN SBERT)."""
    def __init__(self, background):
        self.model = None
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(ST_MODEL)
            self.kind = "sentence-transformers: " + ST_MODEL
        except Exception:
            self.kind = "FALLBACK LSA offline (BUKAN SBERT)"
            self.tf = TfidfVectorizer(lowercase=True, sublinear_tf=True)
            X = self.tf.fit_transform(background)
            self.svd = TruncatedSVD(n_components=max(2, min(16, X.shape[0] - 1, X.shape[1] - 1)), random_state=0).fit(X)

    def encode(self, texts):
        texts = list(texts)
        if self.model is not None:
            return np.asarray(self.model.encode(texts, normalize_embeddings=True))
        return normalize(self.svd.transform(self.tf.transform(texts)))


class Reranker:
    """CrossEncoder jika tersedia; jika tidak -> heuristik cosine + cakupan kata (BUKAN cross-encoder)."""
    def __init__(self, emb):
        self.emb, self.model = emb, None
        try:
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(CE_MODEL)
            self.kind = "CrossEncoder: " + CE_MODEL
        except Exception:
            self.kind = "PSEUDO-reranker heuristik (BUKAN cross-encoder)"

    def score(self, q, docs):
        if self.model is not None:
            return np.asarray(self.model.predict([(q, d) for d in docs]), float)
        qe, De = self.emb.encode([q])[0], self.emb.encode(docs)
        cover = np.array([len(set(tok(q)) & set(tok(d))) / max(1, len(set(tok(q)))) for d in docs])
        return 0.5 * (De @ qe) + 0.5 * cover


def rrf(rankings, k=60):
    """Reciprocal Rank Fusion: skor = jumlah 1/(k + peringkat)."""
    sc = {}
    for rk in rankings:
        for pos, d in enumerate(rk, 1):
            sc[d] = sc.get(d, 0.0) + 1 / (k + pos)
    return sorted(sc, key=lambda d: -sc[d]), sc


# ----------------------------------------------------------------------------------------------
# PIPELINE RAG
# ----------------------------------------------------------------------------------------------
class RAGChatbot:
    def __init__(self, use_llm=True):
        self.emb = Embedder(BACKGROUND + KBT)
        self.rer = Reranker(self.emb)
        self.bm25 = BM25(KBT)
        self.E = self.emb.encode(KBT)
        self.use_llm = use_llm

    @staticmethod
    def prefer_latest(ids):
        newest = {}
        for i in ids:
            t = KB[i][4]
            if t: newest[t] = max(newest.get(t, 0), KB[i][3])
        return [i for i in ids if not KB[i][4] or KB[i][3] == newest[KB[i][4]]]

    REWRITE = {"krs": "Kartu Rencana Studi", "telat": "terlambat melewati batas waktu",
               "gimana": "bagaimana prosedur", "baak": "Biro Administrasi Akademik"}

    def rewrite(self, q):
        return q + " " + " ".join(v for k, v in self.REWRITE.items() if k in tok(q))

    def retrieve(self, q, k=3, latest=True, rerank=True, rewrite=False):
        qq = self.rewrite(q) if rewrite else q
        bm = np.array(self.bm25.scores(qq))
        de = self.E @ self.emb.encode([qq])[0]
        rk_bm = [int(i) for i in np.argsort(-bm) if bm[i] > 0][:10]
        rk_de = [int(i) for i in np.argsort(-de)][:10]
        cand, _ = rrf([rk_bm, rk_de])
        cand = cand[:8]
        if latest: cand = self.prefer_latest(cand)
        if rerank:
            rs = self.rer.score(q, [KBT[i] for i in cand])
            cand = [cand[j] for j in np.argsort(-rs)]
        return cand[:k]

    @staticmethod
    def build_prompt(question, ids):
        ctx = "\n".join(f"[{n}] ({KB[i][1]}, hal. {KB[i][2]}) {KBT[i]}" for n, i in enumerate(ids, 1))
        return ("Kamu adalah Chatbot UNM.\n"
                "Gunakan HANYA informasi dari Konteks di bawah ini untuk menjawab.\n"
                f"Jika jawaban tidak ada di Konteks, katakan: '{REFUSAL}'\n"
                "Jangan menambahkan informasi dari pengetahuanmu sendiri. Selalu sebutkan sumbernya di akhir jawaban.\n\n"
                f"Konteks:\n{ctx}\n\nPertanyaan: {question}\nJawaban:")

    def generate(self, question, ids, min_overlap=0.2):
        if self.use_llm and os.environ.get("OPENAI_API_KEY"):
            try:
                from openai import OpenAI
                r = OpenAI().chat.completions.create(model=OPENAI_MODEL, temperature=0,
                                                     messages=[{"role": "user", "content": self.build_prompt(question, ids)}])
                return r.choices[0].message.content.strip(), "LLM:" + OPENAI_MODEL
            except Exception as e:
                print(f"[peringatan] panggilan LLM gagal ({type(e).__name__}); memakai generator ekstraktif.", file=sys.stderr)
        qt = content(question)
        sc = [(len(qt & content(KBT[i])) / max(1, len(qt)), i) for i in ids]
        best = max(sc, default=(0, None))
        if best[0] < min_overlap:
            return REFUSAL, "ekstraktif"
        pick = [i for s, i in sc if s >= 0.5 * best[0] and s >= min_overlap]
        sumber = "; ".join(f"{KB[i][1]} hal. {KB[i][2]}" for i in pick)
        return " ".join(KBT[i] for i in pick) + f" (Sumber: {sumber})", "ekstraktif"

    def ask(self, question, k=3, latest=True, rerank=True, rewrite=False, show_prompt=False, quiet=False):
        ids = self.retrieve(question, k=k, latest=latest, rerank=rerank, rewrite=rewrite)
        if show_prompt: print("\n--- PROMPT ---\n" + self.build_prompt(question, ids) + "\n--------------")
        ans, mode = self.generate(question, ids)
        if not quiet:
            print("Chunk diambil:")
            for i in ids: print(f"   [{i+1:>2}] {KB[i][1]} hal.{KB[i][2]} ({KB[i][3]}): {KBT[i][:70]}...")
            print(f"Jawaban ({mode}):\n   {ans}")
        return ids, ans, mode

    def info(self):
        return f"Embedding : {self.emb.kind}\nReranker  : {self.rer.kind}\nGenerator : " + \
               ("LLM " + OPENAI_MODEL if (self.use_llm and os.environ.get("OPENAI_API_KEY")) else "ekstraktif (tanpa LLM)")


# ----------------------------------------------------------------------------------------------
# EVALUASI (heuristik kasar; BUKAN pengganti RAGAS yang memakai LLM sebagai penilai)
# ----------------------------------------------------------------------------------------------
def faith_heur(ans, ids):
    """Faithfulness heuristik: kalimat jawaban yang >= 80% kata isinya ada di konteks. Penolakan -> NaN."""
    if REFUSAL in ans: return float("nan")
    ctx = set().union(*[set(tok(KBT[i])) for i in ids]) if ids else set()
    sents = [s for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\(Sumber:.*?\)", "", ans)) if s.strip()]
    ok = sum(1 for s in sents if (lambda c: not c or len(c & ctx) / len(c) >= 0.8)(content(s)))
    return ok / len(sents) if sents else float("nan")


def run_eval(bot, csv_path="hasil_tugas14.csv"):
    print(bot.info(), "\n")
    rows = []
    for n, (q, gold, kw) in enumerate(TEST, 1):
        ids, ans, mode = bot.ask(q, quiet=True)
        got, g = {i + 1 for i in ids}, set(gold)
        rows.append(dict(no=n, pertanyaan=q, chunk_diambil=sorted(got), gold=gold,
                         ctx_precision=round(len(got & g) / len(got), 2) if got else 0.0,
                         ctx_recall=round(len(got & g) / len(g), 2) if g else float("nan"),
                         jawaban_benar=all(k in ans.lower() for k in kw),
                         faithfulness_heur=round(faith_heur(ans, ids), 2), mode=mode, jawaban=ans))
    print(f"{'No':>2} {'CP':>5} {'CR':>5} {'Benar':>6} {'Faith':>6}  Pertanyaan")
    for r in rows:
        print(f"{r['no']:>2} {r['ctx_precision']:>5.2f} {r['ctx_recall']:>5.2f} {str(r['jawaban_benar']):>6} {r['faithfulness_heur']:>6.2f}  {r['pertanyaan']}")
    cp = np.mean([r["ctx_precision"] for r in rows])
    cr = np.nanmean([r["ctx_recall"] for r in rows])
    benar = sum(r["jawaban_benar"] for r in rows)
    print(f"\nRata-rata Context Precision = {cp:.2f} | Context Recall (yang berjawab) = {cr:.2f} | jawaban benar = {benar}/{len(rows)}")
    print("Catatan: Context Precision maksimum 0,33 bila hanya 1 chunk gold pada Top-3 (struktural).")
    print("\nPertanyaan yang gagal:")
    for r in rows:
        if not r["jawaban_benar"]:
            print(f"- Q{r['no']}: {r['pertanyaan']}\n    chunk {r['chunk_diambil']}, gold {r['gold']}\n    jawaban: {r['jawaban'][:150]}")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["no", "pertanyaan", "jawaban", "ctx_precision", "ctx_recall", "faithfulness_heur",
                    "faithful_manual_0_1", "relevan_manual_0_1", "catatan"])
        for r in rows:
            w.writerow([r["no"], r["pertanyaan"], r["jawaban"], r["ctx_precision"], r["ctx_recall"], r["faithfulness_heur"], "", "", ""])
    print(f"\nDisimpan: {csv_path} (isi kolom *_manual untuk evaluasi manual)")


# ----------------------------------------------------------------------------------------------
# DEMO & MODE INTERAKTIF
# ----------------------------------------------------------------------------------------------
def header(t): print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


def run_demo(bot):
    print(bot.info())
    header("1. SEBELUM vs SESUDAH RAG: 'Apa saja syarat wisuda di UNM?'")
    print("SEBELUM RAG (contoh generik ditulis tangan, BUKAN keluaran model):\n   Syarat wisuda umumnya: lulus seluruh mata kuliah, membayar UKT, dan mengumpulkan skripsi. [tanpa sumber]\n")
    print("SESUDAH RAG:"); bot.ask("Apa saja syarat wisuda di UNM?")
    header("2. FILTER TAHUN: 'Berapa biaya wisuda sekarang?'")
    print(">> TANPA filter tahun (dokumen 2019 ikut terambil):"); bot.ask("Berapa biaya wisuda sekarang?", k=2, latest=False)
    print("\n>> DENGAN filter tahun terbaru:"); bot.ask("Berapa biaya wisuda sekarang?", k=2, latest=True)
    header("3. PERTANYAAN DI LUAR DOKUMEN (harus menolak): 'Di mana lokasi gedung rektorat?'")
    bot.ask("Di mana lokasi gedung rektorat?")
    header("4. QUERY REWRITING: 'KRS telat gimana?'")
    print(">> Tanpa rewriting:"); bot.ask("KRS telat gimana?", rerank=False)
    print("\n>> Dengan rewriting ->", bot.rewrite("KRS telat gimana?")); bot.ask("KRS telat gimana?", rerank=False, rewrite=True)
    header("5. KASUS BERHITUNG: 'Berapa denda jika KRS telat tiga hari?' (jawaban benar: 3 x Rp 50.000 = Rp 150.000)")
    bot.ask("Berapa denda jika KRS telat tiga hari?")
    if "ekstraktif" in bot.generate("x", [])[1] or True:
        print("   (Generator ekstraktif hanya menyalin kalimat, tidak berhitung. LLM asli diperlukan untuk Rp 150.000.)")


def run_chat(bot, args):
    print("Chatbot UNM (RAG mini, DATA SIMULASI). Ketik 'keluar' untuk berhenti, 'info' untuk melihat komponen.\n" + bot.info() + "\n")
    while True:
        try:
            q = input("Anda   > ").strip()
        except (EOFError, KeyboardInterrupt):
            print(); break
        if not q: continue
        if q.lower() in {"keluar", "exit", "quit"}: break
        if q.lower() == "info": print(bot.info()); continue
        bot.ask(q, k=args.k, show_prompt=args.show_prompt)
        print()


def main():
    ap = argparse.ArgumentParser(description="Chatbot RAG UNM Mini (data simulasi)")
    ap.add_argument("--ask", help="ajukan satu pertanyaan lalu keluar")
    ap.add_argument("--demo", action="store_true", help="jalankan urutan contoh untuk video demo")
    ap.add_argument("--eval", action="store_true", help="evaluasi 10 pertanyaan dan simpan CSV")
    ap.add_argument("--no-llm", action="store_true", help="paksa generator ekstraktif walau OPENAI_API_KEY ada")
    ap.add_argument("--show-prompt", action="store_true", help="cetak prompt RAG")
    ap.add_argument("--k", type=int, default=3, help="jumlah chunk konteks (default 3)")
    ap.add_argument("--csv", default="hasil_tugas14.csv", help="nama berkas CSV evaluasi")
    args = ap.parse_args()

    bot = RAGChatbot(use_llm=not args.no_llm)
    if args.eval: run_eval(bot, args.csv)
    elif args.demo: run_demo(bot)
    elif args.ask:
        print(bot.info() + "\n"); bot.ask(args.ask, k=args.k, show_prompt=args.show_prompt)
    else: run_chat(bot, args)


if __name__ == "__main__":
    main()