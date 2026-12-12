import json
import math
import os
import re
import time
import urllib.request
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from google import genai
    GENAI_TERSEDIA = True
except ImportError:
    GENAI_TERSEDIA = False

STOPWORDS = {
    "yang", "di", "ke", "dari", "dan", "untuk", "pada", "dengan", "dalam",
    "adalah", "itu", "ini", "oleh", "sebagai", "agar", "juga", "para",
    "akan", "telah", "saat", "bagi", "atau", "serta", "dapat", "secara",
    "apa", "bagaimana", "berapa", "kapan", "dimana", "saja", "apakah", "bisa"
}

# 20 dokumen layanan akademik dan kemahasiswaan UNM (korpus mini RAG)
DOKUMEN_UNM = [
    {
        "id": "D01",
        "sumber": "Panduan Wisuda UNM 2026",
        "hal": 1,
        "isi": (
            "Wisuda Universitas Negeri Makassar tahun 2026 diselenggarakan tiga periode dalam setahun, "
            "yaitu bulan Maret, Juli, dan November bertempat di Pelataran Menara Pinisi. "
            "Pendaftaran peserta tiap periode ditutup dua minggu sebelum pelaksanaan gladi bersih "
            "dan seluruh pengumuman jadwal resmi dipublikasikan melalui portal akademik universitas."
        ),
    },
    {
        "id": "D02",
        "sumber": "Panduan Wisuda UNM 2026",
        "hal": 3,
        "isi": (
            "Syarat pendaftaran wisuda UNM mewajibkan calon lulusan melakukan upload artikel ilmiah hasil skripsi "
            "ke jurnal terakreditasi SINTA atau repositori resmi kampus. "
            "Mahasiswa wajib melampirkan bukti unggah atau Letter of Acceptance (LoA) yang sah "
            "pada saat verifikasi berkas wisuda di bagian akademik fakultas."
        ),
    },
    {
        "id": "D03",
        "sumber": "Panduan Wisuda UNM 2026",
        "hal": 3,
        "isi": (
            "Syarat administrasi pendaftaran wisuda UNM berikutnya adalah mengurus surat keterangan bebas pustaka "
            "dari UPT Perpustakaan UNM dan perpustakaan fakultas masing-masing. "
            "Surat bebas pustaka diterbitkan apabila mahasiswa tidak memiliki tanggungan pinjaman buku, "
            "denda keterlambatan, serta telah menyerahkan salinan digital skripsi."
        ),
    },
    {
        "id": "D04",
        "sumber": "Panduan Wisuda UNM 2026",
        "hal": 3,
        "isi": (
            "Mahasiswa tingkat akhir yang mendaftar wisuda UNM diwajibkan mengisi formulir tracer study "
            "secara daring melalui portal alumni resmi kampus. "
            "Bukti pengisian tracer study harus dicetak dan diunggah bersama dokumen pendaftaran wisuda "
            "sebagai syarat penerbitan nomor urut wisudawan."
        ),
    },
    {
        "id": "D05",
        "sumber": "Panduan Wisuda UNM 2026",
        "hal": 5,
        "isi": (
            "Pengambilan toga dan perlengkapan wisuda dilayani di bagian kemahasiswaan fakultas masing-masing "
            "paling lambat tiga hari sebelum pelaksanaan gladi bersih. "
            "Calon wisudawan wajib menunjukkan bukti pendaftaran yang telah diverifikasi serta kartu identitas mahasiswa."
        ),
    },
    {
        "id": "D06",
        "sumber": "Pedoman Akademik UNM",
        "hal": 12,
        "isi": (
            "Pengisian Kartu Rencana Studi (KRS) dilakukan secara daring melalui portal SIAKAD UNM "
            "setelah mahasiswa melunasi pembayaran UKT semester berjalan. "
            "Daftar mata kuliah yang diprogramkan wajib dikonsultasikan dan disetujui oleh Dosen Penasihat Akademik "
            "sebelum batas waktu penutupan masa KRS berakhir."
        ),
    },
    {
        "id": "D07",
        "sumber": "Pedoman Akademik UNM",
        "hal": 15,
        "isi": (
            "Batas maksimal beban studi mahasiswa program sarjana adalah 24 SKS bagi peraih Indeks Prestasi Semester "
            "(IPS) minimal 3,00 pada semester sebelumnya. Mahasiswa dengan IPS antara 2,50 hingga 2,99 dapat mengambil "
            "maksimal 21 SKS, sedangkan IPS di bawah 2,00 dibatasi maksimal 15 SKS."
        ),
    },
    {
        "id": "D08",
        "sumber": "Pedoman Akademik UNM",
        "hal": 21,
        "isi": (
            "Mahasiswa diperbolehkan mengajukan cuti akademik maksimal dua semester selama masa studi "
            "setelah menempuh minimal dua semester aktif berturut-turut. "
            "Permohonan cuti diajukan secara tertulis sebelum masa pengisian KRS berakhir "
            "dengan syarat tidak memiliki tunggakan administrasi maupun akademik."
        ),
    },
    {
        "id": "D09",
        "sumber": "Pedoman Akademik UNM",
        "hal": 28,
        "isi": (
            "Syarat mengikuti seminar atau ujian proposal skripsi adalah telah melulusi minimal 110 SKS, "
            "lulus mata kuliah Metodologi Penelitian, serta memperoleh persetujuan tertulis dari dosen pembimbing. "
            "Naskah proposal wajib diserahkan ke program studi paling lambat lima hari kerja sebelum jadwal ujian."
        ),
    },
    {
        "id": "D10",
        "sumber": "Pedoman Akademik UNM",
        "hal": 31,
        "isi": (
            "Ujian tutup atau munaqasyah skripsi dilaksanakan di hadapan tim penguji setelah mahasiswa "
            "menyelesaikan seluruh revisi seminar hasil dan memenuhi ketentuan publikasi ilmiah. "
            "Mahasiswa juga wajib melampirkan transkrip nilai sementara yang telah disahkan oleh ketua program studi."
        ),
    },
    {
        "id": "D11",
        "sumber": "Panduan Keuangan & UKT UNM",
        "hal": 4,
        "isi": (
            "Pembayaran Uang Kuliah Tunggal (UKT) UNM dilakukan melalui bank mitra resmi menggunakan "
            "nomor virtual account mahasiswa sesuai jadwal kalender akademik. "
            "Status pembayaran akan terverifikasi otomatis di portal SIAKAD paling lambat 1x24 jam setelah transaksi."
        ),
    },
    {
        "id": "D12",
        "sumber": "Panduan Keuangan & UKT UNM",
        "hal": 7,
        "isi": (
            "Mahasiswa yang mengalami penurunan kemampuan ekonomi keluarga dapat mengajukan keringanan "
            "atau banding penurunan golongan UKT pada periode yang ditetapkan universitas. "
            "Berkas pengajuan meliputi surat keterangan penghasilan orang tua, rekening listrik terakhir, dan kartu keluarga."
        ),
    },
    {
        "id": "D13",
        "sumber": "Panduan Layanan Kemahasiswaan",
        "hal": 6,
        "isi": (
            "Program Beasiswa KIP Kuliah dan Beasiswa Prestasi Akademik dibuka melalui portal kemahasiswaan UNM "
            "pada awal semester ganjil. Pelamar beasiswa prestasi wajib memiliki IPK minimal 3,00 "
            "serta melampirkan bukti keaktifan organisasi atau sertifikat prestasi tingkat regional maupun nasional."
        ),
    },
    {
        "id": "D14",
        "sumber": "Panduan KKN UNM",
        "hal": 2,
        "isi": (
            "Kuliah Kerja Nyata (KKN) Reguler dan KKN Terpadu UNM dapat diprogramkan oleh mahasiswa "
            "yang telah melulusi minimal 100 SKS dan berstatus aktif pada semester berjalan. "
            "Pendaftaran peserta dilakukan secara daring melalui portal resmi LP2M UNM sesuai jadwal pembukaan."
        ),
    },
    {
        "id": "D15",
        "sumber": "Panduan MBKM UNM",
        "hal": 5,
        "isi": (
            "Program Magang dan Studi Independen Bersertifikat (MSIB) serta Pertukaran Mahasiswa Merdeka "
            "dapat dikonversi hingga maksimal 20 SKS per semester. "
            "Daftar mata kuliah konversi harus disepakati bersama koordinator program studi sebelum kegiatan dimulai."
        ),
    },
    {
        "id": "D16",
        "sumber": "Panduan UPT Perpustakaan UNM",
        "hal": 3,
        "isi": (
            "Layanan sirkulasi dan peminjaman buku di UPT Perpustakaan UNM buka setiap Senin hingga Jumat "
            "pukul 08.00 sampai 16.00 WITA. Setiap mahasiswa berhak meminjam maksimal tiga eksemplar buku "
            "selama tujuh hari dan dapat diperpanjang satu kali secara daring."
        ),
    },
    {
        "id": "D17",
        "sumber": "Panduan UPT Perpustakaan UNM",
        "hal": 6,
        "isi": (
            "Akses jurnal internasional berlangganan dan repositori skripsi digital UNM dapat dimanfaatkan mahasiswa "
            "secara gratis melalui jaringan internet kampus atau login menggunakan akun Single Sign-On (SSO) dari luar kampus."
        ),
    },
    {
        "id": "D18",
        "sumber": "Panduan Layanan TIK UNM",
        "hal": 2,
        "isi": (
            "Aktivasi akun baru serta pemulihan kata sandi akun Single Sign-On (SSO) dan email resmi mahasiswa UNM "
            "dilayani melalui portal helpdesk UPT TIK UNM. "
            "Pemohon wajib melampirkan foto Kartu Tanda Mahasiswa (KTM) yang masih berlaku untuk verifikasi identitas."
        ),
    },
    {
        "id": "D19",
        "sumber": "Panduan Layanan TIK UNM",
        "hal": 5,
        "isi": (
            "Mahasiswa yang mengalami kendala login atau mata kuliah tidak muncul pada LMS SYAM-OK "
            "dapat melapor ke admin program studi atau helpdesk UPT TIK. "
            "Laporan kendala harus menyertakan NIM, nama lengkap, serta kode kelas mata kuliah terkait."
        ),
    },
    {
        "id": "D20",
        "sumber": "Panduan Bahasa & Sertifikasi UNM",
        "hal": 4,
        "isi": (
            "Sertifikat kemampuan bahasa Inggris berupa TOEFL atau English Proficiency Test (EPT) "
            "dari Pusat Bahasa UNM merupakan salah satu berkas kelengkapan ujian tutup skripsi. "
            "Pendaftaran jadwal tes dilakukan daring melalui laman Pusat Bahasa UNM dengan batas skor sesuai ketentuan fakultas."
        ),
    },
]

# 10 pertanyaan uji: 8 in-scope (termasuk multi-dokumen & parafrasa) + 2 out-of-scope (anti-halusinasi)
PERTANYAAN_UJI = [
    ("Q01", "Apa saja syarat pendaftaran wisuda di UNM tahun 2026?", ["D02", "D03", "D04"]),
    ("Q02", "Kapan jadwal dan di mana lokasi pelaksanaan wisuda UNM 2026?", ["D01"]),
    ("Q03", "Bagaimana alur mengisi KRS di portal SIAKAD UNM?", ["D06"]),
    ("Q04", "Berapa maksimal SKS yang boleh diambil jika IPS di atas 3,00?", ["D07"]),
    ("Q05", "Apa syarat ikut seminar proposal skripsi dan kapan naskah dikumpulkan?", ["D09"]),
    ("Q06", "Bagaimana cara mengajukan keringanan atau turun golongan biaya UKT?", ["D12"]),
    ("Q07", "Minimal lulus berapa SKS untuk ikut KKN dan daftarnya lewat mana?", ["D14"]),
    ("Q08", "Saya lupa sandi akun SSO dan mata kuliah hilang di SYAM-OK, lapor ke mana?", ["D18", "D19"]),
    ("Q09", "Berapa tarif parkir motor harian di area Menara Pinisi UNM?", []),
    ("Q10", "Siapa nama rektor UNM yang menjabat pada tahun 1980?", []),
]


def tokenize(teks):
    return [t for t in re.findall(r"\w+", teks.lower()) if t not in STOPWORDS]


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(min(float(x), 60.0), -60.0)))


def buat_chunks(dokumen_list, ukuran_kata=32, overlap=8):
    # Pecah dokumen menjadi potongan (chunk) dengan overlap sambil menjaga metadata sumber
    chunks = []
    for doc in dokumen_list:
        kata = doc["isi"].split()
        if len(kata) <= ukuran_kata:
            chunks.append({
                "chunk_id": f"{doc['id']}_C1",
                "doc_id": doc["id"],
                "sumber": doc["sumber"],
                "hal": doc["hal"],
                "isi": doc["isi"],
            })
            continue

        start = 0
        nomor = 1
        while start < len(kata):
            potongan = " ".join(kata[start:start + ukuran_kata])
            chunks.append({
                "chunk_id": f"{doc['id']}_C{nomor}",
                "doc_id": doc["id"],
                "sumber": doc["sumber"],
                "hal": doc["hal"],
                "isi": potongan,
            })
            if start + ukuran_kata >= len(kata):
                break
            start += ukuran_kata - overlap
            nomor += 1
    return chunks


class ChatbotRAGUNM:
    def __init__(self, dokumen_list, ukuran_kata=32, overlap=8, threshold_prob=0.15):
        self.dokumen = dokumen_list
        self.doc_map = {d["id"]: d for d in dokumen_list}
        self.chunks = buat_chunks(dokumen_list, ukuran_kata=ukuran_kata, overlap=overlap)
        self.chunk_ids = [c["chunk_id"] for c in self.chunks]
        self.chunk_map = {c["chunk_id"]: c for c in self.chunks}
        self.teks_chunks = [c["isi"] for c in self.chunks]
        self.threshold_prob = threshold_prob

        # BM25 memakai token bersih; Dense & Reranker memakai teks natural agar konteks kalimat utuh
        self.bm25 = BM25Okapi([tokenize(t) for t in self.teks_chunks], k1=1.2, b=0.75)
        self.bi_encoder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        self.reranker = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
        self.chunk_emb = self.bi_encoder.encode(self.teks_chunks, normalize_embeddings=True)

        self.gemini_key = os.getenv("GEMINI_API_KEY")
        self.ollama_model = os.getenv("OLLAMA_MODEL")
        self.client = genai.Client(api_key=self.gemini_key) if (GENAI_TERSEDIA and self.gemini_key) else None

    @property
    def mode_generation(self):
        if self.client is not None:
            return "Gemini API (gemini-2.5-flash)"
        if self.ollama_model:
            return f"Ollama Lokal ({self.ollama_model})"
        return "Ekstraktif Grounded (Lokal)"

    def retrieve_detail(self, query, k_rrf=60, top_k_kandidat=10, top_k_final=3):
        t0 = time.perf_counter()

        # 1. BM25 (sparse)
        skor_bm25 = self.bm25.get_scores(tokenize(query))
        rank_bm25 = [self.chunk_ids[i] for i in np.argsort(skor_bm25)[::-1] if skor_bm25[i] > 0]

        # 2. Dense Retrieval (Sentence-Transformer + Cosine Similarity)
        q_emb = self.bi_encoder.encode([query], normalize_embeddings=True)
        skor_dense = cosine_similarity(q_emb, self.chunk_emb)[0]
        rank_dense = [self.chunk_ids[i] for i in np.argsort(skor_dense)[::-1]]

        # 3. Hybrid Fusion (Reciprocal Rank Fusion)
        skor_rrf = {cid: 0.0 for cid in self.chunk_ids}
        for daftar in (rank_bm25, rank_dense):
            for pos, cid in enumerate(daftar, 1):
                skor_rrf[cid] += 1.0 / (k_rrf + pos)

        kandidat_cid = sorted(skor_rrf, key=skor_rrf.get, reverse=True)[:top_k_kandidat]

        # 4. Cross-Encoder Reranking + Parent-Document deduplication agar Top-3 utuh dan beragam
        pasangan = [(query, self.chunk_map[cid]["isi"]) for cid in kandidat_cid]
        logits = self.reranker.predict(pasangan)
        urutan = np.argsort(logits)[::-1]

        hasil_rerank = []
        doc_terpakai = set()
        for idx in urutan:
            cid = kandidat_cid[idx]
            doc_id = self.chunk_map[cid]["doc_id"]
            if doc_id in doc_terpakai:
                continue
            doc_terpakai.add(doc_id)
            hasil_rerank.append({
                "doc": self.doc_map[doc_id],
                "chunk_id": cid,
                "logit": float(logits[idx]),
                "prob": sigmoid(logits[idx]),
            })
            if len(hasil_rerank) == top_k_final:
                break

        waktu_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "bm25_docs": list(dict.fromkeys(self.chunk_map[c]["doc_id"] for c in rank_bm25)),
            "dense_docs": list(dict.fromkeys(self.chunk_map[c]["doc_id"] for c in rank_dense)),
            "rerank": hasil_rerank,
            "waktu_ms": waktu_ms,
        }

    def bangun_prompt(self, query, hasil_rerank):
        konteks = "\n".join(
            f"- [{item['doc']['id']} | {item['doc']['sumber']}, Hal. {item['doc']['hal']}] {item['doc']['isi']}"
            for item in hasil_rerank
        )
        return (
            "Anda adalah asisten informasi akademik Universitas Negeri Makassar (UNM).\n"
            "Aturan wajib:\n"
            "1. Jawab pertanyaan hanya menggunakan fakta dari Konteks di bawah ini.\n"
            "2. Cantumkan sitasi sumber dan halaman pada akhir setiap poin atau jawaban, "
            "misalnya [Panduan Wisuda UNM 2026, Hal. 3].\n"
            "3. Jangan mengarang angka, jadwal, atau kebijakan yang tidak tertulis di Konteks.\n"
            "4. Jika jawaban tidak tersedia dalam Konteks, balas persis: "
            "'Maaf, informasi tersebut tidak tersedia pada dokumen resmi UNM yang saya miliki.'\n\n"
            f"Konteks:\n{konteks}\n\n"
            f"Pertanyaan: {query}\nJawaban:"
        )

    def _panggil_ollama(self, prompt):
        payload = json.dumps({
            "model": self.ollama_model,
            "prompt": prompt,
            "stream": False,
        }).encode("utf-8")
        req = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data.get("response", "").strip()

    def _jawab_ekstraktif(self, relevan):
        prob_tertinggi = relevan[0]["prob"]
        terpilih = [
            item for item in relevan
            if item["prob"] >= max(self.threshold_prob, prob_tertinggi * 0.45)
        ]
        baris = [
            f"- {item['doc']['isi']} [{item['doc']['sumber']}, Hal. {item['doc']['hal']}]"
            for item in terpilih
        ]
        return "Berdasarkan dokumen resmi UNM:\n" + "\n".join(baris)

    def generate(self, query, hasil_rerank):
        t0 = time.perf_counter()
        penolakan = "Maaf, informasi tersebut tidak tersedia pada dokumen resmi UNM yang saya miliki."

        # Gerbang anti-halusinasi berbasis probabilitas Cross-Encoder
        relevan = [item for item in hasil_rerank if item["prob"] >= self.threshold_prob]
        if not relevan:
            return penolakan, "", (time.perf_counter() - t0) * 1000.0

        prompt = self.bangun_prompt(query, relevan)
        jawaban = None

        if self.client is not None:
            try:
                resp = self.client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                )
                jawaban = (resp.text or "").strip()
            except Exception as err:
                print(f"[Peringatan Gemini API: {err}; beralih ke mode ekstraktif]")
        elif self.ollama_model:
            try:
                jawaban = self._panggil_ollama(prompt)
            except Exception as err:
                print(f"[Peringatan Ollama: {err}; beralih ke mode ekstraktif]")

        if not jawaban:
            jawaban = self._jawab_ekstraktif(relevan)

        waktu_ms = (time.perf_counter() - t0) * 1000.0
        return jawaban, prompt, waktu_ms

    def jawab_sebelum_rag(self, query):
        # Pembanding jawaban generik tanpa konteks dokumen (selaras studi kasus Pertemuan 14)
        if self.client is not None:
            try:
                resp = self.client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=f"Jawab singkat secara umum tanpa mengakses dokumen kampus: {query}",
                )
                return (resp.text or "").strip()
            except Exception:
                pass
        return (
            "Secara umum di perguruan tinggi, mahasiswa cukup lulus seluruh mata kuliah, "
            "melunasi biaya UKT, dan mengumpulkan skripsi ke fakultas "
            "(tanpa detail syarat khusus UNM maupun sitasi dokumen)."
        )

    def tanya(self, query, top_k=3):
        ret = self.retrieve_detail(query, top_k_final=top_k)
        jawaban, prompt, gen_ms = self.generate(query, ret["rerank"])
        return {
            "query": query,
            "jawaban": jawaban,
            "prompt": prompt,
            "retrieval": ret,
            "gen_ms": gen_ms,
        }


def recall_at_k(ranked_docs, target_docs, k=3):
    if not target_docs:
        return None
    return sum(1 for d in ranked_docs[:k] if d in target_docs) / len(target_docs)


def mrr_score(ranked_docs, target_docs):
    if not target_docs:
        return None
    for pos, d in enumerate(ranked_docs, 1):
        if d in target_docs:
            return 1.0 / pos
    return 0.0


def jalankan_uji_10_pertanyaan(bot):
    print(f"\nKorpus         : {len(bot.dokumen)} dokumen -> {len(bot.chunks)} chunks")
    print(f"Mode Generation: {bot.mode_generation}\n")

    metrik = {
        "BM25": {"r3": [], "mrr": []},
        "Dense": {"r3": [], "mrr": []},
        "Hybrid + Rerank": {"r3": [], "mrr": []},
    }
    oos_benar = 0
    oos_total = 0
    log_hasil = []

    for qid, q, target in PERTANYAAN_UJI:
        res = bot.tanya(q, top_k=3)
        ret = res["retrieval"]
        rerank_docs = [item["doc"]["id"] for item in ret["rerank"]]

        if target:
            for nama, daftar in [
                ("BM25", ret["bm25_docs"]),
                ("Dense", ret["dense_docs"]),
                ("Hybrid + Rerank", rerank_docs),
            ]:
                metrik[nama]["r3"].append(recall_at_k(daftar, target, k=3))
                metrik[nama]["mrr"].append(mrr_score(daftar, target))
        else:
            oos_total += 1
            if "tidak tersedia" in res["jawaban"].lower():
                oos_benar += 1

        top_info = [f"{item['doc']['id']}(p={item['prob']:.2f})" for item in ret["rerank"]]
        print(f"{qid}: {q}")
        print(f"  Target       : {target if target else 'Out-of-scope (harus menolak)'}")
        print(f"  Top-3 Rerank : {top_info} | Retrieval: {ret['waktu_ms']:.1f} ms | Gen: {res['gen_ms']:.1f} ms")
        print(f"  Jawaban      : {res['jawaban']}\n")

        log_hasil.append((qid, q, target, top_info, res["jawaban"]))

    print("Ringkasan Evaluasi Retrieval (8 Pertanyaan In-Scope):")
    print(f"{'Metode':<18} | {'Recall@3':>8} | {'MRR':>8}")
    print("-" * 40)
    for nama in ("BM25", "Dense", "Hybrid + Rerank"):
        print(f"{nama:<18} | {np.mean(metrik[nama]['r3']):>8.4f} | {np.mean(metrik[nama]['mrr']):>8.4f}")
    print(f"Akurasi Penolakan Out-of-Scope (Q09-Q10): {oos_benar}/{oos_total}\n")
    return log_hasil


def _baca_skor(label, default=5):
    nilai = input(f"  {label} (1-5) [{default}]: ").strip()
    if nilai.isdigit() and 1 <= int(nilai) <= 5:
        return int(nilai)
    return default


def jalankan_evaluasi_manual(log_hasil):
    print("\nInput Evaluasi Manual (Faithfulness, Relevance, Sitasi):")
    baris_tabel = []
    f_list, r_list, s_list = [], [], []

    for qid, q, target, top_info, jawaban in log_hasil:
        print(f"\n{qid}: {q}")
        print(f"  Top-3   : {top_info}")
        print(f"  Jawaban : {jawaban}")

        f_val = _baca_skor("Faithfulness", default=5)
        r_val = _baca_skor("Relevance   ", default=5)
        default_s = "-" if not target else "Y"
        s_in = input(f"  Sitasi tepat (Y/T/-) [{default_s}]: ").strip().upper() or default_s

        f_list.append(f_val)
        r_list.append(r_val)
        if s_in in ("Y", "T"):
            s_list.append(1 if s_in == "Y" else 0)
        baris_tabel.append((qid, q[:48], ", ".join(top_info), f_val, r_val, s_in))

    print("\nTabel Rekap Evaluasi Manual (siap salin ke laporan PDF):")
    print("| ID | Pertanyaan | Top-3 Rerank | Faithfulness | Relevance | Sitasi |")
    print("| :---: | :--- | :--- | :---: | :---: | :---: |")
    for row in baris_tabel:
        print(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]}/5 | {row[4]}/5 | {row[5]} |")

    sitasi_pct = (np.mean(s_list) * 100) if s_list else 0.0
    print(
        f"\nRata-rata Faithfulness: {np.mean(f_list):.2f}/5 | "
        f"Relevance: {np.mean(r_list):.2f}/5 | Ketepatan Sitasi: {sitasi_pct:.1f}%"
    )


def mode_interaktif(bot):
    print("\nMode Demo Interaktif Chatbot RAG UNM")
    print("Perintah: ketik pertanyaan bebas, 'banding' untuk Sebelum vs Sesudah RAG, atau 'keluar'.")
    while True:
        q = input("\nMahasiswa: ").strip()
        if not q or q.lower() in {"keluar", "exit", "quit"}:
            break

        if q.lower() == "banding":
            q_demo = input("Pertanyaan pembanding [Syarat wisuda UNM 2026]: ").strip()
            q_demo = q_demo or "Apa saja syarat pendaftaran wisuda di UNM tahun 2026?"
            print("\n[SEBELUM RAG]")
            print(bot.jawab_sebelum_rag(q_demo))
            res = bot.tanya(q_demo, top_k=3)
            print("\n[SESUDAH RAG - Hybrid + Rerank]")
            print(res["jawaban"])
            continue

        res = bot.tanya(q, top_k=3)
        ret = res["retrieval"]
        konteks = " | ".join(
            f"{it['doc']['id']} ({it['doc']['sumber']} Hal. {it['doc']['hal']}, p={it['prob']:.2f})"
            for it in ret["rerank"]
        )
        print(f"Konteks ({ret['waktu_ms']:.1f} ms): {konteks}")
        print(f"Chatbot ({res['gen_ms']:.1f} ms):\n{res['jawaban']}")


if __name__ == "__main__":
    chatbot = ChatbotRAGUNM(DOKUMEN_UNM, ukuran_kata=32, overlap=8, threshold_prob=0.15)
    log = jalankan_uji_10_pertanyaan(chatbot)

    if input("Lanjut ke evaluasi manual sekarang? (y/n) [n]: ").strip().lower() == "y":
        jalankan_evaluasi_manual(log)

    mode_interaktif(chatbot)