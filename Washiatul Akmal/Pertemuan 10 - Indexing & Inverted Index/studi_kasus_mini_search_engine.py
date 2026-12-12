import os
import re
import time
from collections import defaultdict
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    SASTRAWI_TERSEDIA = True
except ImportError:
    SASTRAWI_TERSEDIA = False


# 1. Pembuatan & Pembacaan 100 File Teks Artikel Berita
def buat_koleksi_berita(folder="dokumen_berita"):
    os.makedirs(folder, exist_ok=True)

    berita_per_topik = {
        "teknologi": [
            "Pengembangan kecerdasan buatan di Indonesia semakin pesat untuk mendukung layanan publik berbasis data.",
            "Perusahaan teknologi lokal meluncurkan aplikasi pembayaran digital guna mempercepat transaksi UMKM.",
            "Keamanan siber menjadi perhatian utama setelah meningkatnya serangan peretasan pada server instansi.",
            "Pemanfaatan jaringan 5G mulai diperluas ke kawasan industri dan kampus di berbagai kota besar.",
            "Peneliti mengembangkan sistem deteksi penipuan transaksi menggunakan pembelajaran mesin secara waktu nyata.",
            "Komputasi awan membantu perusahaan rintisan menekan biaya infrastruktur server dan penyimpanan data.",
            "Perangkat internet of things dipasang di lahan pertanian untuk memantau kelembapan tanah secara otomatis.",
            "Kecerdasan buatan kini dimanfaatkan dalam analisis citra medis untuk membantu diagnosis dokter.",
            "Pemerintah mendorong literasi keamanan siber bagi pelajar dan pegawai layanan administrasi digital.",
            "Inovasi robotika mulai diterapkan pada jalur perakitan pabrik elektronik untuk meningkatkan efisiensi."
        ],
        "ekonomi": [
            "Bank Indonesia menjaga suku bunga acuan untuk mengendalikan inflasi dan stabilitas nilai tukar rupiah.",
            "Pertumbuhan ekonomi nasional kuartal ketiga ditopang oleh konsumsi rumah tangga dan ekspor komoditas.",
            "Pelaku usaha mikro kecil menengah mendapat kemudahan kredit usaha rakyat dengan bunga rendah.",
            "Harga bahan pokok di pasar tradisional terpantau stabil menjelang akhir tahun berkat kelancaran distribusi.",
            "Investasi asing di sektor manufaktur dan hilirisasi nikel meningkat signifikan sepanjang semester ini.",
            "Inflasi pangan berhasil ditekan melalui operasi pasar murah yang digelar di sejumlah daerah.",
            "Ekspor produk perikanan dan perkebunan mencatatkan surplus neraca perdagangan selama tiga bulan berturut.",
            "Indeks saham gabungan menguat seiring optimisme investor terhadap laporan keuangan emiten perbankan.",
            "Digitalisasi pasar tradisional membantu pedagang memperluas jangkauan pembeli melalui pembayaran nontunai.",
            "Kementerian keuangan menyiapkan insentif pajak bagi industri padat karya untuk menjaga daya beli pekerja."
        ],
        "pendidikan": [
            "Universitas negeri di Makassar membuka program beasiswa riset bagi mahasiswa tingkat akhir.",
            "Kurikulum koding dan kecerdasan buatan mulai diperkenalkan kepada guru sekolah menengah kejuruan.",
            "Perpustakaan digital kampus menambahkan ribuan koleksi jurnal ilmiah untuk memudahkan pencarian referensi.",
            "Mahasiswa teknik komputer meraih juara kompetisi robotika tingkat nasional dengan purwarupa otonom.",
            "Pelatihan literasi digital bagi tenaga pendidik digelar guna meningkatkan kualitas pembelajaran daring.",
            "Program magang industri memberi kesempatan mahasiswa mengasah keterampilan praktis sebelum lulus kuliah.",
            "Pemerintah memperluas kuota beasiswa pendidikan tinggi untuk calon mahasiswa dari wilayah terpencil.",
            "Laboratorium komputer sekolah vokasi diperbarui agar selaras dengan kebutuhan industri perangkat lunak.",
            "Penelitian dosen dan mahasiswa difokuskan pada pemecahan masalah lokal di bidang pertanian dan kelautan.",
            "Sistem informasi akademik kampus diperbarui agar proses pengisian kartu rencana studi berjalan lancar."
        ],
        "kesehatan": [
            "Kementerian kesehatan memperluas program imunisasi dasar lengkap bagi balita di seluruh puskesmas.",
            "Dokter mengingatkan masyarakat menjaga pola makan seimbang untuk mencegah penyakit diabetes dan hipertensi.",
            "Rumah sakit daerah menambah fasilitas ruang perawatan intensif dan alat pemeriksaan jantung modern.",
            "Layanan telemedicine memudahkan warga di daerah terpencil berkonsultasi dengan dokter spesialis secara daring.",
            "Pemeriksaan kesehatan gratis digelar di balai warga untuk mendeteksi dini risiko penyakit tidak menular.",
            "Tenaga medis mengimbau warga mewaspadai penyebaran demam berdarah saat memasuki musim penghujan.",
            "Kualitas gizi anak usia dini menjadi prioritas utama dalam upaya menurunkan angka stunting nasional.",
            "Apotek dan rumah sakit menerapkan rekam medis elektronik untuk mempercepat pelayanan pasien.",
            "Olahraga rutin selama tiga puluh menit sehari terbukti membantu menjaga kebugaran jantung dan mental.",
            "Vaksinasi influenza mulai diminati masyarakat sebagai langkah pencegahan infeksi saluran pernapasan."
        ],
        "olahraga": [
            "Timnas sepak bola Indonesia menjalani pemusatan latihan intensif menjelang pertandingan kualifikasi piala dunia.",
            "Atlet bulu tangkis ganda putra melaju ke babak final turnamen internasional setelah menang dua gim.",
            "Stadion utama direnovasi dengan standar pencahayaan dan kualitas rumput terbaru untuk laga internasional.",
            "Kompetisi liga basket nasional musim ini menampilkan banyak pemain muda berbakat dari berbagai daerah.",
            "Pelatih menekankan kedisiplinan taktik dan ketahanan fisik agar skuad tampil konsisten sepanjang pertandingan.",
            "Pebalap sepeda nasional meraih medali emas pada kejuaraan balap jalan raya tingkat Asia Tenggara.",
            "Turnamen futsal antar mahasiswa berlangsung meriah dengan dukungan penuh suporter di gelanggang olahraga.",
            "Atlet angkat besi memulai persiapan jangka panjang guna mempertahankan tradisi medali pada ajang internasional.",
            "Federasi olahraga menggelar pelatihan wasit berlisensi untuk meningkatkan mutu kepemimpinan pertandingan.",
            "Lomba lari maraton kota diikuti ribuan pelari lokal dan mancanegara melintasi kawasan pesisir."
        ],
        "bencana": [
            "Hujan deras disertai angin kencang memicu banjir di beberapa kecamatan dataran rendah sejak dini hari.",
            "Badan meteorologi mengeluarkan peringatan dini cuaca ekstrem untuk wilayah pesisir selatan selama tiga hari.",
            "Tim penyelamat mengevakuasi warga terdampak tanah longsor menuju posko pengungsian yang lebih aman.",
            "Gempa bumi berkekuatan sedang mengguncang wilayah timur namun tidak berpotensi menimbulkan tsunami.",
            "Relawan menyalurkan bantuan logistik dan air bersih bagi korban banjir yang masih bertahan di pengungsian.",
            "Pemerintah daerah membersihkan saluran drainase utama guna mengurangi risiko genangan air saat hujan lebat.",
            "Sistem peringatan dini banjir berbasis sensor ketinggian air sungai mulai dipasang di hulu daerah rawan.",
            "Warga lereng perbukitan diimbau meningkatkan kewaspadaan terhadap retakan tanah pasca hujan berkepanjangan.",
            "Simulasi tanggap darurat gempa digelar di sekolah agar siswa memahami jalur evakuasi yang benar.",
            "Cuaca panas berkepanjangan menyebabkan debit air waduk menyusut di sejumlah sentra pertanian."
        ],
        "transportasi": [
            "Pembangunan jalur kereta api lintas selatan ditargetkan mempercepat mobilitas penumpang dan distribusi barang.",
            "Armada bus listrik mulai dioperasikan di koridor utama perkotaan untuk mengurangi polusi udara.",
            "Pelabuhan kontainer memperluas dermaga agar waktu bongkar muat kapal logistik menjadi lebih singkat.",
            "Bandara internasional menambah jadwal penerbangan langsung menuju destinasi wisata unggulan di Indonesia timur.",
            "Rekayasa lalu lintas dan pelebaran jalan diterapkan untuk mengurai kemacetan pada jam sibuk pagi.",
            "Sistem pembayaran tiket transportasi umum terintegrasi memudahkan penumpang berpindah antar moda angkutan.",
            "Perbaikan jembatan penghubung antar kabupaten selesai tepat waktu sehingga akses hasil panen kembali lancar.",
            "Kementerian perhubungan menyiapkan posko pengamanan arus mudik di terminal, stasiun, dan pelabuhan.",
            "Jalur khusus sepeda dan trotoar ramah pejalan kaki mulai ditata ulang di pusat kota.",
            "Pengoperasian jalan tol baru memangkas waktu tempuh perjalanan logistik antarkota hingga setengah jam."
        ],
        "pemerintahan": [
            "Pemerintah daerah meluncurkan portal layanan perizinan satu pintu secara daring untuk memangkas birokrasi.",
            "DPRD bersama pemerintah provinsi membahas rancangan anggaran belanja daerah prioritas infrastruktur dan pendidikan.",
            "Pelayanan kependudukan keliling diadakan di kecamatan guna mempermudah perekaman kartu tanda penduduk.",
            "Kementerian terkait mengevaluasi penyaluran bantuan sosial agar tepat sasaran berdasarkan data terpadu.",
            "Transparansi penggunaan anggaran desa diperkuat melalui sistem pelaporan keuangan berbasis web.",
            "Kerja sama antar daerah disepakati untuk memperkuat pasokan pangan dan stabilitas harga regional.",
            "Aparatur sipil negara mengikuti pelatihan tata kelola pemerintahan digital untuk mempercepat layanan masyarakat.",
            "Musyawarah perencanaan pembangunan melibatkan tokoh masyarakat dalam menyusun program kerja tahunan.",
            "Pemerintah pusat meninjau kesiapan layanan publik terpadu di sejumlah kabupaten kawasan timur.",
            "Regulasi perlindungan data pribadi mulai disosialisasikan secara luas kepada instansi pemerintah dan swasta."
        ],
        "lingkungan": [
            "Pembangkit listrik tenaga surya mulai dibangun di pulau terluar untuk memenuhi kebutuhan energi bersih.",
            "Komunitas peduli lingkungan menanam ribuan bibit bakau di sepanjang garis pantai guna mencegah abrasi.",
            "Pengelolaan sampah plastik berbasis bank sampah mendorong warga mendaur ulang limbah rumah tangga.",
            "Pemerintah menargetkan peningkatan bauran energi terbarukan dari tenaga angin dan panas bumi.",
            "Pemantauan kualitas udara perkotaan dilakukan secara berkala menggunakan sensor stasiun lingkungan.",
            "Program reboisasi kawasan hutan lindung digelar bersama warga sekitar untuk menjaga daerah resapan air.",
            "Industri makanan mulai mengganti kemasan sekali pakai dengan bahan ramah lingkungan yang mudah terurai.",
            "Pemanfaatan pembangkit listrik tenaga bayu di Sulawesi Selatan terus memasok energi hijau ke jaringan.",
            "Sungai utama kota dibersihkan secara rutin guna memulihkan ekosistem perairan dan mencegah pencemaran.",
            "Kampanye hemat energi listrik digalakkan di gedung perkantoran melalui penggunaan lampu efisiensi tinggi."
        ],
        "pariwisata": [
            "Festival kuliner tradisional Makassar menarik ribuan wisatawan lokal dengan ragam sajian khas daerah.",
            "Kawasan wisata bahari menata ulang dermaga dan fasilitas penginapan guna meningkatkan kenyamanan pengunjung.",
            "Promosi desa wisata berbasis budaya lokal mendorong peningkatan pendapatan pelaku kerajinan tangan.",
            "Wisatawan mancanegara memadati destinasi penyelaman unggulan yang terkenal dengan keindahan terumbu karang.",
            "Pameran kopi nusantara mempertemukan petani kopi daerah dengan pelaku usaha kedai kopi modern.",
            "Pemerintah daerah memperbaiki akses jalan menuju objek wisata pegunungan menjelang musim liburan panjang.",
            "Pelaku usaha kuliner memanfaatkan media sosial untuk mempromosikan makanan tradisional ke pasar anak muda.",
            "Sertifikasi kebersihan restoran dan hotel diperketat agar kualitas layanan pariwisata tetap terjaga.",
            "Event budaya tahunan menampilkan tarian tradisional, musik daerah, dan bazar produk ekonomi kreatif.",
            "Kunjungan wisatawan domestik meningkat tajam pada libur akhir pekan di kawasan pantai dan taman nasional."
        ]
    }

    kategori_dok = {}
    nomor = 1
    for kategori, daftar_teks in berita_per_topik.items():
        for teks in daftar_teks:
            doc_id = f"D{nomor:03d}"
            path_file = os.path.join(folder, f"{doc_id}.txt")
            with open(path_file, "w", encoding="utf-8") as f:
                f.write(teks)
            kategori_dok[doc_id] = kategori
            nomor += 1

    return kategori_dok


def muat_dokumen(folder="dokumen_berita"):
    docs = {}
    for nama_file in sorted(os.listdir(folder)):
        if nama_file.endswith(".txt"):
            doc_id = os.path.splitext(nama_file)[0]
            with open(os.path.join(folder, nama_file), "r", encoding="utf-8") as f:
                docs[doc_id] = f.read().strip()
    return docs


# 2. Preprocessing Teks
class Preprocessor:
    def __init__(self):
        self.stem_cache = {}
        if SASTRAWI_TERSEDIA:
            self.stopwords = set(StopWordRemoverFactory().get_stop_words())
            self.stemmer = StemmerFactory().create_stemmer()
        else:
            # fallback jika PySastrawi belum terpasang
            self.stopwords = {
                "yang", "di", "ke", "dari", "dan", "untuk", "pada", "dengan",
                "dalam", "adalah", "itu", "ini", "oleh", "sebagai", "agar",
                "guna", "kini", "juga", "para", "akan", "telah", "saat", "bagi"
            }
            self.stemmer = None

    def _stem_kata(self, kata):
        if self.stemmer is None:
            return kata
        if kata not in self.stem_cache:
            self.stem_cache[kata] = self.stemmer.stem(kata)
        return self.stem_cache[kata]

    def proses(self, teks):
        tokens = re.findall(r"\w+", teks.lower())
        hasil = []
        for tok in tokens:
            if tok not in self.stopwords:
                stem = self._stem_kata(tok)
                if stem and stem not in self.stopwords:
                    hasil.append(stem)
        return hasil


# 3. Inverted Index dengan Positions
def bangun_inverted_index(docs_tokens):
    # struktur: {term: {doc_id: [posisi1, posisi2, ...]}}
    index = defaultdict(lambda: defaultdict(list))
    for doc_id, tokens in docs_tokens.items():
        for pos, token in enumerate(tokens):
            index[token][doc_id].append(pos)
    return {term: dict(postings) for term, postings in index.items()}


# 4. Query Engine: Boolean & Phrase Search
def cari_boolean(index, semua_doc_id, query, prep):
    bagian = query.strip().split()
    if not bagian:
        return []

    def docs_untuk(kata):
        tokens = prep.proses(kata)
        if not tokens:
            return set()
        hasil = set(index.get(tokens[0], {}).keys())
        for t in tokens[1:]:
            hasil &= set(index.get(t, {}).keys())
        return hasil

    # dukung operator AND, OR, NOT secara berurutan dari kiri ke kanan
    hasil = None
    operator = "AND"
    for item in bagian:
        if item in ("AND", "OR", "NOT"):
            operator = item
            continue

        kandidat = docs_untuk(item)
        if hasil is None:
            hasil = (semua_doc_id - kandidat) if operator == "NOT" else kandidat
        elif operator == "AND":
            hasil = hasil & kandidat
        elif operator == "OR":
            hasil = hasil | kandidat
        elif operator == "NOT":
            hasil = hasil - kandidat
        operator = "AND"

    return sorted(hasil) if hasil else []


def cari_frasa(index, frasa, prep):
    terms = prep.proses(frasa)
    if not terms:
        return []
    if len(terms) == 1:
        return sorted(index.get(terms[0], {}).keys())

    # mulai dari irisan dokumen yang memuat semua term frasa
    kandidat = set(index.get(terms[0], {}).keys())
    for t in terms[1:]:
        kandidat &= set(index.get(t, {}).keys())

    cocok = []
    for doc_id in kandidat:
        posisi_awal = index[terms[0]][doc_id]
        for start_pos in posisi_awal:
            berurutan = True
            for i in range(1, len(terms)):
                if (start_pos + i) not in index[terms[i]][doc_id]:
                    berurutan = False
                    break
            if berurutan:
                cocok.append(doc_id)
                break

    return sorted(cocok)


# 5. Ranking TF-IDF & Cosine Similarity
class MiniSearchEngine:
    def __init__(self, docs):
        self.docs = docs
        self.doc_ids = list(docs.keys())
        self.semua_doc_id = set(self.doc_ids)
        self.id_to_idx = {doc_id: i for i, doc_id in enumerate(self.doc_ids)}

        self.prep = Preprocessor()
        self.docs_tokens = {d: self.prep.proses(teks) for d, teks in docs.items()}
        self.index = bangun_inverted_index(self.docs_tokens)

        korpus_bersih = [" ".join(self.docs_tokens[d]) for d in self.doc_ids]
        self.vectorizer = TfidfVectorizer()
        self.tfidf_matrix = self.vectorizer.fit_transform(korpus_bersih)

    def _ranking_kandidat(self, query_bersih, kandidat_ids=None, top_k=10):
        q_teks = " ".join(self.prep.proses(query_bersih))
        if not q_teks:
            return []

        q_vec = self.vectorizer.transform([q_teks])
        skor_semua = cosine_similarity(q_vec, self.tfidf_matrix)[0]

        if kandidat_ids is not None:
            indeks_pilih = [self.id_to_idx[d] for d in kandidat_ids]
        else:
            indeks_pilih = [i for i, s in enumerate(skor_semua) if s > 0]

        hasil = [(self.doc_ids[i], float(skor_semua[i])) for i in indeks_pilih]
        hasil.sort(key=lambda x: x[1], reverse=True)
        return hasil[:top_k] if top_k else hasil

    def search(self, query, mode="vsm", top_k=10):
        t0 = time.perf_counter()

        if mode == "boolean":
            kandidat = cari_boolean(self.index, self.semua_doc_id, query, self.prep)
            query_skor = re.sub(r"\b(AND|OR|NOT)\b", " ", query)
            hasil = self._ranking_kandidat(query_skor, kandidat_ids=kandidat, top_k=top_k)
        elif mode == "phrase":
            kandidat = cari_frasa(self.index, query, self.prep)
            hasil = self._ranking_kandidat(query, kandidat_ids=kandidat, top_k=top_k)
        else:
            hasil = self._ranking_kandidat(query, kandidat_ids=None, top_k=top_k)

        durasi = time.perf_counter() - t0
        return hasil, durasi


# 6. Metrik Evaluasi
def precision_at_k(relevance, k):
    return sum(relevance[:k]) / k


def recall_at_k(relevance, k, total_relevant):
    return sum(relevance[:k]) / total_relevant if total_relevant > 0 else 0.0


def average_precision(relevance, total_relevant=None):
    pembagi = total_relevant if total_relevant is not None else sum(relevance)
    if pembagi == 0:
        return 0.0
    score = 0.0
    num_rel = 0
    for i, rel in enumerate(relevance):
        if rel == 1:
            num_rel += 1
            score += num_rel / (i + 1)
    return score / pembagi


def reciprocal_rank(relevance):
    for i, rel in enumerate(relevance):
        if rel == 1:
            return 1.0 / (i + 1)
    return 0.0


def mean_average_precision(list_relevance, list_total_rel=None):
    if list_total_rel is None:
        aps = [average_precision(rel) for rel in list_relevance]
    else:
        aps = [average_precision(rel, tot) for rel, tot in zip(list_relevance, list_total_rel)]
    return float(np.mean(aps)), aps


# 7. Pengujian Sistem & Evaluasi MAP
if __name__ == "__main__":
    kategori_dok = buat_koleksi_berita("dokumen_berita")
    dokumen = muat_dokumen("dokumen_berita")

    t_idx = time.perf_counter()
    engine = MiniSearchEngine(dokumen)
    waktu_index = time.perf_counter() - t_idx

    print(f"Total dokumen      : {len(dokumen)} artikel berita")
    print(f"Ukuran vocabulary  : {len(engine.index)} term unik")
    print(f"Mode stemming      : {'PySastrawi' if SASTRAWI_TERSEDIA else 'Fallback (tanpa Sastrawi)'}")
    print(f"Waktu indexing     : {waktu_index:.4f} detik\n")

    # Uji pencarian Boolean, Phrase, dan VSM (TF-IDF + Cosine)
    contoh_uji = [
        ("boolean", "kecerdasan AND buatan"),
        ("boolean", "banjir OR gempa"),
        ("boolean", "beasiswa NOT sekolah"),
        ("phrase", "keamanan siber"),
        ("phrase", "energi bersih"),
        ("vsm", "pengembangan kecerdasan buatan dan keamanan data"),
    ]

    print("--- HASIL PENCARIAN ---")
    for mode, q in contoh_uji:
        hasil, durasi = engine.search(q, mode=mode, top_k=3)
        print(f"\n[{mode.upper()}] Query: '{q}' ({durasi:.6f} detik | {len(hasil)} hasil teratas)")
        for rank, (doc_id, skor) in enumerate(hasil, 1):
            print(f"  {rank}. {doc_id} (skor: {skor:.4f}) - {dokumen[doc_id]}")

    # Evaluasi MAP pada 5 query uji memakai ground truth kategori topik berita
    uji_evaluasi = [
        ("kecerdasan buatan aplikasi digital keamanan siber", "teknologi"),
        ("inflasi harga pokok ekspor ekonomi pasar", "ekonomi"),
        ("beasiswa mahasiswa kampus kurikulum pendidikan", "pendidikan"),
        ("banjir gempa hujan cuaca ekstrem pengungsian", "bencana"),
        ("energi bersih surya lingkungan sampah plastik", "lingkungan"),
    ]

    print("\n--- EVALUASI SISTEM (PERTEMUAN 7) ---")
    semua_rel = []
    semua_total = []

    for idx, (q, topik_target) in enumerate(uji_evaluasi, 1):
        relevan_set = {d for d, kat in kategori_dok.items() if kat == topik_target}
        hasil_rank, durasi = engine.search(q, mode="vsm", top_k=len(dokumen))

        # susun vektor relevansi biner (1 = relevan, 0 = tidak) sesuai urutan ranking
        vektor_rel = [1 if doc_id in relevan_set else 0 for doc_id, _ in hasil_rank]
        semua_rel.append(vektor_rel)
        semua_total.append(len(relevan_set))

        p5 = precision_at_k(vektor_rel, 5)
        r10 = recall_at_k(vektor_rel, 10, len(relevan_set))
        rr = reciprocal_rank(vektor_rel)
        ap = average_precision(vektor_rel, len(relevan_set))

        print(f"Q{idx}: '{q}' ({durasi:.6f} dtk)")
        print(f"    P@5={p5:.4f} | R@10={r10:.4f} | RR={rr:.4f} | AP={ap:.4f}")

    map_score, _ = mean_average_precision(semua_rel, semua_total)
    print(f"\nMAP (5 Query) = {map_score:.4f}")