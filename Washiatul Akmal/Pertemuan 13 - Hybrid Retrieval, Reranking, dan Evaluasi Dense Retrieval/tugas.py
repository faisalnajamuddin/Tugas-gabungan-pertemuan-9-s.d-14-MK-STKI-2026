import re
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

STOPWORDS = {
    "yang", "di", "ke", "dari", "dan", "untuk", "pada", "dengan", "dalam",
    "adalah", "itu", "ini", "oleh", "sebagai", "agar", "juga", "para",
    "akan", "telah", "saat", "bagi", "atau", "serta", "dapat", "secara",
    "tidak", "belum", "sudah", "lebih", "sangat", "bisa", "buat", "pakai",
    "waktu", "biar", "lewat"
}

# 10 abstrak jurnal UNM dari Tugas 12 (D2, D3, dan D10 telah diterjemahkan)
ABSTRAK = {
    "D1": (
        "Penelitian ini bertujuan untuk mengetahui tingkat partisipasi belajar mahasiswa PGSD, "
        "mengetahui pembelajaran pendidikan pancasila dengan menggunakan metode Pembelajaran berbasis daring, "
        "dan mengetahui pembelajaran pendidikan pancasila efektif dalam meningkatkan partisipasi belajar mahasiswa PGSD. "
        "Pembelajaran daring adalah pembelajaran yang mengandalkan jejaring internet berbasis Teknologi, Informasi dan Komunikasi "
        "melalui jejaring Web untuk mempermudah kegiatan belajar mengajar. Pendekatan yang digunakan dalam penelitian ini adalah "
        "pendekatan kuantitatif dengan Jenis penelitian survei. Populasi dalam penelitian ini adalah keseluruhan mahasiswa PGSD semester 2. "
        "Sifat dan karakteristik populasi ini sama (homogen) karena menggunakan kurikulum yang sama. Teknik pengambilan sampel yang digunakan "
        "yaitu Purposive Sampling sehingga yang menjadi sampel dalam penelitian ini adalah mahasiswa kelas (M.91, M. 92, M. 93, M. 94, M. 95, M. 96) "
        "sebanyak 133 orang. Adapun yang menjadi variabel bebas (x) adalah pembelajaran pendidikan pancasila berbasis daring dan variabel terikat (y) "
        "adalah partisipasi belajar mahasiswa. Analisis data yang digunakan adalah analisis statistik deskriptif dan analisis statistik inferensial "
        "dengan menggunakan uji normalitas Kolmogorov Smirnov dengan nilai signifikansi > 0,05 menggunakan bantuan SPSS. Uji Homogenitas data bertujuan "
        "untuk melihat tingkat homogen dengan asumsi bahwa data homogen nilai sig > α = 0,05. Levene’s Test for Equality of Variance pada software SPSS, "
        "dan Uji linieritas dilakukan untuk mengetahui hubungan yang linier dengan nilai nilai sig > α tabel Anova untuk Deviation from Linearity pada software SPSS. "
        "Berdasarkan hasil analisis data diperoleh nilai signifikansi 0,046 < 0,05 yang mengartikan bahwa pembelajaran pendidikan pancasila berbasis daring "
        "efektif terhadap partisipasi belajar mahasiswa PGSD."
    ),
    "D2": (
        "Tujuan dari kegiatan pengabdian masyarakat ini adalah membantu sekolah meningkatkan layanan konsultasi "
        "dengan memanfaatkan sistem informasi berbasis web yang dilengkapi fitur chatbot. Selain itu, kegiatan ini juga "
        "mendigitalisasi pengelolaan data konsultasi. Pelaksanaan program terdiri atas beberapa tahapan, yaitu sosialisasi, "
        "pelatihan, implementasi sistem, pendampingan, dan evaluasi. Setelah kegiatan selesai, terjadi peningkatan signifikan "
        "pada kemampuan guru dan staf dalam mengelola sistem digital, kemudahan konsultasi bagi orang tua, serta dokumentasi "
        "data yang lebih terstruktur. Sistem yang digunakan juga memperluas jangkauan layanan konsultasi tanpa kendala ruang "
        "dan waktu, sekaligus mengurangi beban administratif guru. Sistem ini dapat diterapkan di sekolah lain untuk mendorong "
        "transformasi digital layanan pendidikan."
    ),
    "D3": (
        "Inisiatif pengabdian masyarakat ini bertujuan meningkatkan pemahaman tentang pencegahan penyakit tidak menular (PTM), "
        "mempromosikan gaya hidup sehat, serta menyediakan layanan skrining digital. Metode pelaksanaan meliputi sesi edukasi kesehatan, "
        "demonstrasi aplikasi skrining mandiri, dan pemeriksaan kesehatan dasar bagi 127 peserta dari berbagai kecamatan. "
        "Hasil kegiatan menunjukkan bahwa 89% peserta memperoleh pemahaman lebih baik mengenai faktor risiko PTM, 76% berhasil "
        "menggunakan aplikasi skrining digital secara mandiri, dan 52 peserta (41%) teridentifikasi memiliki risiko sedang hingga tinggi "
        "terhadap hipertensi sehingga dirujuk untuk tindak lanjut di fasilitas kesehatan. Inisiatif ini membuktikan bahwa pendekatan "
        "edukasi langsung dan teknologi digital mampu memberdayakan masyarakat untuk mengenali risiko kesehatan secara mandiri. "
        "Kegiatan ini direkomendasikan untuk diintegrasikan ke dalam agenda rutin pemerintah daerah guna memperkuat upaya promosi "
        "dan pencegahan di tingkat masyarakat."
    ),
    "D4": (
        "Penelitian ini bertujuan untuk mengembangkan e-modul dan mengetahui kelayakan e-modul pembelajaran keselamatan kerja "
        "dan kesehatan lingkungan. Penelitian ini merupakan jenis penelitian dengan metode pengembangan R&D (Research and Development) "
        "dengan menggunakan Langkah-langkah model pengembangan 4D yang terdiri dari define (pendefenisian), design (perencanaan), "
        "develop (pengembangan) dan disseminate (penyebaran). Hasil uji kelayakan pengembangan e-modul pembelajaran keselamatan kerja "
        "dan kesehatan lingkungan (K3L) Kompetensi Keahlian Teknik Instalasi Tenaga Listrik Di SMK N 1 Sedayu Yogyakarta yang dikembangkan "
        "dengan menggunkan teknik pengumpulan data berupa anket dan validasi dilakukan oleh ahli media dan ahli materi. Hasil validator ahli media "
        "dengan persentase 100% dan validator ahli materi dengan persentase 99% dan hasil responden oleh siswa dengan persentase 88%, "
        "Sehingga e-modul K3L interaktif dengan menggunakan flip pdf builder ini dinyatakan Sangat Layak dan siap digunakan sebagai media pembelajaran."
    ),
    "D5": (
        "Penelitian ini adalah penelitian deskriptif kualitatif yang bertujuan untuk mengetahui kelaikan pengoperasian instalasi listrik "
        "rumah panggung selama lebih dari 10 tahun. Jenis penelitian ini adalah penelitian dekriptif. Penelitian ini akan mengungkap lima faktor "
        "yaitu meliputi tahanan isolasi, tahananpembumian, besar penampang penghantar, kondisi pengaman instalasi dan penempatan peralatan. "
        "Objek penelitian ini adalah kelaikan instalasi listrik rumah panggung setelah di pakai lebih dari 10 tahun, sedangkan populasi penelitiannya "
        "adalah seluruh instalasi listrik rumah panggung setelah dipakai lebih dari 10 tahun di Desa Belapunranga Kecamatan Parangloe Kabupaten Gowa "
        "dengandaya 900VA. Metode pengumpulan data yang digunakan meliputi observasi, wawancara dan dokumentasi. Teknik analisis data yang digunakan "
        "adalah teknik analisis diskriptif persentase. Hasil analisis data penelitian menunjukkan persentase faktor kelaikan tahanan isolasi instalasi "
        "sebesar 0 % karena tidak ada tahanan pembumiannya, besar penampang penghantar pada beban titik nyala sebesar 90.91 %, pengaman instalasi "
        "Miniatur Circuit Breaker (MCB) ditinjau dari kondisi fisik dan pemasangannya sebesar 96.97 % dan penempatan peralatan ditinjau dari ketinggian "
        "dan pemasangannya sebesar 51.52 %. Tingkat kelaikan pengoperasian instalasi listrik rumah panggung di Desa Belapunranga Kecamatan Parangloe "
        "Kabupaten Gowa meliputi, 33 rumah tingkat kelaikan instalasi listriknya di bawah 100% dan tidak ada rumah tingkat kelaikan instalasi listriknya "
        "sebesar 100 %. Berdasarkan kriteria tingkat kelaikan instalasi listrik rumah panggung jika mencapai 100% maka dikategorikan laik pakai, "
        "dan jika di bawah 100% tidak laik pakai. Secara keseluruhan instalasi lisrik rumah panggung di Desa Belapunranga Kecamatan Parangloe Kabupaten Gowa "
        "instalasi listriknya tidak laik pakai menurut PUIL 2011. Disarankan hendaknya pemilik rumah untuk merangkai kembali instalasinya yang tidak laik "
        "dan mengganti kabel serta memasang tahanan pembumian (grounding) yang sesuai dengan PUIL 2011. Bagi konsumen listrik hendaknya lebih teliti "
        "dalam mengganti piranti listrik yang rusak dan segera menghubungi PT. PLN (Persero) atau Biro Teknik Listrik setempat, jika terjadi kerusakan "
        "yang serius pada instalasi listriknya. Untuk memudahkan peneliti selanjutnya, maka dipandang perlu mencantumkan usia instalasi listrik pada data "
        "di kantor Desa atau Kelurahan."
    ),
    "D6": (
        "Penelitian ini adalah penelitian modifikasi atau rekayasa yang bertujuan untuk memodifikasi alat penyiram (sprayer) elektrik "
        "berbasis mikrokontroler yang lebih efesien digunakan oleh petani dalam menyiram tanaman. Teknik analisis data yang digunakan pada penelitian ini "
        "adalah teknik analisis data kuantitatif dengan statistik deskriptif, sehingga pengujian pada penelitian ini hanya terbatas pada uji alat, "
        "sehingga data yang disajikan dalam penelitian ini adalah bentuk data rasio yang diperoleh dari hasil uji coba. Proses pembuatan alat terdiri dari "
        "3 tahapan diantaranya pembuatan komponen mekanik, komponen sistem kontrol dan tahap finalisasi. Hasil dari penelitian ini menyimpulkan bahwa "
        "alat penyiram (sprayer) elektrik berbasis mikrokontroler yang dimodifikasi berfungsi dengan baik. Tangki sprayer yang berkapasitas 16 liter "
        "mampu dioperasikan dalam waktu 8 menit. Ketinggian semprotan sangat berpengaruh terhadap lebar kerja hasil semprotan. Selain ketinggian, "
        "besaran tekanan air yang dipengaruhi oleh volume air juga sangat berpengaruh terhadap lebar kerja hasil semprotan."
    ),
    "D7": (
        "Literasi membaca sangat penting untuk membiasakan siswa memahami isi bahan bacaan, karena proses ini membantu siswa untuk berpikir kritis, "
        "menganalisis makna, dan merefleksikan pesan sesuai dengan konteks pembelajaran. Penelitian ini bertujuan untuk menentukan: 1) pembudayaan literasi "
        "membaca pada aspek menangkap isi bacaan dalam pembelajaran Bahasa Indonesia, dan 2) pembudayaan literasi membaca pada aspek meringkas isi bacaan. "
        "Penelitian ini menggunakan metode kualitatif-etnografi. Subjek penelitian meliputi kepala sekolah, guru Bahasa Indonesia, dan siswa kelas III "
        "di SD Negeri 04 Karangsari, Jatiyoso, Karanganyar. Pengumpulan data menggunakan wawancara, observasi, dan analisis dokumen. Keabsahan data dijamin "
        "melalui triangulasi sumber dan metode. Hasil penelitian menunjukkan bahwa kegiatan membaca seperti membaca bersama (shared reading), diskusi aktif, "
        "dan pemanfaatan pojok baca meningkatkan minat dan pemahaman siswa. Lebih lanjut, latihan meringkas dan proyek kelompok secara efektif memperkuat "
        "kemampuan analitis, ekspresi tulis, dan kemandirian siswa. Keberhasilan ini bergantung pada dukungan aktif dari guru, sekolah, dan keluarga, "
        "yang menegaskan pentingnya faktor lingkungan secara teoritis dalam pembiasaan literasi."
    ),
    "D8": (
        "Kurikulum Merdeka merupakan kebijakan baru dalam pendidikan di Indonesia yang diluncurkan pada tahun 2021. Kurikulum ini memberikan ruang gerak "
        "yang lebih luas bagi sekolah dan guru dalam merancang pembelajaran yang sesuai dengan kebutuhan dan minat peserta didik. Namun, masih sedikit "
        "penelitian yang dilakukan untuk mengevaluasi efetivitas implementasi kurikulum ini terhadap hasil belajar Bahasa Indonesia di Sekolah Dasar (SD) "
        "terutama di SD Negeri 248 Palembang. Penelitian ini bertujuan untuk mengisi kekosongan tersebut dan memberikan informasi yang bermanfaat bagi sekolah, "
        "guru dan pemangku kepentingan lainnya dalam meningkatkan kualitas pembelajaran Bahasa Indonesia di SD Negeri 248 Palembang. Tujuan penelitian ini "
        "adalah (1) untuk mendeskripsikan implementasi Kurikulum Merdeka terhadap pembelajaran Bahasa Indonesia di SD Negeri 248 Palembang dan (2) untuk "
        "menganalisis pengaruh implementasi Kurikulum Merdeka terhadap hasil belajar Bahasa Indonesia di SD Negeri 248 Palembang. Hasil belajar bahasa Indonesia "
        "peserta didik kelas VI.A di SD Negeri 248 Palembang sebelum dan sesudah melakukan penerapan kurikulum merdeka terdapat pengaruh yang signifikan "
        "hal ini ditunjukkan oleh hasil uji paired sampel t-test dengan nilai sig <0.001 < 0,05."
    ),
    "D9": (
        "Kemampuan dalam memecahkan masalah merupakan sebeagian dari keterampilan penting yang harus dimiliki pada pembelajaran matematika, khususnya dalam "
        "menghadapi pertanyaan yang difokuskan pada Higher Order Thinking Skills (HOTS). Meski demikian, mayoritas siswa sekolah dasar belum mampu menguasai "
        "dengan baik dalam menyelesaikan soal jenis ini. Penelitian ini bertujuan untuk mendeskripsikan kemampuan pemecahan masalah siswa kelas 5 saat "
        "mengerjakan soal matematika bertipe HOTS. Metode yang digunakan dalam penelitian adalah deskriptif kualitatif dengan subjek tiga siswa yang dipilih "
        "berdasarkan kategori kemampuan pemecahan masalah, yakni tinggi, sedang, dan rendah. Data dikumpulkan melalui tes, observasi, dan wawancara, kemudian "
        "dianalisis menggunakan model Miles dan Huberman melalui tahapan reduksi data, penyajian data, serta penarikan kesimpulan. Hasil penelitian menunjukkan "
        "bahwa siswa dengan kategori kemampuan tinggi mampu menyelesaikan soal HOTS pada tiga dari empat tahap pemecahan masalah (75%), yaitu tahap memahami masalah, "
        "merencanakan penyelesaian, serta melaksanakan rencana, meskipun masih menghadapi kesulitan pada tahap pemeriksaan kembali. Siswa berkategori sedang "
        "berhasil menyelesaikan dua tahap (50%), yakni merancang strategi dan menjalankannya. Sementara itu, siswa dengan kategori rendah mengalami hambatan "
        "di seluruh tahapan problem solving, mulai dari memahami soal, merancang strategi, melaksanakan strategi, hingga memeriksa kembali (kurang dari 25%). "
        "Temuan ini menunjukkan bahwa perbedaan tingkat kemampuan siswa memiliki pengaruh signifikan terhadap keberhasilan mereka dalam menyelesaikan soal "
        "matematika bertipe HOTS. Langkah yang paling ringan dikerjakan oleh siswa adalah memahami masalah, sedangkan tahap yang paling berat adalah memeriksa "
        "kembali hasil penyelesaian."
    ),
    "D10": (
        "Sebagai salah satu ruang terbuka hijau perkotaan, kampus berperan penting dalam melestarikan keanekaragaman hayati perkotaan. "
        "Penelitian ini menganalisis keanekaragaman dan distribusi avifauna di lingkungan Kampus UNM Parangtambung sebagai wujud kontribusi perguruan tinggi "
        "dalam memitigasi krisis planet rangkap tiga melalui konservasi keanekaragaman hayati perkotaan. Pengamatan dilakukan pada sepuluh titik menggunakan "
        "metode hitung langsung, dengan indeks Shannon-Wiener dan Simpson untuk menilai keanekaragaman serta dominansi. Analisis Geographically Weighted Regression (GWR) "
        "digunakan untuk menguji hubungan antara tutupan vegetasi dan sebaran burung. Hasil penelitian menemukan 21 spesies burung (860 individu) dan 22 spesies tumbuhan "
        "(148 individu). Indeks keanekaragaman (H' = 2,46) menunjukkan tingkat keanekaragaman sedang dengan dominansi rendah (D = 0,24). Pola sebaran burung bersifat "
        "mengelompok dan terkonsentrasi pada area bervegetasi rapat dengan aktivitas manusia yang rendah. Vegetasi berpengaruh signifikan terhadap kelimpahan burung. "
        "Temuan ini menegaskan bahwa lanskap kampus UNM berpotensi menjadi kawasan mikro-konservasi dan model kampus hijau untuk menjaga keseimbangan ekologis "
        "di lingkungan perkotaan."
    ),
}

UJI_QUERY = [
    (
        "Q1",
        "bikin situs tanya jawab otomatis buat konsultasi wali murid dan kuliah online",
        {"D2": 3, "D1": 2, "D4": 1},
    ),
    (
        "Q2",
        "cek tekanan darah tinggi lewat hp biar cegah sakit kronis",
        {"D3": 3},
    ),
    (
        "Q3",
        "standar aman instalasi listrik rumah tua dan panduan keselamatan kerja",
        {"D5": 3, "D4": 2},
    ),
    (
        "Q4",
        "meningkatkan minat baca dan nilai pelajaran bahasa indonesia murid sd",
        {"D7": 3, "D8": 3, "D9": 1},
    ),
    (
        "Q5",
        "mesin semprot kebun otomatis pakai chip kendali",
        {"D6": 3},
    ),
]


def tokenize(teks):
    return [t for t in re.findall(r"\w+", teks.lower()) if t not in STOPWORDS]


def rrf_fusion(rank_bm25, rank_dense, doc_ids, k=60):
    skor = {d: 0.0 for d in doc_ids}
    for daftar in (rank_bm25, rank_dense):
        for posisi, doc_id in enumerate(daftar, 1):
            skor[doc_id] += 1.0 / (k + posisi)
    return sorted(skor, key=skor.get, reverse=True)


def precision_at_k(ranking, qrel, k=5):
    return sum(1 for d in ranking[:k] if qrel.get(d, 0) > 0) / k


def recall_at_k(ranking, qrel, k=10):
    total_relevan = sum(1 for v in qrel.values() if v > 0)
    if total_relevan == 0:
        return 0.0
    ditemukan = sum(1 for d in ranking[:k] if qrel.get(d, 0) > 0)
    return ditemukan / total_relevan


def mrr_score(ranking, qrel):
    for posisi, d in enumerate(ranking, 1):
        if qrel.get(d, 0) > 0:
            return 1.0 / posisi
    return 0.0


def dcg_at_k(rels, k=10):
    arr = np.asarray(rels[:k], dtype=float)
    if arr.size == 0:
        return 0.0
    return float(np.sum((2 ** arr - 1) / np.log2(np.arange(2, arr.size + 2))))


def ndcg_at_k(ranking, qrel, k=10):
    aktual = [qrel.get(d, 0) for d in ranking[:k]]
    ideal = sorted(qrel.values(), reverse=True)
    idcg = dcg_at_k(ideal, k)
    return dcg_at_k(aktual, k) / idcg if idcg > 0 else 0.0


doc_ids = list(ABSTRAK.keys())
teks_dok = list(ABSTRAK.values())

bm25 = BM25Okapi([tokenize(t) for t in teks_dok], k1=1.2, b=0.75)
bi_encoder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
reranker = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
vec_dok = bi_encoder.encode(teks_dok, normalize_embeddings=True)

metode_nama = ["BM25", "Dense", "Hybrid + Rerank"]
rekap = {m: {"p5": [], "r10": [], "mrr": [], "ndcg10": []} for m in metode_nama}

for qid, query, qrel in UJI_QUERY:
    # BM25 hanya mengembalikan dokumen dengan skor > 0
    skor_bm25 = bm25.get_scores(tokenize(query))
    rank_bm25 = [doc_ids[i] for i in np.argsort(skor_bm25)[::-1] if skor_bm25[i] > 0]

    # Dense Retrieval
    vec_q = bi_encoder.encode([query], normalize_embeddings=True)
    skor_dense = cosine_similarity(vec_q, vec_dok)[0]
    rank_dense = [doc_ids[i] for i in np.argsort(skor_dense)[::-1]]

    # Hybrid (RRF k=60) + Rerank (Cross-Encoder)
    kandidat = rrf_fusion(rank_bm25, rank_dense, doc_ids, k=60)[:10]
    skor_rerank = reranker.predict([(query, ABSTRAK[d]) for d in kandidat])
    rank_hybrid_rerank = [kandidat[i] for i in np.argsort(skor_rerank)[::-1]]

    hasil_q = {
        "BM25": rank_bm25,
        "Dense": rank_dense,
        "Hybrid + Rerank": rank_hybrid_rerank,
    }

    print(f"\n{qid}: \"{query}\" | Qrel: {qrel}")
    for nama in metode_nama:
        ranking = hasil_q[nama]
        p5 = precision_at_k(ranking, qrel, k=5)
        r10 = recall_at_k(ranking, qrel, k=10)
        mrr = mrr_score(ranking, qrel)
        ndcg10 = ndcg_at_k(ranking, qrel, k=10)

        rekap[nama]["p5"].append(p5)
        rekap[nama]["r10"].append(r10)
        rekap[nama]["mrr"].append(mrr)
        rekap[nama]["ndcg10"].append(ndcg10)

        print(
            f"  {nama:<15} | Top-5: {str(ranking[:5]):<32} | "
            f"P@5: {p5:.4f} | R@10: {r10:.4f} | MRR: {mrr:.4f} | nDCG@10: {ndcg10:.4f}"
        )

print("\nRata-rata 5 Query:")
print(f"{'Metode':<17} | {'Precision@5':>11} | {'Recall@10':>9} | {'MRR':>7} | {'nDCG@10':>7}")
print("-" * 63)
for nama in metode_nama:
    print(
        f"{nama:<17} | "
        f"{np.mean(rekap[nama]['p5']):>11.4f} | "
        f"{np.mean(rekap[nama]['r10']):>9.4f} | "
        f"{np.mean(rekap[nama]['mrr']):>7.4f} | "
        f"{np.mean(rekap[nama]['ndcg10']):>7.4f}"
    )