import math
import re
from collections import Counter
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

STOPWORDS = {
    "yang", "di", "ke", "dari", "dan", "untuk", "pada", "dengan", "dalam",
    "adalah", "itu", "ini", "oleh", "sebagai", "agar", "juga", "para",
    "akan", "telah", "saat", "bagi", "atau", "serta", "dapat", "secara",
    "tidak", "belum", "sudah", "lebih", "sangat", "bisa", "buat", "pakai",
    "waktu", "biar", "lewat"
}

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

QUERIES = [
    "bikin situs tanya jawab otomatis buat wali murid",
    "cek tekanan darah tinggi lewat hp biar cegah sakit kronis",
    "mesin semprot kebun otomatis pakai chip kendali",
]


def tokenize(teks):
    return [t for t in re.findall(r"\w+", teks.lower()) if t not in STOPWORDS]


class BM25Manual:
    def __init__(self, abstrak_list, k1=1.2, b=0.75):
        self.k1 = k1
        self.b = b
        self.docs = [tokenize(teks) for teks in abstrak_list]
        self.n_docs = len(self.docs)
        self.doc_lens = [len(d) for d in self.docs]
        self.avgdl = sum(self.doc_lens) / self.n_docs
        self.tf_list = [Counter(d) for d in self.docs]

        self.df = Counter()
        for tf in self.tf_list:
            for term in tf:
                self.df[term] += 1

        # IDF RSJ positif agar bobot tetap non-negatif pada koleksi kecil
        self.idf = {
            term: math.log(((self.n_docs - freq + 0.5) / (freq + 0.5)) + 1.0)
            for term, freq in self.df.items()
        }

    def get_scores(self, query):
        q_terms = list(dict.fromkeys(tokenize(query)))
        scores = []
        matched = []
        for idx, tf in enumerate(self.tf_list):
            dl = self.doc_lens[idx]
            norm = 1.0 - self.b + self.b * (dl / self.avgdl)
            skor = 0.0
            cocok = []
            for term in q_terms:
                f = tf.get(term, 0)
                if f > 0 and term in self.idf:
                    skor += self.idf[term] * (f * (self.k1 + 1.0)) / (f + self.k1 * norm)
                    cocok.append(f"{term}({f})")
            scores.append(skor)
            matched.append(cocok)
        return np.array(scores, dtype=float), matched


doc_ids = list(ABSTRAK.keys())
abstrak_docs = list(ABSTRAK.values())

bm25 = BM25Manual(abstrak_docs, k1=1.2, b=0.75)
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
doc_emb = model.encode(abstrak_docs, normalize_embeddings=True)

print(f"Total dokumen : {bm25.n_docs} | avgdl : {bm25.avgdl:.2f} token")

for q_idx, query in enumerate(QUERIES, 1):
    skor_bm25, kata_cocok = bm25.get_scores(query)
    q_emb = model.encode([query], normalize_embeddings=True)
    skor_dense = cosine_similarity(q_emb, doc_emb)[0]

    rank_bm25 = [
        (doc_ids[i], float(skor_bm25[i]))
        for i in np.argsort(skor_bm25)[::-1]
        if skor_bm25[i] > 0
    ][:3]

    rank_dense = [
        (doc_ids[i], float(skor_dense[i]))
        for i in np.argsort(skor_dense)[::-1]
    ][:3]

    bm25_pos = {doc_ids[i] for i, s in enumerate(skor_bm25) if s > 0}
    bm25_top = {d for d, _ in rank_bm25}

    hanya_dense_nol = [d for d, _ in rank_dense if d not in bm25_pos]
    hanya_dense_topk = [d for d, _ in rank_dense if d not in bm25_top]

    print(f"\nQ{q_idx}: \"{query}\"")
    print("Top-3 BM25  :", [(d, round(s, 4)) for d, s in rank_bm25])
    print("Top-3 Dense :", [(d, round(s, 4)) for d, s in rank_dense])
    print("Hanya ditemukan Dense (BM25 = 0) :", hanya_dense_nol)
    print("Masuk Top-3 Dense, luar Top-3 BM25:", hanya_dense_topk)
    print("Skor semua dokumen:")
    for i, d in enumerate(doc_ids):
        cocok_str = ", ".join(kata_cocok[i]) if kata_cocok[i] else "-"
        print(f"  {d:<3} | BM25: {skor_bm25[i]:6.4f} | Dense: {skor_dense[i]:6.4f} | Cocok BM25: {cocok_str}")