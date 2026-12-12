"""DATA SIMULASI untuk latihan - BUKAN peraturan resmi UNM. Sebagian fakta (20 SKS, KRS 2-15 Februari 2027,
denda Rp50.000/hari, biaya wisuda Rp1.500.000, dll.) diambil dari contoh di slide Pertemuan 14; sisanya
dikarang untuk demonstrasi. Ganti dengan 20 dokumen/chunk asli sebelum dikumpulkan."""
DOKUMEN = [
 ("Pedoman Akademik 2026 hal. 4", "Mahasiswa baru pada semester 1 maksimal mengambil 20 SKS. Beban studi semester berikutnya ditentukan berdasarkan indeks prestasi semester sebelumnya."),
 ("Kalender Akademik 2026/2027 hal. 2", "Pengisian KRS semester Genap 2026/2027 dibuka pada 2 sampai 15 Februari 2027. Perkuliahan dimulai setelah masa pengisian KRS berakhir."),
 ("Pedoman Akademik 2026 hal. 6", "Mahasiswa yang terlambat mengisi KRS dikenai denda Rp 50.000 per hari dan wajib melapor ke BAAK."),
 ("Pedoman Akademik 2026 hal. 7", "Mahasiswa yang tidak mengisi KRS sampai batas akhir dianggap cuti akademik pada semester berjalan."),
 ("Panduan Wisuda UNM 2026 hal. 3", "Syarat wisuda: mengunggah jurnal ke SINTA, memperoleh surat bebas pustaka, dan mengisi tracer study alumni."),
 ("Panduan Wisuda UNM 2026 hal. 5", "Biaya wisuda sebesar Rp 1.500.000 dan dibayarkan melalui bank mitra sebelum batas pendaftaran wisuda."),
 ("Panduan Wisuda UNM 2026 hal. 6", "Pendaftaran wisuda yang melewati batas waktu hanya dapat diikuti pada periode wisuda berikutnya."),
 ("Layanan BAAK hal. 1", "Biro Administrasi Akademik dan Kemahasiswaan dapat dihubungi melalui surel baak@unm.ac.id pada hari kerja pukul 08.00 sampai 15.00 WITA."),
 ("Pedoman Skripsi 2026 hal. 2", "Skripsi dibimbing oleh dua dosen pembimbing. Mahasiswa wajib berkonsultasi minimal delapan kali sebelum ujian skripsi."),
 ("Pedoman Skripsi 2026 hal. 4", "Ujian skripsi dapat diikuti mahasiswa yang telah lulus minimal 130 SKS dan memiliki indeks prestasi kumulatif minimal 2,00."),
 ("Panduan Beasiswa 2026 hal. 1", "Beasiswa prestasi diberikan kepada mahasiswa dengan indeks prestasi kumulatif minimal 3,50 dan tidak sedang menerima beasiswa lain."),
 ("Panduan Beasiswa 2026 hal. 3", "Pendaftaran beasiswa dilakukan secara daring melalui portal kemahasiswaan dengan melampirkan transkrip nilai dan surat keterangan tidak mampu."),
 ("Pedoman Cuti Akademik hal. 1", "Cuti akademik diajukan paling lambat dua minggu sebelum perkuliahan dimulai dan maksimal dua semester selama masa studi."),
 ("Pedoman UKT 2026 hal. 2", "Pembayaran UKT dilakukan setiap semester sebelum masa pengisian KRS. Keringanan UKT dapat diajukan dengan dokumen pendukung kondisi ekonomi."),
 ("Layanan Perpustakaan hal. 2", "Surat bebas pustaka diterbitkan perpustakaan setelah mahasiswa mengembalikan seluruh buku pinjaman dan mengunggah naskah skripsi ke repositori."),
 ("Pedoman Pindah Program Studi hal. 1", "Pindah program studi hanya dapat dilakukan setelah menyelesaikan semester 2 dengan persetujuan kedua ketua program studi."),
 ("Pedoman Akademik 2026 hal. 9", "Kehadiran minimal 75 persen dari seluruh pertemuan diperlukan agar mahasiswa dapat mengikuti ujian akhir semester."),
 ("Pedoman Akademik 2026 hal. 11", "Mahasiswa yang nilai akhirnya D atau E dapat memperbaiki nilai melalui semester antara atau mengulang mata kuliah pada semester reguler."),
 ("Layanan Kemahasiswaan hal. 4", "Legalisir ijazah dan transkrip dapat diajukan secara daring dan diambil pada loket BAAK setelah tiga hari kerja."),
 ("Kalender Akademik 2026/2027 hal. 5", "Ujian akhir semester Ganjil 2026/2027 dilaksanakan pada minggu ketiga Desember 2026 dan pengumuman nilai paling lambat sepuluh hari setelahnya."),
]
# (pertanyaan, indeks dokumen gold, kata kunci jawaban benar)
PERTANYAAN = [
 ("Berapa batas SKS untuk mahasiswa baru?",                     [0],  ["20"]),
 ("Kapan batas pengisian KRS semester Genap 2026/2027?",        [1],  ["15 februari 2027"]),
 ("Bagaimana cara mengurus KRS yang telat dan berapa dendanya?", [2],  ["50.000", "baak"]),
 ("Apa akibatnya kalau tidak mengisi KRS sama sekali?",         [3],  ["cuti akademik"]),
 ("Apa saja syarat untuk wisuda?",                              [4, 14], ["sinta", "bebas pustaka", "tracer"]),
 ("Berapa biaya wisuda?",                                       [5],  ["1.500.000"]),
 ("Bagaimana kalau telat daftar wisuda?",                       [6],  ["periode wisuda berikutnya"]),
 ("Siapa dosen pembimbing skripsi dan berapa kali konsultasi?",  [8],  ["delapan"]),
 ("Berapa IPK minimal untuk beasiswa prestasi?",                [10], ["3,50"]),
 ("Berapa kali boleh cuti akademik?",                           [12], ["dua semester"]),
]
