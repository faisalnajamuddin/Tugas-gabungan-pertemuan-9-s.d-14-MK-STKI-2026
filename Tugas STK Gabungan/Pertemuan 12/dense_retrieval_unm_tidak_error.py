import re
import math
from collections import Counter
# Sentence-Transformers bersifat opsional. Jika belum terpasang, program tetap berjalan
# menggunakan TF-IDF sebagai alternatif sementara.
try:
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False

documents = [
    {"id":"D1","title":"AI-Powered Learning untuk Mendorong Literasi Digital dan Etika AI Guru melalui Pemanfaatan ChatGPT, Gamma, dan Gemini di SMA Negeri 2 Sidrap",
     "text":"Artikel ini membahas pemanfaatan kecerdasan buatan generatif untuk mendukung pekerjaan guru dan pembelajaran. Kajian menyoroti literasi digital, kemampuan menyusun prompt, serta penggunaan AI secara bertanggung jawab dan beretika."},
    {"id":"D2","title":"Menggali Dampak Kecerdasan Buatan dalam Pembelajaran dan Persiapan Kesiapan Kerja Mahasiswa di Pendidikan Tinggi",
     "text":"Penelitian mengidentifikasi pandangan mahasiswa tentang peran AI dalam membantu proses belajar dan mempersiapkan mahasiswa memasuki dunia kerja. Pembahasan mencakup keterampilan digital, integrasi AI dalam kurikulum, dan tantangan penerapannya."},
    {"id":"D3","title":"Adaptive Learning Berbasis Artificial Intelligence pada Pembelajaran Elektronika di Perguruan Tinggi: Kajian Literatur",
     "text":"Kajian literatur membahas penggunaan AI untuk menyesuaikan pembelajaran elektronika dengan kemampuan awal mahasiswa, kompleksitas materi, dan kebutuhan belajar yang berbeda. Pendekatan yang dibahas meliputi machine learning, natural language processing, deep knowledge tracing, dan reinforcement learning."},
    {"id":"D4","title":"Implementasi Artificial Intelligence sebagai Asisten Pembelajaran untuk Meningkatkan Literasi Digital Guru di SMK 6 Bulukumba",
     "text":"Kegiatan ini memberikan pelatihan dan pendampingan penggunaan AI kepada guru SMK. Tahapannya meliputi sosialisasi, praktik penggunaan aplikasi AI, penerapan teknologi, pendampingan, dan evaluasi untuk meningkatkan literasi digital serta keterampilan membuat perangkat pembelajaran."},
    {"id":"D5","title":"AI Utilization and Self-Regulated Learning as Mediators of the Relationship between Project-Based Learning and Learning Outcomes",
     "text":"Penelitian menguji hubungan project-based learning dengan hasil belajar yang dilaporkan mahasiswa, dengan pemanfaatan AI dan self-regulated learning sebagai variabel perantara. Data dikumpulkan melalui kuesioner skala Likert dan dianalisis menggunakan pendekatan mediasi."},
    {"id":"D6","title":"Analysis of Student Perceptions of the Use of Artificial Intelligence in Science Learning in Elementary School",
     "text":"Penelitian kuantitatif deskriptif menganalisis persepsi siswa terhadap penggunaan AI dalam pembelajaran IPA di sekolah dasar. Hasilnya menunjukkan AI membantu pengalaman belajar, minat, motivasi, pemahaman materi, dan persiapan ujian, meskipun dukungan teknis dan infrastruktur tetap diperlukan."},
    {"id":"D7","title":"Human-AI Collaborative Approach and Student Learning Independence: A Quantitative Study among University Students in Makassar",
     "text":"Penelitian mengkaji bagaimana kolaborasi manusia dan AI berhubungan dengan kemandirian belajar mahasiswa. Penelitian menggunakan survei kuantitatif terhadap mahasiswa yang memiliki pengalaman menggunakan teknologi AI untuk belajar."},
    {"id":"D8","title":"Students’ Perceptions of AI-Assisted Project-Based Learning for Computational Thinking, Creativity, and Algorithmic Thinking in a Logic and Algorithms Course",
     "text":"Penelitian menggambarkan persepsi mahasiswa terhadap pembelajaran berbasis proyek yang dibantu AI pada mata kuliah Logika dan Algoritma. Aspek yang dikaji meliputi computational thinking, kreativitas, pemikiran algoritmik, dan persepsi terhadap AI."},
    {"id":"D9","title":"Pelatihan dan Pendampingan Pemanfaatan Artificial Intelligence untuk Meningkatkan Keterampilan Menulis Karya Ilmiah Mahasiswa di Era Digital",
     "text":"Kegiatan pelatihan bertujuan meningkatkan pengetahuan dan keterampilan mahasiswa dalam menggunakan AI untuk mendukung penulisan karya ilmiah. Artikel juga menekankan pentingnya pemanfaatan teknologi AI secara efektif dan etis."},
    {"id":"D10","title":"Pelatihan Pengenalan Evidence-Based Assessment Berbantuan Artificial Intelligence bagi Mahasiswa PGSD Bone",
     "text":"Artikel membahas pelatihan penggunaan AI untuk membantu penyusunan penilaian berbasis bukti, seperti kisi-kisi, butir soal, rubrik, dan umpan balik. Keluaran AI tetap perlu diperiksa berdasarkan pertimbangan pedagogis dan etika."}
]

queries = [
    "gimana cara guru memakai AI supaya kegiatan belajar lebih menarik dan kemampuan digital meningkat",
    "cara teknologi membantu mahasiswa belajar sendiri dan mendapatkan hasil belajar yang lebih baik",
    "apakah pembelajaran yang menyesuaikan kemampuan setiap siswa bisa dibantu kecerdasan buatan"
]

def tokenize(text):
    # Tokenisasi sederhana: huruf dan angka, diubah menjadi huruf kecil.
    return re.findall(r"[a-zA-Z0-9]+", text.lower())

def bm25_scores(query, docs, k1=1.5, b=0.75):
    """Menghitung skor BM25 secara manual untuk seluruh dokumen."""
    tokenized_docs = [tokenize(d["title"] + " " + d["text"]) for d in docs]
    query_terms = tokenize(query)
    doc_lengths = [len(d) for d in tokenized_docs]
    avgdl = sum(doc_lengths) / len(doc_lengths)
    n_docs = len(docs)
    document_frequency = Counter()
    for terms in tokenized_docs:
        for term in set(terms):
            document_frequency[term] += 1

    scores = []
    for index, terms in enumerate(tokenized_docs):
        tf = Counter(terms)
        score = 0.0
        for term in query_terms:
            if term not in document_frequency:
                continue
            df = document_frequency[term]
            # IDF BM25 dengan log yang aman untuk frekuensi dokumen.
            idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
            freq = tf[term]
            denominator = freq + k1 * (1 - b + b * doc_lengths[index] / avgdl)
            score += idf * (freq * (k1 + 1)) / denominator
        scores.append(score)
    return scores

def tfidf_fallback_scores(query, docs):
    """Alternatif tanpa instalasi tambahan; ini TF-IDF, bukan Dense Retrieval."""
    texts = [d["title"] + ". " + d["text"] for d in docs]
    tokenized = [tokenize(text) for text in texts]
    query_terms = tokenize(query)
    vocabulary = set(query_terms)
    for terms in tokenized:
        vocabulary.update(terms)

    n_docs = len(texts)
    document_frequency = Counter()
    for terms in tokenized:
        document_frequency.update(set(terms))

    def make_vector(terms):
        counts = Counter(terms)
        vector = {}
        for term in vocabulary:
            if counts[term]:
                idf = math.log((1 + n_docs) / (1 + document_frequency[term])) + 1
                vector[term] = (1 + math.log(counts[term])) * idf
        return vector

    def cosine(vec_a, vec_b):
        dot = sum(value * vec_b.get(term, 0.0) for term, value in vec_a.items())
        norm_a = math.sqrt(sum(value * value for value in vec_a.values()))
        norm_b = math.sqrt(sum(value * value for value in vec_b.values()))
        return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0

    query_vector = make_vector(query_terms)
    return [cosine(query_vector, make_vector(terms)) for terms in tokenized]


def dense_scores(query, docs, model=None):
    texts = [d["title"] + ". " + d["text"] for d in docs]
    if model is not None:
        doc_vectors = model.encode(texts, normalize_embeddings=True)
        query_vector = model.encode([query], normalize_embeddings=True)
        return cosine_similarity(query_vector, doc_vectors)[0]
    return tfidf_fallback_scores(query, docs)

def show_ranking(method, scores, docs):
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    print(f"\\n{method}")
    for rank, i in enumerate(order[:5], start=1):
        print(f"{rank}. {docs[i]['id']} | skor={scores[i]:.4f} | {docs[i]['title']}")

def main():
    model = None
    if HAS_SENTENCE_TRANSFORMERS:
        try:
            print("Memuat model Sentence-BERT multilingual...")
            model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        except Exception as error:
            print("Model Sentence-BERT tidak dapat dimuat:", error)
            print("Program beralih ke TF-IDF agar tetap dapat dijalankan.")
    else:
        print("Library sentence-transformers belum tersedia.")
        print("Program memakai TF-IDF sebagai alternatif sementara (bukan Dense Retrieval).")

    for number, query in enumerate(queries, start=1):
        print("\\n" + "=" * 80)
        print(f"QUERY {number}: {query}")
        bm25 = bm25_scores(query, documents)
        dense = dense_scores(query, documents, model)
        show_ranking("Peringkat BM25 manual (Top-5)", bm25, documents)
        method_name = ("Peringkat Dense Retrieval / Sentence-BERT (Top-5)"
                       if model is not None else
                       "Peringkat TF-IDF / Cosine Similarity (alternatif sementara, Top-5)")
        show_ranking(method_name, dense, documents)

if __name__ == "__main__":
    main()
