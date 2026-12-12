import json, csv
from pathlib import Path
from rag_engine import UNMRAG

ROOT = Path(__file__).parent
questions = json.loads((ROOT/"data"/"questions.json").read_text(encoding="utf-8"))
rag = UNMRAG()
rows = []
print("EVALUASI MANUAL RAG UNM MINI")
print("Skor 1=baik/terpenuhi, 0=tidak terpenuhi. Isi penilaian setelah membaca jawaban dan konteks.")
for item in questions:
    result = rag.answer(item["question"])
    ids = [d["id"] for d in result["contexts"]]
    print("\\n", item["id"], item["question"])
    print("Jawaban sistem:", result["answer"])
    print("Dokumen ditemukan:", ids, "| Relevan yang diharapkan:", item["relevant_doc"])
    faith = int(input("Faithfulness (0/1): "))
    relevance = int(input("Answer Relevance (0/1): "))
    precision = int(input("Context Precision (0/1): "))
    recall = int(item["relevant_doc"] in ids)
    print("Context Recall otomatis berbasis dokumen relevan:", recall)
    rows.append({"id":item["id"],"question":item["question"],"faithfulness":faith,
                 "answer_relevance":relevance,"context_precision":precision,
                 "context_recall":recall,"retrieved_ids":",".join(ids)})
out = ROOT/"evaluation_results.csv"
with out.open("w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
print("\\nRata-rata:")
for k in ["faithfulness","answer_relevance","context_precision","context_recall"]:
    print(k, round(sum(r[k] for r in rows)/len(rows),3))
print("Hasil tersimpan:",out)
