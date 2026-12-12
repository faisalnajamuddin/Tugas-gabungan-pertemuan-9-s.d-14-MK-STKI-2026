sinonim_kamus = {
    "murah": ["terjangkau", "ekonomis", "hemat"],
    "laptop": ["notebook", "komputer jinjing", "pc portabel"],
    "bagus": ["berkualitas", "hebat", "prima"]
}

def expand_query(query, kamus, max_sinonim=2): # penambahan maks 2 sinonim per token
    tokens = list(dict.fromkeys(query.lower().split()))
    hasil = list(tokens)

    for token in tokens:
        jumlah = 0
        for sinonim in kamus.get(token, []):
            if sinonim not in hasil:
                hasil.append(sinonim)
                jumlah += 1
            if jumlah == max_sinonim:
                break

    return " ".join(hasil)

# Uji coba
query = "laptop murah bagus"
print(expand_query(query, sinonim_kamus))