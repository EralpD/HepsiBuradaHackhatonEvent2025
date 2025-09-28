import pandas as pd
import re

# csv dosyasını oku
df = pd.read_csv("test.csv")

# türkçe karakter dönüşümü
def turkish_to_ascii(text):
    mapping = str.maketrans(
        "çğıöşüÇĞİÖŞÜ",
        "cgiosuCGIOSU"
    )
    return text.translate(mapping)
# adres temizleme fonksiyonu
def clean_address(addr):
    if pd.isna(addr):
        return " "
    addr = turkish_to_ascii(addr)  # türkçe karakterleri ingilizce yap
    addr = addr.lower()  # küçük harfe çevir
    addr = re.sub(r"[^a-z0-9]", " ", addr)  # özel işaretleri boşluk yap
    # özel kural: mahalle kısaltmalarını 'mahalle' yap
    addr = re.sub(r"\bmh\b|\bmah\b|\bmahale\b|\bmahalle\b|\bmahallesi\b", "mahallesi", addr)
    addr = re.sub(r"\bsk\b|\bso\b|\bsok\b|\bsokak\b|\bsokagi\b", "sokagi", addr)
    addr = re.sub(r"\bapt\b|\bapartman\b|\bapartmani\b", "apartmani", addr)
    addr = re.sub(r"\bcad\b|\bcd\b|\bcadd\b|\bcadde\b|\bcaddes\b", "caddesi", addr)
    addr = re.sub(r"\bsite\b", "sitesi", addr)
    addr = re.sub(r"\bmeydan\b|\bmeydani\b", "meydani", addr)
    addr = re.sub(r"\bbv\b|\bblv\b|\bbulv\b|\bvulvar\b", 'bulvari', addr)
    # içinde hem harf hem sayı olan kelimeleri sil
    addr = re.sub(r"\b(?=[a-z]\d)(?=\d[a-z])[a-z0-9]+\b", "", addr)
    # üç basamaktan küçük sayıları sil
    addr = re.sub(r"\b\d{1,2}\b", "", addr)
    # tek harfli kelimeleri sil
    addr = re.sub(r"\b[a-z]\b", "", addr)
    
    
    addr = re.sub(r"\bno\b|\bnolu\b|\bno lu\b|\bnumarali\b|\bnosu\b|\bnoda\b", '', addr)
    addr = re.sub(r"\bblok\b|\bblogu\b", '', addr)
    addr = re.sub(r"\bkat\b|\bkati\b", '', addr)
    addr = re.sub(r"\bdaire\b|\bdairesi\b", '', addr)

    # tekrar eden kelimeleri bire indir
    words = addr.split()
    seen = set()
    unique_words = []
    for w in words:
        if w not in seen:
            seen.add(w)
            unique_words.append(w)
    addr = " ".join(unique_words)
    # fazla boşlukları sil
    addr = re.sub(r"\s+", " ", addr).strip()  

    return addr

# temizleme işlemini uygula
df["address"] = df["address"].apply(clean_address)

# sonucu kaydet
df.to_csv("./clean_svm/train_test.csv", index=False)

print(df.head(10))