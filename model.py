import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.linear_model import SGDClassifier

# Eğitim ve test dosyalarını oku
train = pd.read_csv("./clean_svm/train_clean.csv").fillna("")  # train.csv -> id,address,label
test = pd.read_csv("./clean_svm/test_clean.csv").fillna("")    # test.csv  -> id,address

# Daha az RAM kullanmak için max_features düşürüldü
vectorizer = FeatureUnion([
    ("word_tfidf", TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),     # unigram + bigram
        max_features=15000,     # RAM dostu
        sublinear_tf=True
    )),
    ("char_tfidf", TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),     # 2-5 karakter
        max_features=20000,     # RAM dostu
        sublinear_tf=True
    ))
])

# Pipeline: TF-IDF + SGDClassifier (Linear SVM)
model = Pipeline([
    ("features", vectorizer),
    ("clf", SGDClassifier(
        loss="hinge",         # linear SVM
        max_iter=2000,
        tol=1e-3,
        n_jobs=-1,            # tüm CPU'ları kullan
        random_state=42,
        verbose=1
    ))
])

print("Model eğitiliyor... (bu işlem uzun sürebilir)")
model.fit(train["address"], train["label"])

# Test tahminleri
print("Test seti tahmin ediliyor...")
test_preds = model.predict(test["address"])

# Submission dosyası
submission = pd.DataFrame({
    "id": test["id"],
    "label": test_preds
})
submission.to_csv("submission_char_word_opt.csv", index=False)
print("submission_char_word_opt.csv oluşturuldu ✅")
