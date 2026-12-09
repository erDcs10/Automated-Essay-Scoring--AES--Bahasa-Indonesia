import re
import pickle
import joblib
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, classification_report

DATA_DIR = "."
CSV_PATH = f"{DATA_DIR}/dataset.csv"
W2V_MODEL_PATH = f"{DATA_DIR}/idwiki_word2vec.model"
W2V_VECTORS_PATH = f"{DATA_DIR}/idwiki_word2vec.model.wv.vectors.npy"
STOPWORDS_PATH = f"{DATA_DIR}/stopword_list.txt"
OUTPUT_BUNDLE = f"{DATA_DIR}/esai_w2v_bundle.joblib"

with open(STOPWORDS_PATH, "r", encoding="utf-8") as f:
    stopwords = set(line.strip().lower() for line in f if line.strip())

# Load Word2Vec vocabulary & vectors natively without gensim
class DummyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        class Dummy:
            def __init__(self, *args, **kwargs):
                self.__dict__.update(kwargs)
            def __setstate__(self, state):
                if isinstance(state, dict):
                    self.__dict__.update(state)
        return Dummy

print("Loading idwiki_word2vec vocabulary & vectors...")
with open(W2V_MODEL_PATH, "rb") as f:
    raw_model = DummyUnpickler(f, encoding="latin1").load()

vectors = np.load(W2V_VECTORS_PATH, mmap_mode="r")
vector_size = vectors.shape[1]

# Map word -> vector index (handles both Gensim 3.x and 4.x pickle structures)
wv_obj = getattr(raw_model, "wv", raw_model)
if hasattr(wv_obj, "key_to_index"):
    word_to_idx = wv_obj.key_to_index
elif hasattr(wv_obj, "vocab"):
    word_to_idx = {word: entry.index for word, entry in wv_obj.vocab.items()}
else:
    raise RuntimeError("Format vocabulary Word2Vec tidak dikenali.")

def get_essay_vector(text):
    cleaned = re.sub(r"[^a-z\s]", " ", str(text).lower())
    tokens = [w for w in cleaned.split() if w not in stopwords and len(w) > 1]
    indices = [word_to_idx[w] for w in tokens if w in word_to_idx]
    if not indices:
        return np.zeros(vector_size, dtype=np.float32)
    return np.mean(vectors[indices], axis=0)

# 1. Baca dataset & bersihkan
df = pd.read_csv(CSV_PATH, sep=None, engine="python").dropna(subset=["kelompok", "teks", "label"])
df["kelompok"] = df["kelompok"].astype(str).str.strip()
df["label"] = df["label"].astype(int)
kelompok_categories = sorted(df["kelompok"].unique().tolist())

# 2. Tambahkan Cross-Group Negative Sampling sebelum ekstraksi X dan y
neg_cross_rows = []
for grp in kelompok_categories:
    other_pos = df[(df["kelompok"] != grp) & (df["label"] == 1)]
    sample_n = min(120, len(other_pos))
    if sample_n > 0:
        sampled = other_pos.sample(n=sample_n, random_state=42).copy()
        sampled["kelompok"] = grp
        sampled["label"] = 0
        neg_cross_rows.append(sampled)

df = pd.concat([df] + neg_cross_rows, ignore_index=True)

def build_features(texts, kelompok_list):
    X_w2v = np.vstack([get_essay_vector(t) for t in texts])
    X_kel = np.zeros((len(texts), len(kelompok_categories)), dtype=np.float32)
    for i, k in enumerate(kelompok_list):
        if k in kelompok_categories:
            X_kel[i, kelompok_categories.index(k)] = 1.0
    return np.hstack([X_w2v, X_kel])

# 3. Ekstraksi fitur dan split dataset
print("Extracting Word2Vec features...")
X = build_features(df["teks"].tolist(), df["kelompok"].tolist())
y = df["label"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Training Model 2 (Random Forest)
print("Training Random Forest classifier...")
model_2 = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

start_time = time.time()
model_2.fit(X_train, y_train)
training_time = time.time() - start_time

# 5. Evaluasi Model 2
y_pred_m2 = model_2.predict(X_test)
acc_m2 = accuracy_score(y_test, y_pred_m2)
f1_mac_m2 = f1_score(y_test, y_pred_m2, average="macro")
kappa_m2 = cohen_kappa_score(y_test, y_pred_m2)

print("\n=== HASIL VALIDASI MODEL 2: WORD2VEC + RANDOM FOREST (ADVANCED) ===")
print(f"Training Time : {training_time:.2f} detik")
print(f"Accuracy      : {acc_m2:.4f}")
print(f"F1-Score (Mac): {f1_mac_m2:.4f}")
print(f"Cohen's Kappa : {kappa_m2:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_m2))

# 6. Simpan bundle model terlatih
joblib.dump({
    "classifier": model_2,
    "kelompok_categories": kelompok_categories,
    "stopwords": stopwords,
    "word_to_idx": word_to_idx,
    "vector_size": vector_size
}, OUTPUT_BUNDLE)

print(f"Saved trained model bundle to {OUTPUT_BUNDLE}")