import os
import re
import json
import time
import random
import difflib
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

st.set_page_config(page_title="AES Bahasa Indonesia - Question-Aware & Retrainable", layout="wide")


import base64
from pathlib import Path


def img_to_base64(image_path: str) -> str:
    path = Path(image_path)
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("utf-8")

def get_mime_type(image_path: str) -> str:
    ext = Path(image_path).suffix.lower()
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".svg": "image/svg+xml",
    }.get(ext, "image/png")

st.set_page_config(
    page_title="Automated Essay Scoring (AES)",
    page_icon="assets/logo_putih.png",  # otomatis jadi ikon tab browser
    layout="wide"
)

CUSTOM_CSV_PATH = "custom_dataset.csv"
CUSTOM_RUBRIC_PATH = "custom_rubrics.json"
MAX_Q_LEN = 40

DEFAULT_UKARA_RUBRICS = {
    "1": {
        "pertanyaan": "Informasi tambahan apa saja yang dibutuhkan agar prosedur percobaan hujan asam dengan cuka dan sampel batu dapat direplikasi secara akurat?",
        "keywords": "jenis sampel, jumlah cuka, ukuran wadah, mengukur massa, waktu",
        "contoh": "Diperlukan informasi jenis dan ukuran tiap sampel batu, volume cuka yang digunakan, ukuran serta bahan wadah yang sama, dan cara mengukur massa sampel."
    },
    "3": {
        "pertanyaan": "Jelaskan persamaan antara panda di Tiongkok dan koala di Australia serta perbedaan keduanya dengan ular piton!",
        "keywords": "spesialis, satu makanan, bambu, daun eucalyptus, generalis, beragam makanan",
        "contoh": "Panda dan koala sama-sama hewan spesialis pemakan satu jenis makanan (bambu dan daun eucalyptus), sedangkan piton adalah generalis pemakan berbagai mangsa."
    },
    "4": {
        "pertanyaan": "Jelaskan arti dan peran penting kata 'invasif' dalam artikel mengenai ular piton dan kadal monitor di Everglades!",
        "keywords": "mengganggu ekosistem, bukan habitat asli, tidak ada predator alami, mengancam spesies asli, populasi",
        "contoh": "Invasif berarti spesies asing di luar habitat aslinya tanpa predator alami sehingga populasinya tidak terkendali dan mengancam spesies asli serta ekosistem."
    },
    "5": {
        "pertanyaan": "Jelaskan empat tahapan utama proses sintesis protein mulai dari mRNA hingga terbentuknya rantai polipeptida!",
        "keywords": "mRNA ke ribosom, tRNA asam amino, kodon antikodon, ikatan peptida, kodon stop",
        "contoh": "mRNA menuju ribosom, tRNA membawa asam amino sesuai pasangan kodon-antikodon, asam amino membentuk ikatan peptida, dan proses berulang hingga kodon stop."
    },
    "6": {
        "pertanyaan": "Jelaskan tiga mekanisme sel memindahkan zat melintasi membran sel beserta perbedaan kebutuhan energinya!",
        "keywords": "difusi, osmosis, transpor aktif, konsentrasi tinggi ke rendah, energi",
        "contoh": "Difusi memindahkan zat dari konsentrasi tinggi ke rendah tanpa energi, osmosis memindahkan air melewati membran, dan transpor aktif memerlukan energi melawan gradien konsentrasi."
    },
    "7": {
        "pertanyaan": "Berdasarkan percakapannya dengan Anna dan Bibi, sifat apa yang menggambarkan karakter Rose? Jelaskan buktinya!",
        "keywords": "bijaksana, peduli, penuh pengertian, optimis, keluarga",
        "contoh": "Rose bijaksana, peduli, dan penuh pengertian karena menahan keluhannya demi menjaga perasaan bibinya serta memahami alasan ayahnya bekerja di Los Angeles demi keluarga."
    },
    "8": {
        "pertanyaan": "Bagaimana latar belakang masa lalu Mr. Leonard memengaruhi cara pandang dan tindakan Paul dalam cerita?",
        "keywords": "tidak bisa membaca, pelari, kehilangan beasiswa, kesamaan, berlatih bersama, pantang menyerah",
        "contoh": "Paul menyadari kesamaan bahwa keduanya kesulitan membaca meski Mr. Leonard pelari berprestasi yang kehilangan beasiswa, sehingga Paul termotivasi berlatih membaca bersama."
    },
    "9": {
        "pertanyaan": "Bagaimana cara penulis menyusun struktur artikel tentang sampah antariksa (space junk) dari awal hingga akhir?",
        "keywords": "pengantar, subjudul, definisi sampah antariksa, tabrakan luar angkasa, kesimpulan",
        "contoh": "Penulis membuka dengan pengantar yang menarik, membagi pembahasan ke dalam subjudul dari definisi hingga risiko tabrakan, dan menutup dengan kesimpulan dampak seriusnya."
    },
    "10": {
        "pertanyaan": "Warna cat apa yang paling tepat untuk rumah anjing agar tetap sejuk di cuaca panas berdasarkan percobaan tutup wadah?",
        "keywords": "putih, memantulkan sinar matahari, suhu terendah, hitam menyerap panas",
        "contoh": "Warna putih paling tepat karena memantulkan sinar matahari dan menghasilkan suhu paling rendah, sedangkan warna hitam menyerap panas."
    },
    "A": {
        "pertanyaan": "Tantangan atau dampak apa yang dihadapi masyarakat ketika harus berpindah ke lingkungan tempat tinggal yang baru?",
        "keywords": "beradaptasi, lingkungan baru, ekonomi, pekerjaan, tempat tinggal, kesehatan",
        "contoh": "Masyarakat akan kesulitan beradaptasi dengan lingkungan baru serta menghadapi tantangan tempat tinggal, kesehatan, dan penyesuaian ekonomi maupun pekerjaan."
    },
    "B": {
        "pertanyaan": "Mengapa sebagian orang memilih menyumbangkan pakaian bekas dibandingkan membuangnya menurut bacaan tersebut?",
        "keywords": "prihatin pekerja pabrik, produksi beretika, kasihan, menyumbang",
        "contoh": "Karena mereka prihatin terhadap kondisi pekerja pabrik pakaian dan meyakini menyumbang dapat mendorong produksi pakaian yang lebih beretika."
    },
}


# ==========================================================
# 1. ARSITEKTUR MODEL 3: QUESTION-AWARE CROSS-ATTENTION CNN-BiLSTM
# ==========================================================
class QuestionAwareCNNBiLSTM(nn.Module):
    def __init__(self, embedding_matrix, num_groups, dropout_rate=0.35):
        super().__init__()
        num_embeddings, emb_dim = embedding_matrix.shape
        self.embedding = nn.Embedding.from_pretrained(
            torch.tensor(embedding_matrix, dtype=torch.float32),
            freeze=True,
            padding_idx=0
        )
        # Multi-scale 1D-CNN: menangkap frasa 2-kata (bigram) & 3-kata (trigram) seperti "tidak mencair"
        self.conv_bi = nn.Conv1d(in_channels=emb_dim, out_channels=64, kernel_size=2, padding=1)
        self.conv_tri = nn.Conv1d(in_channels=emb_dim, out_channels=64, kernel_size=3, padding=1)
        self.relu = nn.ReLU()

        self.bilstm = nn.LSTM(
            input_size=128,
            hidden_size=64,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        # Self-Attention gate untuk menyoroti kata kunci & kata negasi penting dalam kalimat
        self.self_attn = nn.Linear(128, 1)
        self.dropout = nn.Dropout(dropout_rate)

        # Fitur interaksi NLI: [ans_pool (128), q_aligned_pool (128), |ans - q| (128), ans * q (128), group_onehot]
        combined_dim = (128 * 4) + num_groups
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 160),
            nn.LayerNorm(160),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(160, 2)
        )

    def encode_text(self, seq):
        emb = self.embedding(seq)                                                # (B, L, E)
        emb_t = emb.transpose(1, 2)                                              # (B, E, L)
        c2 = self.relu(self.conv_bi(emb_t))[:, :, :seq.size(1)]                  # (B, 64, L)
        c3 = self.relu(self.conv_tri(emb_t))                                     # (B, 64, L)
        conv_out = torch.cat([c2, c3], dim=1).transpose(1, 2)                    # (B, L, 128)
        lstm_out, _ = self.bilstm(conv_out)                                      # (B, L, 128)
        mask = (seq != 0).unsqueeze(-1).float()                                  # (B, L, 1)
        return lstm_out, mask

    def forward(self, ans_seq, q_seq, group_onehot, return_attn=False):
        ans_out, ans_mask = self.encode_text(ans_seq)  # (B, La, 128)
        q_out, q_mask = self.encode_text(q_seq)        # (B, Lq, 128)

        # 1. Cross-Attention: Jawaban memperhatikan bagian relevan pada Soal
        attn_scores = torch.bmm(ans_out, q_out.transpose(1, 2)) / (128.0 ** 0.5)
        attn_scores = attn_scores.masked_fill(q_mask.transpose(1, 2) == 0, -1e9)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        aligned_q = torch.bmm(attn_weights, q_out)

        # 2. Self-Attention Pooling pada Jawaban (mencegah kata negasi tenggelam oleh rata-rata)
        s_scores = self.self_attn(ans_out).masked_fill(ans_mask == 0, -1e9)      # (B, La, 1)
        s_weights = torch.softmax(s_scores, dim=1)                               # (B, La, 1)

        ans_pool = (ans_out * s_weights).sum(dim=1)
        q_aligned_pool = (aligned_q * s_weights).sum(dim=1)

        # 3. Penalaran NLI (Kecocokan & Kontradiksi Semantik)
        diff_feat = torch.abs(ans_pool - q_aligned_pool)
        prod_feat = ans_pool * q_aligned_pool

        combined = torch.cat([ans_pool, q_aligned_pool, diff_feat, prod_feat, group_onehot], dim=1)
        logits = self.classifier(self.dropout(combined))
        if return_attn:
            return logits, attn_weights
        return logits

# ==========================================================
# 2. LOAD MODEL & KAMUS WORD2VEC
# ==========================================================
def build_dl_embedding_matrix(raw_vectors, full_word_to_idx, sorted_vocab=None):
    embed_dim = raw_vectors.shape[1]
    if sorted_vocab is not None:
        sub_vectors = np.array([raw_vectors[full_word_to_idx[w]] for w in sorted_vocab], dtype=np.float32)
        norms = np.linalg.norm(sub_vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        sub_vectors = sub_vectors / norms
        emb_matrix = np.vstack([np.zeros((1, embed_dim), dtype=np.float32), sub_vectors])
        word_to_pad_idx = {w: i + 1 for i, w in enumerate(sorted_vocab)}
    else:
        norms = np.linalg.norm(raw_vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        norm_vectors = (raw_vectors / norms).astype(np.float32)
        emb_matrix = np.vstack([np.zeros((1, embed_dim), dtype=np.float32), norm_vectors])
        word_to_pad_idx = {w: idx + 1 for w, idx in full_word_to_idx.items()}
    return emb_matrix, word_to_pad_idx


def load_all_rubrics():
    rubrics = dict(DEFAULT_UKARA_RUBRICS)
    if os.path.exists(CUSTOM_RUBRIC_PATH):
        with open(CUSTOM_RUBRIC_PATH, "r", encoding="utf-8") as f:
            rubrics.update(json.load(f))
    return rubrics


# ==========================================================
# 3. FUNGSI AUGMENTASI & RETRAINING SATU KLIK
# ==========================================================
def get_synonym_w2v(word, top_vectors):
    w_idx = bundle_ml["word_to_idx"].get(word, -1)
    if w_idx < 0 or w_idx >= len(top_vectors):
        return word
    vec = top_vectors[w_idx]
    sims = np.dot(top_vectors, vec)
    top_indices = np.argsort(sims)[::-1][1:4]
    candidates = [idx_to_word[i] for i in top_indices if sims[i] > 0.65 and idx_to_word[i].isalpha()]
    return random.choice(candidates) if candidates else word


def augment_seed_examples(seed_rows, n_aug=14):
    random.seed(42)
    top_limit = min(25000, len(raw_vectors))
    top_vectors = np.array(raw_vectors[:top_limit], dtype=np.float32)
    norms = np.linalg.norm(top_vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    top_vectors = top_vectors / norms

    expanded = []
    for row in seed_rows:
        base_text = row["teks"].strip()
        if not base_text:
            continue
        words = base_text.lower().split()
        variants = {base_text}
        for _ in range(n_aug):
            new_w = words.copy()
            op = random.choice(["synonym", "swap", "drop"])
            if op == "synonym" and len(new_w) >= 3:
                idx = random.randint(0, len(new_w) - 1)
                new_w[idx] = get_synonym_w2v(new_w[idx], top_vectors)
            elif op == "swap" and len(new_w) >= 3:
                idx = random.randint(0, len(new_w) - 2)
                new_w[idx], new_w[idx + 1] = new_w[idx + 1], new_w[idx]
            elif op == "drop" and len(new_w) >= 5:
                new_w.pop(random.randint(0, len(new_w) - 1))
            variants.add(" ".join(new_w))
        for v in variants:
            expanded.append({"kelompok": str(row["kelompok"]).strip(), "teks": v, "label": int(row["label"])})
    return pd.DataFrame(expanded)

# Kata negasi & kausalitas wajib dipertahankan agar makna kalimat tidak terbalik
CRITICAL_LOGIC_WORDS = {
    "tidak", "tak", "bukan", "tanpa", "belum", "jangan", "bukanlah", "tidaklah",
    "karena", "sebab", "akibat", "sehingga", "maka", "namun", "tetapi", "sedangkan",
    "melainkan", "kecuali", "hanya", "semua", "bisa", "dapat", "gagal", "berhasil"
}

def get_active_stopwords():
    return set(bundle_ml["stopwords"]) - CRITICAL_LOGIC_WORDS


def generate_hard_negatives(df_base, rubric_map):
    """Membuat sampel jebakan proporsional agar model tetap adil pada jawaban benar."""
    rng = random.Random(42)
    hard_rows = []
    neg_inserts = ["tidak", "bukan", "tanpa"]

    for grp, grp_df in df_base.groupby("kelompok"):
        pos_texts = grp_df[grp_df["label"] == 1]["teks"].tolist()
        if not pos_texts:
            continue

        # 1. Jebakan Negasi (15 sampel per kelompok)
        for txt in rng.sample(pos_texts, min(15, len(pos_texts))):
            words = str(txt).split()
            if len(words) >= 3:
                pos_idx = rng.randint(1, min(4, len(words) - 1))
                words.insert(pos_idx, rng.choice(neg_inserts))
                hard_rows.append({"kelompok": grp, "teks": " ".join(words), "label": 0})

        # 2. Jebakan Keyword Stuffing Acak (10 sampel per kelompok)
        for txt in rng.sample(pos_texts, min(10, len(pos_texts))):
            words = [w for w in re.sub(r"[^a-z\s]", " ", str(txt).lower()).split() if len(w) > 3]
            if len(words) >= 5:
                rng.shuffle(words)
                hard_rows.append({"kelompok": grp, "teks": " ".join(words[:7]), "label": 0})

        # 3. Jebakan Copy-Paste Soal Mentah (5 sampel per kelompok)
        q_text = rubric_map.get(str(grp), {}).get("pertanyaan", "")
        if q_text.strip():
            for _ in range(5):
                hard_rows.append({"kelompok": grp, "teks": q_text.strip(), "label": 0})

    return pd.DataFrame(hard_rows)

def retrain_both_models(progress_bar, status_text):
    t_total = time.time()
    stopwords = bundle_ml["stopwords"]
    full_word_to_idx = bundle_ml["word_to_idx"]
    vec_size = bundle_ml["vector_size"]
    max_len = ckpt["max_len"]

    # 1. Gabungkan dataset.csv asli + custom_dataset.csv
    status_text.info("Langkah 1/4: Menggabungkan dataset UKARA dengan soal tambahan...")
    df_orig = pd.read_csv("dataset.csv", sep=None, engine="python").dropna(subset=["kelompok", "teks", "label"])
    df_orig["kelompok"] = df_orig["kelompok"].astype(str).str.strip()

    if os.path.exists(CUSTOM_CSV_PATH):
        df_custom = pd.read_csv(CUSTOM_CSV_PATH).dropna(subset=["kelompok", "teks", "label"])
        df_custom["kelompok"] = df_custom["kelompok"].astype(str).str.strip()
        df_all = pd.concat(
            [df_orig[["kelompok", "teks", "label"]], df_custom[["kelompok", "teks", "label"]]],
            ignore_index=True
        )
    else:
        df_all = df_orig[["kelompok", "teks", "label"]].copy()

    # Tambahkan sampel negatif lintas-kelompok agar model belajar mencocokkan soal & jawaban
    neg_cross_rows = []
    for grp in df_all["kelompok"].unique():
        other_pos = df_all[(df_all["kelompok"] != grp) & (df_all["label"] == 1)]
        sample_n = min(35, len(other_pos))
        if sample_n > 0:
            sampled = other_pos.sample(n=sample_n, random_state=42).copy()
            sampled["kelompok"] = grp
            sampled["label"] = 0
            neg_cross_rows.append(sampled)

    df_all = pd.concat([df_all] + neg_cross_rows, ignore_index=True)
    rubric_map = load_all_rubrics()
    df_hard_neg = generate_hard_negatives(df_all, rubric_map)
    df_all = pd.concat([df_all, df_hard_neg], ignore_index=True)

    new_categories = sorted(
        df_all["kelompok"].unique().tolist(),
        key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else x)
    )
    cat_to_idx = {c: i for i, c in enumerate(new_categories)}
    y_all = df_all["label"].astype(int).values
    progress_bar.progress(20)

    # Ambil peta pertanyaan semua kelompok (bawaan + custom)
    rubric_map = load_all_rubrics()

    # 2. Bangun kosakata aktif (Jawaban + Pertanyaan) & ekstraksi fitur
    status_text.info("Langkah 2/4: Mengekstraksi fitur soal, jawaban & urutan token...")
    tokenized_texts = []
    dataset_vocab = set()

    for kel_key, r_info in rubric_map.items():
        q_clean = re.sub(r"[^a-z\s]", " ", str(r_info.get("pertanyaan", "")).lower())
        for w in q_clean.split():
            if w not in stopwords and len(w) > 1 and w in full_word_to_idx:
                dataset_vocab.add(w)

    for text in df_all["teks"]:
        cleaned = re.sub(r"[^a-z\s]", " ", str(text).lower())
        tokens = [w for w in cleaned.split() if w not in stopwords and len(w) > 1]
        tokenized_texts.append(tokens)
        for w in tokens:
            if w in full_word_to_idx:
                dataset_vocab.add(w)

    for w in CRITICAL_LOGIC_WORDS:
        if w in full_word_to_idx:
            dataset_vocab.add(w)

    new_sorted_vocab = sorted(dataset_vocab)
    new_emb_matrix, new_word_to_pad_idx = build_dl_embedding_matrix(
        raw_vectors, full_word_to_idx, new_sorted_vocab
    )

    # Pre-tokenize pertanyaan tiap kelompok
    group_q_indices = {}
    for kel_str in new_categories:
        q_str = rubric_map.get(str(kel_str), {}).get("pertanyaan", f"pertanyaan kelompok {kel_str}")
        q_clean = re.sub(r"[^a-z\s]", " ", str(q_str).lower())
        q_toks = [w for w in q_clean.split() if w not in stopwords and len(w) > 1]
        group_q_indices[kel_str] = [new_word_to_pad_idx[w] for w in q_toks if w in new_word_to_pad_idx][:MAX_Q_LEN]

    n_samples = len(df_all)
    X_w2v = np.zeros((n_samples, vec_size), dtype=np.float32)
    X_seq = np.zeros((n_samples, max_len), dtype=np.int64)
    X_q_seq = np.zeros((n_samples, MAX_Q_LEN), dtype=np.int64)
    X_kel = np.zeros((n_samples, len(new_categories)), dtype=np.float32)

    for i, (tokens, kel) in enumerate(zip(tokenized_texts, df_all["kelompok"])):
        w_indices = [full_word_to_idx[w] for w in tokens if w in full_word_to_idx]
        if w_indices:
            X_w2v[i] = np.mean(raw_vectors[w_indices], axis=0)

        p_indices = [new_word_to_pad_idx[w] for w in tokens if w in new_word_to_pad_idx][:max_len]
        X_seq[i, :len(p_indices)] = p_indices

        q_indices = group_q_indices.get(kel, [])
        X_q_seq[i, :len(q_indices)] = q_indices

        X_kel[i, cat_to_idx[kel]] = 1.0

    X_ml = np.hstack([X_w2v, X_kel])
    progress_bar.progress(45)

    # 3. Retrain Model 2: Random Forest
    status_text.info("Langkah 3/4: Melatih ulang Model 2 (Random Forest)...")
    old_clf = bundle_ml["classifier"]
    rf_new = RandomForestClassifier(
        n_estimators=getattr(old_clf, "n_estimators", 250),
        max_depth=getattr(old_clf, "max_depth", 20),
        min_samples_split=getattr(old_clf, "min_samples_split", 5),
        min_samples_leaf=getattr(old_clf, "min_samples_leaf", 2),
        max_features=getattr(old_clf, "max_features", "sqrt"),
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
    rf_new.fit(X_ml, y_all)

    joblib.dump({
        "classifier": rf_new,
        "kelompok_categories": new_categories,
        "stopwords": stopwords,
        "word_to_idx": full_word_to_idx,
        "vector_size": vec_size
    }, "esai_w2v_bundle.joblib")
    progress_bar.progress(65)

    # 4. Retrain Model 3: Question-Aware Cross-Attention CNN-BiLSTM
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    status_text.info(f"Langkah 4/4: Melatih ulang Model 3 (Question-Aware CNN-BiLSTM) pada {device.type.upper()}...")

    dl_new = QuestionAwareCNNBiLSTM(
        new_emb_matrix, len(new_categories), dropout_rate=ckpt["dropout_rate"]
    ).to(device)
    class_counts = np.bincount(y_all)
    ratio_0_to_1 = class_counts[0] / max(1, class_counts[1])
    # Beri sedikit dorongan pada kelas 1 agar tidak terlalu pelit meluluskan jawaban benar
    w_tensor = torch.tensor([1.0, min(1.35, max(1.0, ratio_0_to_1 * 0.9))], dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=w_tensor)
    optimizer = torch.optim.AdamW(dl_new.parameters(), lr=1.5e-3, weight_decay=1e-4)
    
    ds = TensorDataset(
        torch.tensor(X_seq),
        torch.tensor(X_q_seq),
        torch.tensor(X_kel),
        torch.tensor(y_all, dtype=torch.long)
    )
    loader = DataLoader(ds, batch_size=64, shuffle=True)

    epochs_retrain = 10
    dl_new.train()
    for ep in range(epochs_retrain):
        for b_seq, b_q, b_kel, b_y in loader:
            b_seq, b_q, b_kel, b_y = b_seq.to(device), b_q.to(device), b_kel.to(device), b_y.to(device)
            optimizer.zero_grad()
            loss = criterion(dl_new(b_seq, b_q, b_kel), b_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dl_new.parameters(), 1.0)
            optimizer.step()
        progress_bar.progress(65 + int(35 * (ep + 1) / epochs_retrain))

    torch.save({
        "model_state_dict": dl_new.cpu().state_dict(),
        "kelompok_categories": new_categories,
        "sorted_vocab": new_sorted_vocab,
        "max_len": max_len,
        "max_q_len": MAX_Q_LEN,
        "dropout_rate": ckpt["dropout_rate"],
        "arch": "QuestionAwareCNNBiLSTM"
    }, "best_dl_cnn_bilstm.pt")

    return len(df_all), len(new_categories), time.time() - t_total


# ==========================================================
# 4. FUNGSI ANALISIS RUBRIK (PENJELAS TRANSPARAN) & PREDIKSI
# ==========================================================
def clean_and_fix_typos(text, reference_words=None):
    cleaned = re.sub(r"[^a-z\s]", " ", str(text).lower())
    active_sw = get_active_stopwords()
    raw_tokens = [w for w in cleaned.split() if w not in active_sw and len(w) > 1]
    fixed_tokens, typo_corrections = [], []
    ref_pool = list(set(reference_words)) if reference_words else []

    for tok in raw_tokens:
        if tok in ref_pool:
            fixed_tokens.append(tok)
            continue
        close_ref = difflib.get_close_matches(tok, ref_pool, n=1, cutoff=0.80)
        if close_ref:
            fixed_tokens.append(close_ref[0])
            typo_corrections.append(f"`{tok}` → `{close_ref[0]}`")
            continue
        if tok in bundle_ml["word_to_idx"]:
            fixed_tokens.append(tok)
        else:
            close_vocab = difflib.get_close_matches(tok, vocab_list[:35000], n=1, cutoff=0.86)
            if close_vocab:
                fixed_tokens.append(close_vocab[0])
                typo_corrections.append(f"`{tok}` → `{close_vocab[0]}`")
            else:
                fixed_tokens.append(tok)
    return fixed_tokens, typo_corrections


def get_unit_word_vec(word):
    idx = bundle_ml["word_to_idx"].get(word, -1)
    if idx < 0:
        return None
    vec = np.array(raw_vectors[idx], dtype=np.float32)
    norm = np.linalg.norm(vec)
    return (vec / norm) if norm > 0 else None


def get_sentence_embedding(tokens):
    vecs = [get_unit_word_vec(w) for w in tokens]
    vecs = [v for v in vecs if v is not None]
    if not vecs:
        return None
    avg = np.mean(vecs, axis=0)
    norm = np.linalg.norm(avg)
    return (avg / norm) if norm > 0 else None


def cosine_sim(v1, v2):
    if v1 is None or v2 is None:
        return 0.0
    return float(np.clip(np.dot(v1, v2), 0.0, 1.0))


_GLOBAL_MEAN_VEC = None

def get_centered_embedding(tokens):
    global _GLOBAL_MEAN_VEC
    w2i = bundle_ml["word_to_idx"]
    if _GLOBAL_MEAN_VEC is None:
        sample_vecs = raw_vectors[:min(3000, len(raw_vectors))]
        _GLOBAL_MEAN_VEC = np.mean(sample_vecs, axis=0)

    valid_vecs = [raw_vectors[w2i[w]] - _GLOBAL_MEAN_VEC for w in tokens if w in w2i]
    if not valid_vecs:
        return np.zeros(raw_vectors.shape[1], dtype=np.float32)
    mean_v = np.mean(valid_vecs, axis=0)
    norm = np.linalg.norm(mean_v)
    return mean_v / (norm + 1e-9)


def analyze_rubric_fairly(essay_text, question_text, keywords_str, sample_answer_text=""):
    raw_keywords = [k.strip().lower() for k in keywords_str.split(",") if k.strip()]
    ref_words = [w for kw in raw_keywords for w in kw.split()]

    essay_tokens, typo_notes = clean_and_fix_typos(essay_text, reference_words=ref_words)
    essay_vec = get_sentence_embedding(essay_tokens)

    q_tokens_raw, _ = clean_and_fix_typos(question_text)
    q_set = set(q_tokens_raw)
    content_tokens = [t for t in essay_tokens if t not in q_set] or essay_tokens

    ref_topic_tokens = list(q_tokens_raw) + ref_words
    if sample_answer_text.strip():
        ans_tokens_raw, _ = clean_and_fix_typos(sample_answer_text, reference_words=ref_words)
        ref_topic_tokens += ans_tokens_raw
    else:
        ans_tokens_raw = []

    topic_sim = float(np.dot(
        get_centered_embedding(content_tokens),
        get_centered_embedding(ref_topic_tokens)
    ))

    kw_results = []
    matched_score = 0.0
    valid_kw_count = 0

    for kw in raw_keywords:
        kw_tokens = [w for w in re.sub(r"[^a-z\s]", " ", kw).split() if len(w) > 1]
        if not kw_tokens:
            continue
        valid_kw_count += 1

        if all(w in essay_tokens for w in kw_tokens):
            kw_results.append((kw, "Terpenuhi (Cocok / Koreksi Typo)", 1.0))
            matched_score += 1.0
            continue

        kw_vec = get_sentence_embedding(kw_tokens)
        best_sim, best_word = 0.0, ""
        for etok in content_tokens:
            sim = cosine_sim(kw_vec, get_unit_word_vec(etok))
            if sim > best_sim:
                best_sim, best_word = sim, etok

        if best_sim >= 0.62:
            kw_results.append((kw, f"Terpenuhi via Sinonim (`{best_word}`, kemiripan {best_sim:.0%})", 0.90))
            matched_score += 0.90
        elif best_sim >= 0.48:
            kw_results.append((kw, f"Mendekati Konsep (`{best_word}`, kemiripan {best_sim:.0%})", 0.55))
            matched_score += 0.55
        else:
            kw_results.append((kw, "Belum Muncul Eksplisit (Dinilai via Penalaran Soal-Jawaban DL)", 0.0))

    kw_coverage = (matched_score / valid_kw_count) if valid_kw_count > 0 else 0.5

    if ans_tokens_raw:
        ans_content = [t for t in ans_tokens_raw if t not in q_set and len(t) > 2] or ans_tokens_raw
        sim_sample = float(np.dot(
            get_centered_embedding(content_tokens),
            get_centered_embedding(ans_content)
        ))
        sim_sample_norm = max(0.0, sim_sample)
        fair_score = (0.50 * kw_coverage) + (0.50 * sim_sample_norm)
    else:
        sim_sample = None
        fair_score = kw_coverage

    sim_question = cosine_sim(essay_vec, get_sentence_embedding(q_tokens_raw))

    return {
        "essay_tokens": essay_tokens,
        "typo_notes": typo_notes,
        "kw_results": kw_results,
        "kw_coverage": kw_coverage,
        "sim_question": sim_question,
        "sim_sample": sim_sample,
        "topic_sim": topic_sim,
        "fair_score": float(np.clip(fair_score, 0.0, 1.0))
    }


def predict_ml(tokens, kelompok):
    indices = [bundle_ml["word_to_idx"][w] for w in tokens if w in bundle_ml["word_to_idx"]]
    vec = np.mean(raw_vectors[indices], axis=0) if indices else np.zeros(bundle_ml["vector_size"], dtype=np.float32)
    kel_oh = np.zeros(len(bundle_ml["kelompok_categories"]), dtype=np.float32)
    if str(kelompok) in bundle_ml["kelompok_categories"]:
        kel_oh[bundle_ml["kelompok_categories"].index(str(kelompok))] = 1.0
    feat = np.hstack([vec, kel_oh]).reshape(1, -1)
    proba = bundle_ml["classifier"].predict_proba(feat)[0]
    return int(np.argmax(proba)), float(proba[1])


def predict_dl_with_xai(essay_tokens, question_text, kelompok):
    max_len = ckpt["max_len"]
    max_q_len = ckpt.get("max_q_len", MAX_Q_LEN)

    # Encode Jawaban
    valid_tokens = [w for w in essay_tokens if w in word_to_pad_idx][:max_len]
    seq = [word_to_pad_idx[w] for w in valid_tokens] + [0] * (max_len - len(valid_tokens))

    # Encode Pertanyaan secara langsung
    q_tokens, _ = clean_and_fix_typos(question_text)
    valid_q_tokens = [w for w in q_tokens if w in word_to_pad_idx][:max_q_len]
    q_seq = [word_to_pad_idx[w] for w in valid_q_tokens] + [0] * (max_q_len - len(valid_q_tokens))

    # One-hot kelompok (jika soal baru di luar daftar, vektor nol agar murni menilai dari teks soal)
    kel_oh = np.zeros(len(ckpt["kelompok_categories"]), dtype=np.float32)
    if str(kelompok) in ckpt["kelompok_categories"]:
        kel_oh[ckpt["kelompok_categories"].index(str(kelompok))] = 1.0

    model_dl.eval()
    with torch.no_grad():
        seq_t = torch.tensor([seq], dtype=torch.long)
        q_t = torch.tensor([q_seq], dtype=torch.long)
        kel_t = torch.tensor([kel_oh], dtype=torch.float32)
        logits, attn_weights = model_dl(seq_t, q_t, kel_t, return_attn=True)
        proba = torch.softmax(logits, dim=1).numpy()[0]

    # Ekstrak kata jawaban yang paling tinggi perhatiannya terhadap teks soal (Cross-Attention XAI)
    focus_tokens = []
    if len(valid_tokens) > 0:
        # Rata-rata perhatian tiap token jawaban ke seluruh token soal
        word_importance = attn_weights[0, :len(valid_tokens), :].max(dim=-1).values.numpy()
        top_idx = np.argsort(word_importance)[::-1][:5]
        focus_tokens = [valid_tokens[i] for i in top_idx]

    return int(np.argmax(proba)), float(proba[1]), focus_tokens

def apply_linguistic_sanity_guard(prob_dl, essay_tokens, question_text):
    q_tokens, _ = clean_and_fix_typos(question_text)
    if len(essay_tokens) == 0:
        return 0.0
    if q_tokens and len(essay_tokens) >= 4:
        overlap = len(set(essay_tokens) & set(q_tokens)) / len(set(essay_tokens))
        # Hanya hukum jika >=90% kata menyalin persis pertanyaan tanpa tambahan jawaban
        if overlap >= 0.90 and len(essay_tokens) <= len(q_tokens) + 1:
            return prob_dl * 0.30
    return prob_dl

@st.cache_resource
def load_resources():
    global bundle_ml, ckpt, raw_vectors  # Pastikan global agar terbaca oleh retrain_both_models

    # JIKA FILE MODEL BELUM ADA (Misal baru deploy di Streamlit Cloud)
    has_vectors = os.path.exists("idwiki_word2vec.model.wv.vectors.npy") or os.path.exists("cloud_vectors.npy")
    if not (os.path.exists("esai_w2v_bundle.joblib") and os.path.exists("best_dl_cnn_bilstm.pt") and has_vectors):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        
        # 1. Buat vektor kata ringan pengganti idwiki_word2vec dari dataset.csv
        df_init = pd.read_csv("dataset.csv", sep=None, engine="python").dropna(subset=["teks"])
        vec = TfidfVectorizer(min_df=2, max_features=12000).fit(df_init["teks"].astype(str).str.lower())
        raw_vectors = TruncatedSVD(n_components=100, random_state=42).fit_transform(
            vec.transform(df_init["teks"].astype(str).str.lower()).T
        ).astype(np.float32)
        
        np.save("cloud_vectors.npy", raw_vectors)

        # 2. Siapkan stopwords & dictionary awal
        sw = set(open("stopword_list.txt").read().splitlines()) if os.path.exists("stopword_list.txt") else set()
        bundle_ml = {
            "stopwords": sw,
            "word_to_idx": vec.vocabulary_,
            "vector_size": 100,
            "classifier": None
        }
        ckpt = {"max_len": 80, "dropout_rate": 0.35}
        
        # 3. Buat dummy progress bar agar tidak error saat dipanggil tanpa UI
        class DummyUI:
            def progress(self, val): pass
            def info(self, msg): pass
            
        # 4. Jalankan fungsi retrain asli milikmu untuk men-generate .joblib & .pt!
        retrain_both_models(DummyUI(), DummyUI())

    bundle_ml = joblib.load("esai_w2v_bundle.joblib")
    vec_file = "idwiki_word2vec.model.wv.vectors.npy" if os.path.exists("idwiki_word2vec.model.wv.vectors.npy") else "cloud_vectors.npy"
    raw_vectors = np.load(vec_file, mmap_mode="r")
    full_word_to_idx = bundle_ml["word_to_idx"]
    idx_to_word = {idx: w for w, idx in full_word_to_idx.items()}
    vocab_list = list(full_word_to_idx.keys())

    ckpt = torch.load("best_dl_cnn_bilstm.pt", map_location="cpu")
    sorted_vocab = ckpt.get("sorted_vocab", None)
    emb_matrix, word_to_pad_idx = build_dl_embedding_matrix(raw_vectors, full_word_to_idx, sorted_vocab)

    model_dl = QuestionAwareCNNBiLSTM(
        emb_matrix,
        len(ckpt["kelompok_categories"]),
        dropout_rate=ckpt["dropout_rate"]
    )
    is_qa_ready = True
    try:
        model_dl.load_state_dict(ckpt["model_state_dict"])
    except RuntimeError:
        # Checkpoint masih menggunakan arsitektur lama; perlu 1x klik Retraining di Tab 2
        is_qa_ready = False

    model_dl.eval()
    return bundle_ml, raw_vectors, emb_matrix, model_dl, ckpt, word_to_pad_idx, vocab_list, idx_to_word, is_qa_ready


(
    bundle_ml, raw_vectors, emb_matrix,
    model_dl, ckpt, word_to_pad_idx, vocab_list, idx_to_word, is_qa_ready
) = load_resources()

# ==========================================================
# 5. UI STREAMLIT: TAB PENILAIAN & TAB RETRAINING SATU KLIK
# ==========================================================
LOGO_UTAMA_PATH = "assets/logo_utama.png"
logo_utama_b64 = img_to_base64(LOGO_UTAMA_PATH)

logo_utama_html = (
    f'<img src="data:{get_mime_type(LOGO_UTAMA_PATH)};base64,{logo_utama_b64}" '
    f'style="height: 54px; width: auto; object-fit: contain; border-radius: 6px;" alt="Logo Website">'
    if logo_utama_b64 else ""
)

# Import Google Fonts (Space Grotesk & Plus Jakarta Sans) + Teks pojok kiri atas bergaya modern
logo_kanan_fixed_html = """
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700&family=Space+Grotesk:wght@600;700&display=swap" rel="stylesheet">
    <div style="
        position: fixed;
        top: 14px;
        left: 22px;
        z-index: 999999;
        display: flex;
        align-items: center;
        gap: 8px;
        pointer-events: none;
    ">
        <span style="
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.02rem;
            font-weight: 700;
            letter-spacing: 0.6px;
            background: linear-gradient(90deg, #60A5FA 0%, #38BDF8 50%, #818CF8 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        ">
            Automated Essay Scoring
        </span>
    </div>
"""

st.markdown(
    f"""
    {logo_kanan_fixed_html}
    <div style="
        display: flex;
        align-items: center;
        gap: 14px;
        padding: 4px 0 16px 0;
        border-bottom: 1px solid rgba(128, 128, 128, 0.25);
        margin-bottom: 20px;
    ">
        {logo_utama_html}
        <div>
            <h1 style="
                margin: 0;
                font-family: 'Space Grotesk', sans-serif;
                font-size: 1.8rem;
                font-weight: 700;
                letter-spacing: -0.3px;
                line-height: 1.2;
            ">
                Automated Essay Scoring (AES)
            </h1>
            <p style="
                margin: 3px 0 0 0;
                font-family: 'Plus Jakarta Sans', sans-serif;
                opacity: 0.75;
                font-size: 0.9rem;
            ">
                Sistem Penilaian Esai Otomatis Bahasa Indonesia
            </p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

all_rubrics = load_all_rubrics()

if not is_qa_ready:
    st.warning(
        "⚠️ **Arsitektur Model 3 telah ditingkatkan ke `QuestionAwareCNNBiLSTM` (membaca soal & jawaban sekaligus).** "
        "Buka tab **⚙️ Tambah / Hapus Soal & Latih Ulang Model** lalu klik tombol retraining 1 kali untuk menyinkronkan bobot model."
    )

tab_nilai, tab_retrain = st.tabs([
    "📝 Penilaian & Analisa Jawaban",
    "⚙️ Tambah / Hapus Soal & Latih Ulang Model"
])

# -------------------- TAB 1: PENILAIAN --------------------
with tab_nilai:
    with st.container(border=True):
        kelompok_options = list(ckpt["kelompok_categories"]) + ["+ Soal Bebas (Tanpa Kelompok)"]
        kelompok_terpilih = st.selectbox("Pilih Kelompok Soal Terlatih (atau Soal Bebas):", kelompok_options)
        r_data = all_rubrics.get(
            str(kelompok_terpilih),
            {"pertanyaan": "", "keywords": "", "contoh": ""}
        )
        pertanyaan_input = st.text_input(
            "Teks Pertanyaan (Dibaca Langsung oleh Model 3):",
            value=r_data["pertanyaan"],
            placeholder="Tulis pertanyaan esai di sini..."
        )
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            keywords_input = st.text_input("Kata Kunci Rubrik (opsional, untuk rincian transparansi):", value=r_data["keywords"])
        with col_r2:
            contoh_jawaban_input = st.text_input("Contoh Jawaban Ideal (opsional):", value=r_data["contoh"])

        col_m1, col_m2 = st.columns([1.4, 1])

        with col_m1:
            model_choice = st.selectbox(
                "Pilih Arsitektur Model Penilai:",
                options=[
                    "Model 3: Question-Aware CNN-BiLSTM (Deep Learning)",
                    "Model 2: Word2Vec + Random Forest (Tuned)",
                    "Bandingkan Keduanya"
                ],
                index=0
            )

        with col_m2:
            input_mode = st.selectbox(
                "Mode Input Jawaban:",
                options=["Satu Jawaban", "Banyak Jawaban (Batch)"],
                index=0
            )

    threshold_skor = st.slider("Ambang Batas Kelulusan Nilai (Threshold Sesuai):", 0.30, 0.80, 0.50, 0.05)
    has_rubric = bool(keywords_input.strip() or contoh_jawaban_input.strip())

    # ==================== MODE A: SATU JAWABAN ====================
    if input_mode == "Satu Jawaban":
        essay_input = st.text_area("Masukkan Jawaban Esai Siswa:", height=150, placeholder="Tulis jawaban siswa di sini...")

        if st.button("Analisa & Nilai Jawaban", type="primary"):
            if not essay_input.strip():
                st.warning("Silakan masukkan jawaban esai siswa terlebih dahulu.")
            else:
                analisis = analyze_rubric_fairly(essay_input, pertanyaan_input, keywords_input, contoh_jawaban_input)

                st.divider()
                col_m1, col_m2 = st.columns(2)

                if model_choice in ["Model 3: Question-Aware CNN-BiLSTM (Deep Learning)", "Bandingkan Keduanya"]:
                    _, prob_dl, focus_tokens = predict_dl_with_xai(
                        analisis["essay_tokens"], pertanyaan_input, kelompok_terpilih
                    )
                    # Model 3 sudah membaca teks pertanyaan secara langsung -> beri otoritas 92% pada penalaran DL
                    prob_dl_checked = apply_linguistic_sanity_guard(prob_dl, analisis["essay_tokens"], pertanyaan_input)
                    final_dl = (0.92 * prob_dl_checked + 0.08 * analisis["fair_score"]) if has_rubric else prob_dl_checked
                    pred_dl = 1 if final_dl >= threshold_skor else 0
                    with col_m1:
                        st.markdown("**Model 3: Question-Aware CNN-BiLSTM**")
                        st.metric(
                            "Prediksi Nilai",
                            f"{pred_dl} ({'SESUAI' if pred_dl == 1 else 'TIDAK SESUAI'})",
                            f"Skor Akhir: {final_dl:.1%} (Penalaran DL: {prob_dl:.1%})"
                        )
                        if focus_tokens:
                            st.caption(f"Fokus Cross-Attention Soal↔Jawaban: `{', '.join(focus_tokens)}`")

                if model_choice in ["Model 2: Word2Vec + Random Forest (Tuned)", "Bandingkan Keduanya"]:
                    _, prob_ml = predict_ml(analisis["essay_tokens"], kelompok_terpilih)
                    final_ml = (0.75 * prob_ml + 0.25 * analisis["fair_score"]) if has_rubric else prob_ml
                    pred_ml = 1 if final_ml >= threshold_skor else 0
                    target_col = col_m2 if model_choice == "Bandingkan Keduanya" else col_m1
                    with target_col:
                        st.markdown("**Model 2: Machine Learning (Random Forest)**")
                        st.metric(
                            "Prediksi Nilai",
                            f"{pred_ml} ({'SESUAI' if pred_ml == 1 else 'TIDAK SESUAI'})",
                            f"Skor Akhir: {final_ml:.1%} (ML murni: {prob_ml:.1%})"
                        )

                if analisis["typo_notes"] or analisis["kw_results"]:
                    st.markdown("#### Rincian Pendukung (Rubrik & Koreksi Ejaan)")
                    if analisis["typo_notes"]:
                        st.info(f"🛠️ **Toleransi Typo Diterapkan:** {', '.join(analisis['typo_notes'])}")
                    for kw, status, poin in analisis["kw_results"]:
                        icon = "✅" if poin >= 0.85 else ("🟡" if poin >= 0.45 else "ℹ️")
                        st.markdown(f"- {icon} **{kw}** — {status}")

    # ==================== MODE B: BANYAK JAWABAN (BATCH) ====================
    # ==================== MODE B: BANYAK JAWABAN (BATCH) ====================
    else:
        tab_paste, tab_file = st.tabs(["📋 Tempel Banyak Jawaban (Multi-Baris)", "📂 Upload File CSV"])
        batch_items = []  # tuple: (nama_siswa, kelompok_baris, teks_jawaban)

        with tab_paste:
            st.caption(
                "Masukkan 1 jawaban per baris. Opsional: awali nama siswa dengan tanda `|` "
                "(Contoh: `Budi | Es kutub mencair karena suhu naik`). Menggunakan kelompok soal terpilih di atas."
            )
            multi_text = st.text_area(
                "Daftar Jawaban Siswa:",
                height=200,
                placeholder=(
                    "Andi | Pemanasan global meningkatkan suhu bumi sehingga es di kutub mencair.\n"
                    "Siti | Tidak tahu, air laut naik karena hujan deras setiap hari.\n"
                    "Budi | Kenaikan suhu atmosfer mencairkan gletser kutub dan menaikkan permukaan laut."
                )
            )
            if multi_text.strip():
                for idx, line in enumerate(multi_text.splitlines(), start=1):
                    line = line.strip()
                    if not line:
                        continue
                    if "|" in line:
                        parts = line.split("|", 1)
                        batch_items.append((parts[0].strip() or f"Siswa {idx}", str(kelompok_terpilih), parts[1].strip()))
                    else:
                        batch_items.append((f"Siswa {idx}", str(kelompok_terpilih), line))

        with tab_file:
            col_tpl1, col_tpl2 = st.columns([2, 1])
            with col_tpl1:
                st.caption(
                    "Format file `.csv`: **Kolom A** = `Nama Siswa`, **Kolom B** = `Kelompok Soal` (contoh: `1`, `3`, `A`, `B`), "
                    "**Kolom C** = `Jawaban Siswa`. Unduh template di samping agar langsung sesuai."
                )
            with col_tpl2:
                default_kel_tpl = str(kelompok_terpilih) if kelompok_terpilih != "+ Soal Bebas (Tanpa Kelompok)" else "1"
                df_template = pd.DataFrame([
                    {
                        "Nama Siswa": "Andi Pratama",
                        "Kelompok Soal": default_kel_tpl,
                        "Jawaban Siswa": contoh_jawaban_input.strip() if contoh_jawaban_input.strip() else "Tuliskan jawaban esai siswa pertama di sini."
                    },
                    {
                        "Nama Siswa": "Siti Nurhaliza",
                        "Kelompok Soal": default_kel_tpl,
                        "Jawaban Siswa": "Tuliskan jawaban esai siswa kedua di sini."
                    },
                    {
                        "Nama Siswa": "Budi Santoso",
                        "Kelompok Soal": default_kel_tpl,
                        "Jawaban Siswa": "Tuliskan jawaban esai siswa ketiga di sini."
                    }
                ])
                template_csv_bytes = df_template.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    label="⬇️ Download Template CSV",
                    data=template_csv_bytes,
                    file_name=f"template_jawaban_kelompok_{default_kel_tpl}.csv",
                    mime="text/csv",
                    use_container_width=True
                )

            uploaded_csv = st.file_uploader("Pilih file CSV jawaban siswa:", type=["csv"])
            if uploaded_csv is not None:
                df_up = pd.read_csv(uploaded_csv, sep=None, engine="python")
                cols_lower = {c.lower().strip(): c for c in df_up.columns}

                # Deteksi kolom berdasarkan nama header atau fallback posisi Kolom A, B, C
                name_col = next(
                    (cols_lower[k] for k in ["nama siswa", "nama", "name", "siswa", "id"] if k in cols_lower),
                    df_up.columns[0] if len(df_up.columns) >= 3 else None
                )
                group_col = next(
                    (cols_lower[k] for k in ["kelompok soal", "kelompok", "soal", "group", "kode"] if k in cols_lower),
                    df_up.columns[1] if len(df_up.columns) >= 3 else None
                )
                text_col = next(
                    (cols_lower[k] for k in ["jawaban siswa", "teks", "jawaban", "essay", "answer"] if k in cols_lower),
                    df_up.columns[-1]
                )

                batch_items = []
                for idx, row in df_up.iterrows():
                    ans = str(row[text_col]).strip()
                    if ans and ans.lower() != "nan":
                        sname = (
                            str(row[name_col]).strip()
                            if name_col and str(row[name_col]).strip().lower() not in ["", "nan"]
                            else f"Siswa {idx + 1}"
                        )
                        row_kel = (
                            str(row[group_col]).strip()
                            if group_col and str(row[group_col]).strip().lower() not in ["", "nan"]
                            else str(kelompok_terpilih)
                        )
                        batch_items.append((sname, row_kel, ans))

                st.success(
                    f"Berhasil membaca **{len(batch_items)} jawaban** "
                    f"(Nama: `{name_col}`, Kelompok: `{group_col}`, Jawaban: `{text_col}`)."
                )

        if st.button("Analisa & Nilai Semua Jawaban", type="primary"):
            if not batch_items:
                st.warning("Belum ada daftar jawaban siswa yang dimasukkan.")
            else:
                hasil_rows = []
                for nama_siswa, kel_baris, teks_jawaban in batch_items:
                    # Gunakan rubrik sesuai kelompok baris jika berbeda dari dropdown
                    if kel_baris != str(kelompok_terpilih) and kel_baris in all_rubrics:
                        r_baris = all_rubrics[kel_baris]
                        q_baris = r_baris.get("pertanyaan", "")
                        kw_baris = r_baris.get("keywords", "")
                        ex_baris = r_baris.get("contoh", "")
                    else:
                        q_baris = pertanyaan_input
                        kw_baris = keywords_input
                        ex_baris = contoh_jawaban_input

                    has_rubric_baris = bool(kw_baris.strip() or ex_baris.strip())
                    analisis = analyze_rubric_fairly(teks_jawaban, q_baris, kw_baris, ex_baris)

                    row_res = {
                        "Nama / ID": nama_siswa,
                        "Kelompok": kel_baris,
                        "Jawaban Siswa": teks_jawaban,
                    }

                    if model_choice in ["Model 3: Question-Aware CNN-BiLSTM (Deep Learning)", "Bandingkan Keduanya"]:
                        _, prob_dl, focus_tokens = predict_dl_with_xai(
                            analisis["essay_tokens"], q_baris, kel_baris
                        )
                        final_dl = (0.92 * prob_dl + 0.08 * analisis["fair_score"]) if has_rubric_baris else prob_dl
                        pred_dl = 1 if final_dl >= threshold_skor else 0
                        row_res["Nilai DL (Question-Aware)"] = f"{pred_dl} ({'SESUAI' if pred_dl == 1 else 'TIDAK'})"
                        row_res["Skor DL"] = f"{final_dl:.1%}"
                        row_res["Fokus Attention"] = ", ".join(focus_tokens) if focus_tokens else "-"

                    if model_choice in ["Model 2: Word2Vec + Random Forest (Tuned)", "Bandingkan Keduanya"]:
                        _, prob_ml = predict_ml(analisis["essay_tokens"], kel_baris)
                        final_ml = (0.75 * prob_ml + 0.25 * analisis["fair_score"]) if has_rubric_baris else prob_ml
                        pred_ml = 1 if final_ml >= threshold_skor else 0
                        row_res["Nilai ML (Random Forest)"] = f"{pred_ml} ({'SESUAI' if pred_ml == 1 else 'TIDAK'})"
                        row_res["Skor ML"] = f"{final_ml:.1%}"

                    row_res["Koreksi Typo"] = ", ".join(analisis["typo_notes"]).replace("`", "") if analisis["typo_notes"] else "-"
                    hasil_rows.append(row_res)

                df_hasil = pd.DataFrame(hasil_rows)
                st.divider()
                st.subheader(f"Rekap Hasil Penilaian ({len(df_hasil)} Siswa)")

                if "Nilai DL (Question-Aware)" in df_hasil.columns:
                    lulus_dl = df_hasil["Nilai DL (Question-Aware)"].str.startswith("1").sum()
                    st.caption(f"Tingkat Kelulusan Model 3 (Question-Aware CNN-BiLSTM): **{lulus_dl} / {len(df_hasil)} siswa** ({lulus_dl / len(df_hasil):.0%})")
                elif "Nilai ML (Random Forest)" in df_hasil.columns:
                    lulus_ml = df_hasil["Nilai ML (Random Forest)"].str.startswith("1").sum()
                    st.caption(f"Tingkat Kelulusan Model 2 (Random Forest): **{lulus_ml} / {len(df_hasil)} siswa** ({lulus_ml / len(df_hasil):.0%})")

                st.dataframe(df_hasil, use_container_width=True, hide_index=True)

                unique_kels = sorted(df_hasil["Kelompok"].unique())
                kel_suffix = unique_kels[0] if len(unique_kels) == 1 else "campuran"
                csv_export = df_hasil.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    label="⬇️ Download Rekap Nilai (.CSV)",
                    data=csv_export,
                    file_name=f"rekap_nilai_kelompok_{kel_suffix}.csv",
                    mime="text/csv"
                )

# -------------------- TAB 2: TAMBAH / HAPUS SOAL & RETRAINING --------------------
with tab_retrain:
    st.subheader("Tambah Soal Baru ke Dataset & Latih Ulang Model")
    st.caption("Data baru disimpan terpisah ke `custom_dataset.csv` sehingga `dataset.csv` asli tetap utuh.")

    next_group_num = max([int(c) for c in ckpt["kelompok_categories"] if c.isdigit()] + [10]) + 1
    col_g1, col_g2 = st.columns([1, 3])
    with col_g1:
        new_kelompok = st.text_input("Kode Kelompok Baru *", value=str(next_group_num))
    with col_g2:
        new_pertanyaan = st.text_input(
            "Teks Pertanyaan Baru *",
            placeholder="Contoh: Jelaskan mengapa pemanasan global menaikkan permukaan air laut!"
        )

    new_keywords = st.text_input(
        "Kata Kunci Rubrik (opsional, pisahkan koma)",
        placeholder="Contoh: suhu bumi naik, es kutub mencair, volume air laut"
    )

    col_ex1, col_ex2 = st.columns(2)
    with col_ex1:
        benar_lines = st.text_area(
            "Contoh Jawaban BENAR (Label = 1) selang 1 baris per contoh *",
            height=180,
            placeholder=(
                "Pemanasan global meningkatkan suhu bumi sehingga es di kutub mencair dan permukaan laut naik.\n"
                "Kenaikan suhu atmosfer mencairkan gletser kutub dan menambah volume air laut.\n"
                "Melelehnya es kutub akibat pemanasan global menyebabkan tinggi muka air laut meningkat."
            )
        )
    with col_ex2:
        salah_lines = st.text_area(
            "Contoh Jawaban SALAH / NEGASI (Label = 0) selang 1 baris per contoh *",
            height=180,
            placeholder=(
                "Pemanasan global tidak menyebabkan es kutub mencair maupun naiknya air laut.\n"
                "Air laut naik bukan karena pemanasan global, melainkan hujan turun terus menerus.\n"
                "Pemanasan global disebabkan oleh sampah plastik yang menyumbat selokan."
            )
        )

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("🔄 Sinkronkan / Latih Ulang Bobot Model Sekarang", type="secondary"):
            p_bar = st.progress(0)
            s_box = st.empty()
            total_rows, total_groups, elapsed = retrain_both_models(p_bar, s_box)
            s_box.success(
                f"Bobot Model 2 & Model 3 (Question-Aware) berhasil diperbarui pada {total_rows} baris "
                f"({total_groups} kelompok) dalam {elapsed:.1f} detik."
            )
            time.sleep(1.5)
            st.cache_resource.clear()
            st.rerun()

    with col_btn2:
        if st.button("🚀 Simpan Soal Baru & Latih Ulang Kedua Model", type="primary"):
            list_benar = [line.strip() for line in benar_lines.splitlines() if line.strip()]
            list_salah = [line.strip() for line in salah_lines.splitlines() if line.strip()]

            if not new_kelompok.strip() or not new_pertanyaan.strip() or len(list_benar) < 2 or len(list_salah) < 2:
                st.error("Harap isi Kode Kelompok, Pertanyaan, serta minimal 2 contoh jawaban BENAR dan 2 contoh jawaban SALAH.")
            else:
                rubrics_data = {}
                if os.path.exists(CUSTOM_RUBRIC_PATH):
                    with open(CUSTOM_RUBRIC_PATH, "r", encoding="utf-8") as f:
                        rubrics_data = json.load(f)

                rubrics_data[str(new_kelompok).strip()] = {
                    "pertanyaan": new_pertanyaan.strip(),
                    "keywords": new_keywords.strip(),
                    "contoh": list_benar[0]
                }
                with open(CUSTOM_RUBRIC_PATH, "w", encoding="utf-8") as f:
                    json.dump(rubrics_data, f, ensure_ascii=False, indent=2)

                seed_rows = (
                    [{"kelompok": new_kelompok, "teks": t, "label": 1} for t in list_benar]
                    + [{"kelompok": new_kelompok, "teks": t, "label": 0} for t in list_salah]
                )
                df_aug = augment_seed_examples(seed_rows, n_aug=15)

                if os.path.exists(CUSTOM_CSV_PATH):
                    df_prev = pd.read_csv(CUSTOM_CSV_PATH)
                    df_prev = df_prev[df_prev["kelompok"].astype(str) != str(new_kelompok).strip()]
                    df_aug = pd.concat([df_prev, df_aug], ignore_index=True)
                df_aug.to_csv(CUSTOM_CSV_PATH, index=False)

                p_bar = st.progress(0)
                s_box = st.empty()
                total_rows, total_groups, elapsed = retrain_both_models(p_bar, s_box)

                s_box.success(
                    f"Selesai! Kedua model berhasil dilatih ulang pada {total_rows} baris data "
                    f"({total_groups} kelompok) dalam {elapsed:.1f} detik."
                )
                time.sleep(1.5)
                st.cache_resource.clear()
                st.rerun()

    st.divider()
    st.subheader("🗑️ Hapus Kelompok Soal Tambahan")

    custom_groups = []
    if os.path.exists(CUSTOM_RUBRIC_PATH):
        with open(CUSTOM_RUBRIC_PATH, "r", encoding="utf-8") as f:
            custom_groups = list(json.load(f).keys())

    if not custom_groups:
        st.info("Belum ada kelompok soal tambahan yang tersimpan.")
    else:
        group_to_delete = st.selectbox("Pilih Kelompok Tambahan yang Ingin Dihapus:", custom_groups)
        if st.button("Hapus Kelompok & Perbarui Model", type="secondary"):
            with open(CUSTOM_RUBRIC_PATH, "r", encoding="utf-8") as f:
                rubrics_data = json.load(f)
            rubrics_data.pop(str(group_to_delete), None)
            if not rubrics_data:
                os.remove(CUSTOM_RUBRIC_PATH)
            else:
                with open(CUSTOM_RUBRIC_PATH, "w", encoding="utf-8") as f:
                    json.dump(rubrics_data, f, ensure_ascii=False, indent=2)

            if os.path.exists(CUSTOM_CSV_PATH):
                df_prev = pd.read_csv(CUSTOM_CSV_PATH)
                df_prev = df_prev[df_prev["kelompok"].astype(str) != str(group_to_delete)]
                if len(df_prev) == 0:
                    os.remove(CUSTOM_CSV_PATH)
                else:
                    df_prev.to_csv(CUSTOM_CSV_PATH, index=False)

            p_bar = st.progress(0)
            s_box = st.empty()
            total_rows, total_groups, elapsed = retrain_both_models(p_bar, s_box)
            s_box.success(
                f"Kelompok {group_to_delete} berhasil dihapus! Model diperbarui "
                f"({total_groups} kelompok aktif) dalam {elapsed:.1f} detik."
            )
            time.sleep(1.5)
            st.cache_resource.clear()
            st.rerun()