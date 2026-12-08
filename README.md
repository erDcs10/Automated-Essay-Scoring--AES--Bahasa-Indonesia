## PENGEMBANGAN SISTEM AUTOMATED ESSAY SCORING (AES) BAHASA INDONESIA UNTUK EVALUASI JAWABAN ESSAY OTOMATIS
**Tim Penyusun (Teknologi Rekayasa Perangkat Lunak, Politeknik Negeri Madiun)** Erlangga Deandra Chandra Setya (244311013) dan Muhammad Rofiqul Anam (244311019) 

Repositori ini memuat eksperimen machine learning dan prototipe aplikasi web pada proyek Pengembangan Sistem Automated Essay Scoring (AES) Bahasa Indonesia untuk Evaluasi Jawaban Essay Otomatis. Seluruh pengembangan mengikuti siklus L-M-O-P mulai dari perumusan masalah hingga evaluasi pada test set.

## LAMPIRAN B. FORMULIR PENGAJUAN IDE (DIKUMPULKAN PADA CHECKPOINT 1)

| Komponen | Isian Mahasiswa |
|----------|-----------------|
| Nama / NIM | [ Erlangga Deanda Chandra Setya / 244311013, Muhammad Rofiqul Anam / 244311019] |
| Judul ide | [ Pengembangan Sistem Automated Essay Scoring (AES) Bahasa Indonesia untuk Evaluasi Jawaban Essay Otomatis ] |
| SDG & target yang dipilih | [ 4 & 4.1] Quality Education & Memastikan pendidikan yang inklusif dan berkualitas serta mendukung kesempatan belajar bagi semua|
| Masalah nyata yang diangkat | [ Ketimpangan rasio guru dan siswa di Indonesia, di mana pemeriksaan esai secara manual sering kali memakan waktu sangat lama ] |
| Tugas ML (Target & jenis tugas) | [ Jenis Tugas: Regresi / Klasifikasi Terurut (Ordinal Classification). Target: Memprediksi nilai/skor numerik (skala 0–100 atau 1–5) dari jawaban esai siswa berdasarkan tingkat kesesuaian makna (semantic similarity) dan kelengkapan konten terhadap kunci jawaban / rubrik penilaian guru.] |
| Objective & metrik utama | [ Membangun pipeline evaluasi jawaban esai Bahasa Indonesia yang presisi, obyektif, dan konsisten terhadap acuan skor guru. ] |
| Dataset (sumber, URL, ukuran, jenis data) | [ Sumber Data: Combined Public Dataset (Hugging Face Datasets: indolem/indobert-base-uncased benchmark & Ukara Enhanced Dataset Kaggle).Ukuran: ~12,173 sampel teks jawaban esai beserta kunci jawaban dan skor acuan manusia, untuk benchmark terdiri dari 7 kolom dengan total 60.903 data. Jenis Data: Teks (Unstructured Text) Bahasa Indonesia berupa jawaban siswa, kunci jawaban guru, dan skor numerik. ] |
| Risiko & pertimbangan etika (bias, privasi) | [ Bias Panjang Teks (Length Bias): Model berisiko memberikan nilai lebih tinggi pada jawaban yang lebih panjang meskipun pembahasannya tidak relevan. Bahasa Tidak Baku & Typo: Variasi bahasa gaul/singkatan siswa yang tidak terdaftar pada kosakata model. Privasi & Anonimisasi: Seluruh data teks siswa wajib di-anonimkan (menghapus nama, NIM, dan identitas sekolah) sebelum diproses oleh model. ] |
| Referensi awal (minimal 2) | [ Shermis, M. D., & Burstein, J. (2013). Handbook of Automated Essay Evaluation: Current Applications and New Directions. Routledge. Purwarianti, A., et al. (2020). IndoLEM and IndoBERT: A Benchmark Dataset and Pre-trained Language Model for Indonesian NLP. arXiv preprint arXiv:2011.00677. ] |

**Kriteria persetujuan dosen:**
- [ ] Ide berasal dari mahasiswa dan tidak duplikat
- [ ] Selaras jelas dengan satu SDG dan targetnya
- [ ] Dapat dirumuskan sebagai masalah ML dengan target yang jelas
- [ ] Dataset tersedia, legal/etis digunakan, dan cukup besar
- [ ] Layak untuk tiga model termasuk deep learning dalam 6 minggu

## Perbandingan Performa Model 1 (Baseline) vs. Model 2 (Advanced)

### 1. Ringkasan Metrik Evaluasi Utama (Data Uji: 2.443 Sampel)

| Metrik Evaluasi | Model 1: Logistic Regression (Baseline) | Model 2: Word2Vec + Random Forest (Sebelum Tuning) | Selisih (Model 2 vs. Model 1) |
| :--- | :---: | :---: | :---: |
| **Representasi Fitur** | TF-IDF (Sparse Matrix) | Pretrained `idwiki` Word2Vec (Dense Mean Vector) + One-Hot `kelompok` | — |
| **Waktu Training** | **0.51 detik** | ~5–15 detik | Lebih lambat (ensemble 200 pohon) |
| **Test Accuracy** | **0.8743** (87.43%) | 0.8326 (83.26%) | -0.0417 (-4.17%) |
| **Macro Avg Precision** | — | 0.8200 (82.00%) | — |
| **Macro Avg Recall** | — | 0.8200 (82.00%) | — |
| **F1-Score (Macro)** | **0.8658** (86.58%) | 0.8200 (82.00%) | -0.0458 (-4.58%) |
| **Weighted F1-Score** | — | 0.8300 (83.00%) | — |
| **Cohen's Kappa** | **0.7316** | ~0.6460* | -0.0856 |

*\*Catatan: Nilai Cohen's Kappa Model 2 dapat dicetak secara eksak menggunakan `cohen_kappa_score(y_test, y_pred)`.*

---

### 2. Rincian Performa per Kelas pada Model 2 (Sebelum Tuning)

| Kelas Label | Deskripsi | Precision | Recall | F1-Score | Jumlah Sampel (`support`) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **Kelas `0`** | Tidak Sesuai / Salah | 0.88 | 0.86 | 0.87 | 1.534 |
| **Kelas `1`** | Sesuai / Benar | 0.76 | 0.79 | 0.78 | 909 |
| **Macro Avg** | Rata-rata Seimbang | **0.82** | **0.82** | **0.82** | **2.443** |
| **Weighted Avg** | Rata-rata Terbobot | **0.83** | **0.83** | **0.83** | **2.443** |

---

### 3. Analisis & Insight Presentasi (Mengapa Model 1 Unggul Sebelum Tuning?)

1. **Kekuatan Kata Kunci Eksplisit (TF-IDF vs. Rata-rata Word2Vec):**
   * Pada penilaian jawaban singkat (*Short Answer Grading*), keberadaan kata kunci spesifik sangat menentukan skor. **TF-IDF (Model 1)** mempertahankan bobot kata penting secara eksplisit, sedangkan **rata-rata vektor Word2Vec (`np.mean`)** pada Model 2 melarutkan bobot kata kunci dengan kata-kata umum dalam satu kalimat.
2. **Stabilitas Linear Margin pada Dimensi Tinggi:**
   * *Logistic Regression* bekerja sangat efektif pada ruang vektor teks berdimensi tinggi yang terpisah secara linear, sementara *Random Forest* tanpa pembatasan kedalaman (`max_depth=None`) rentan mengalami *overfitting* pada dimensi fitur kontinu hasil rata-rata *embedding*.
3. **Justifikasi Langkah Selanjutnya (Tuning & Deep Learning):**
   * **Tuning Model 2 (`RandomizedSearchCV`):** Mengatur `max_depth`, `min_samples_leaf`, dan `max_features` untuk menekan *overfitting* dan menaikkan `F1-Macro` kelas minoritas (`1`).
   * **Model 3 (Deep Learning — IndoBERT):** Mengatasi kelemahan *bag-of-words averaging* pada Word2Vec dengan mekanisme *self-attention* yang mampu menangkap urutan kata dan konteks kalimat secara utuh.

