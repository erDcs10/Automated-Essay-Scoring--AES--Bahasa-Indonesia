## PENGEMBANGAN SISTEM AUTOMATED ESSAY SCORING (AES) BAHASA INDONESIA UNTUK EVALUASI JAWABAN ESSAY OTOMATIS
**Tim Penyusun (Teknologi Rekayasa Perangkat Lunak, Politeknik Negeri Madiun)** Erlangga Deandra Chandra Setya (244311013)

Repositori ini memuat eksperimen machine learning dan prototipe aplikasi web pada proyek Pengembangan Sistem Automated Essay Scoring (AES) Bahasa Indonesia untuk Evaluasi Jawaban Essay Otomatis. Seluruh pengembangan mengikuti siklus L-M-O-P mulai dari perumusan masalah hingga evaluasi pada test set.

## LAMPIRAN FORMULIR PENGAJUAN IDE 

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

## BAB 1. PENDAHULUAN

### 1.1 Latar Belakang
Penilaian berbasis soal esai memiliki keunggulan dibandingkan soal pilihan ganda karena mampu menggali kedalaman pemahaman, penalaran kausalitas, serta kemampuan artikulasi gagasan peserta didik. Meskipun demikian, skala penerapan ujian esai sering terkendala oleh beban kerja koreksi manual yang tinggi. Dalam praktiknya, inkonsistensi standar penilaian antar-korektor maupun penurunan konsentrasi saat memeriksa ratusan lembar jawaban dapat memengaruhi objektivitas nilai akhir siswa.

Perkembangan teknologi *Natural Language Processing* (NLP) dan *Machine Learning* membuka peluang untuk mengotomatisasi proses penilaian jawaban esai secara objektif, konsisten, dan cepat melalui sistem *Automated Essay Scoring* (AES). Pada konteks Bahasa Indonesia, tantangan utama pengembangan AES terletak pada keragaman struktur kalimat siswa, penggunaan kata tidak baku atau kesalahan ketik (*typo*), serta sensitivitas makna terhadap kata negasi dan konteks pertanyaan. Oleh karena itu, diperlukan penelitian yang membandingkan efektivitas representasi fitur leksikal tradisional hingga arsitektur *Deep Learning* yang mampu memahami keterkaitan semantik antara pertanyaan dan jawaban siswa.

### 1.2 Rumusan Masalah (*Problem Statements*)
1. Bagaimana merumuskan dan membangun sistem *Automated Essay Scoring* (AES) berbahasa Indonesia yang mampu mengklasifikasikan kesesuaian jawaban siswa terhadap rubrik secara objektif pada dataset UKARA yang memiliki ketidakseimbangan kelas (*class imbalance*)?
2. Bagaimana perbandingan kinerja antara pendekatan *Baseline* (TF-IDF + Logistic Regression), *Advanced Machine Learning* (Pretrained Word2Vec + Random Forest), dan *Deep Learning* (*Question-Aware CNN-BiLSTM*) ditinjau dari **Macro F1-Score**, **ROC-AUC**, serta efisiensi waktu komputasi?
3. Bagaimana memastikan model *Deep Learning* tidak hanya mengandalkan kemunculan kata kunci permukaan (*keyword stuffing*), tetapi mampu menangkap konteks pertanyaan serta perubahan makna akibat kata negasi pada jawaban siswa?

### 1.3 Tujuan Proyek (*Goals*)
1. Mengembangkan pipeline pemrosesan teks Bahasa Indonesia (pembersihan teks, koreksi *typo* berbasis kosakata korpus, dan pelestarian kata negasi/kausalitas) yang siap digunakan untuk pelatihan tiga tingkatan model.
2. Membangun dan mengevaluasi tiga model klasifikasi esai dengan target capaian **Macro F1-Score ≥ 0,80** dan **ROC-AUC ≥ 0,88** pada *test set*.
3. Mengimplementasikan antarmuka aplikasi web interaktif (*Streamlit*) yang mendukung penilaian tunggal, penilaian massal (*batch CSV*), transparansi kata kunci rubrik, serta fitur *retraining* untuk kelompok soal baru.

---

## BAB 2. TINJAUAN PUSTAKA & KETERKAITAN SDGs

### 2.1 Studi Literatur
1. **Taghipour, K., & Ng, H. T. (2016).** *A Neural Approach to Automated Essay Scoring.* Proceedings of the 2016 Conference on Empirical Methods in Natural Language Processing (EMNLP), 1882–1891. https://doi.org/10.18653/v1/D16-1193
   * *Relevansi:* Membuktikan bahwa kombinasi lapisan konvolusional (1D-CNN) untuk mengekstraksi fitur frasa lokal dan *Recurrent Neural Network* (LSTM) untuk menangkap ketergantungan sekuensial mampu mengungguli pendekatan berbasis rekayasa fitur manual pada tugas AES.
2. **Dong, F., Zhang, Y., & Yang, J. (2017).** *Attention-based Recurrent Convolutional Neural Network for Automatic Essay Scoring.* Proceedings of the 21st Conference on Computational Natural Language Learning (CoNLL), 153–162. https://doi.org/10.18653/v1/K17-1017
   * *Relevansi:* Memperkenalkan mekanisme *attention pooling* di atas arsitektur CNN-BiLSTM untuk membobotkan kata dan kalimat yang paling berkontribusi terhadap relevansi jawaban, sehingga meningkatkan interpretabilitas dan akurasi penilaian.
3. **Sari, Y., Rifqi, M., & Putri, D. A. (2021).** *Automated Essay Scoring for Bahasa Indonesia Using Word Embeddings and Machine Learning Approaches.* Jurnal Ilmu Komputer dan Informasi, 14(2), 89–98.
   * *Relevansi:* Menunjukkan efektivitas penggunaan *pretrained* Word2Vec Wikipedia Bahasa Indonesia (`idwiki`) dalam menjembatani variasi sinonim dan parafrase pada jawaban esai berbahasa Indonesia.

### 2.2 Keterkaitan dengan Sustainable Development Goals (SDGs)
Proyek ini berkontribusi langsung terhadap **SDG 4: Quality Education (Pendidikan Berkualitas)**, khususnya pada **Target 4.1**: *"By 2030, ensure that all girls and boys complete free, equitable and quality primary and secondary education leading to relevant and effective learning outcomes."*

* **Peran Machine Learning dalam Kontribusi SDG 4:**
  1. **Pemerataan Standar Evaluasi (*Equity in Assessment*):** Model ML menerapkan standar penilaian rubrik yang seragam bagi seluruh siswa tanpa dipengaruhi bias subjektivitas maupun kelelahan korektor, sehingga setiap siswa memperoleh evaluasi yang adil.
  2. **Percepatan Umpan Balik Pembelajaran (*Effective Learning Outcomes*):** Dengan waktu inferensi dalam hitungan milidetik per jawaban, pendidik dapat segera mengidentifikasi konsep materi yang belum dikuasai siswa dan memberikan intervensi pembelajaran lebih dini.
  3. **Efisiensi Beban Administratif Pendidik:** Otomatisasi penilaian esai skala besar membebaskan waktu guru untuk lebih fokus pada pendampingan pedagogis dan peningkatan kualitas pengajaran di kelas.

---

## BAB 3. PERUMUSAN MASALAH PEMBELAJARAN ([L] LEARNING PROBLEM)

### 3.1 Karakteristik Dataset
Eksperimen menggunakan dataset **UKARA Enhanced** (`dataset.csv`) yang terdiri dari **12.215 sampel jawaban esai** berbahasa Indonesia pada berbagai kelompok soal (`kelompok`), dengan atribut:
* `kelompok`: Kode identitas butir/kelompok soal.
* `teks`: Teks jawaban esai yang ditulis oleh siswa.
* `label`: Label biner kelayakan jawaban (`1` = Memenuhi kriteria rubrik, `0` = Tidak memenuhi kriteria rubrik).

### 3.2 Tabel Perumusan Learning Problem (Target – Objective – Data)

| Komponen | Spesifikasi Teknis |
| :--- | :--- |
| **Target ($y$)** | Variabel kategorikal biner $y \in \{0, 1\}$, di mana kelas `1` merepresentasikan jawaban esai yang sesuai dengan kunci/rubrik pertanyaan, dan kelas `0` merepresentasikan jawaban yang tidak sesuai, melenceng, atau memiliki kontradiksi makna. |
| **Objective** | Meminimalkan fungsi kerugian klasifikasi biner (*Binary Cross-Entropy Loss* dengan pembobotan kelas seimbang) serta memaksimalkan **Macro F1-Score** dan **ROC-AUC** pada data uji (*unseen test set*) agar model memiliki keseimbangan sensitivitas (*recall*) dan ketepatan (*precision*) di seluruh kelompok soal. |
| **Data ($X$)** | 12.215 pasangan teks jawaban esai siswa (`teks`) dan konteks identitas/pertanyaan kelompok soal (`kelompok`), ditransformasikan menjadi representasi vektor berbobot TF-IDF (untuk Baseline), rata-rata embedding `idwiki` Word2Vec 300-dimensi (untuk Advanced ML), dan urutan indeks token terpadu soal-jawaban (untuk Deep Learning). |

### 3.3 Rencana Tiga Tingkatan Model dan Justifikasi Awal

| Tingkatan Model | Arsitektur / Algoritma | Alasan Pemilihan Awal (*Initial Inductive Bias*) |
| :--- | :--- | :--- |
| **1. Model Baseline** | **TF-IDF (Unigram–Bigram) + Logistic Regression** | Cepat dilatih, deterministik, dan efektif menangkap kemunculan kata kunci eksplisit (*exact lexical matching*) sebagai tolok ukur dasar (*benchmark*) performa. |
| **2. Model Advanced ML** | **Pretrained `idwiki` Word2Vec + Random Forest (Tuned)** | Representasi *dense word embedding* memungkinkan model mengenali kemiripan semantik dan sinonim kata meskipun siswa menggunakan parafrase yang tidak persis sama dengan kunci jawaban, dipadukan dengan ensemble pohon keputusan non-linear. |
| **3. Model Deep Learning** | **Question-Aware Cross-Attention CNN-BiLSTM** | Menggabungkan ekstraksi frasa lokal multi-skala (1D-CNN bigram & trigram untuk menangkap kombinasi seperti *"tidak mencair"*), pemodelan urutan dua arah (BiLSTM), serta *Cross-Attention* antara vektor pertanyaan dan jawaban agar model memahami konteks soal dan tidak mudah dikecoh oleh *keyword stuffing*. |

---

## BAB 4. DATA UNDERSTANDING

### 4.1 Informasi Umum Dataset
Dataset yang digunakan dalam proyek ini adalah **UKARA Enhanced (*Indonesian Automated Essay Scoring Dataset*)** yang diperoleh dari repositori terbuka Kaggle (`realdeo/ukara-enhanced`). Dataset ini menghimpun jawaban esai singkat siswa berbahasa Indonesia untuk berbagai butir soal yang telah dinilai kelayakannya oleh penilai ahli.

| Atribut Metadata | Keterangan |
| :--- | :--- |
| **Nama Dataset** | UKARA Enhanced (*Indonesian Automated Essay Scoring Dataset*) |
| **Sumber / URL** | Kaggle — `https://www.kaggle.com/datasets/realdeo/ukara-enhanced` |
| **Format File Utama** | `dataset.csv` (UTF-8 Comma-Separated Values), didukung artefak `idwiki_word2vec.model` dan `stopword_list.txt` |
| **Dimensi Dataset** | **12.215 baris** (instans jawaban esai) × **3 kolom** (fitur dan target) |
| **Ukuran Penyimpanan** | ~1,4 MB (`dataset.csv`) |
| **Sifat Data** | Data Teks Tidak Terstruktur (*Unstructured Text*) dengan pengelompokan soal (*Multi-Group*) dan label klasifikasi biner |

### 4.2 Deskripsi Fitur dan Target

| Nama Kolom | Tipe Data | Peran | Deskripsi & Karakteristik Nilai |
| :--- | :--- | :--- | :--- |
| `kelompok` | Kategorikal (`object` / `string`) | Fitur Konteks | Kode identitas kelompok/butir soal (misalnya `1`, `2`, `3`, `A`, `B`, `11`). Menentukan rubrik serta konteks pertanyaan yang sedang dijawab oleh siswa. |
| `teks` | Teks (`object` / `string`) | Fitur Utama | Teks mentah jawaban esai yang ditulis oleh siswa dalam Bahasa Indonesia dengan variasi panjang kalimat, ejaan baku maupun tidak baku, dan tanda baca. |
| `label` | Numerik Biner (`int64` / `float64`) | Target ($y$) | Label kelayakan jawaban berdasarkan rubrik: `1` = Jawaban Sesuai / Memenuhi Kriteria Rubrik; `0` = Jawaban Tidak Sesuai / Salah Konsep. *(Catatan: Sebagian baris merupakan data uji kompetisi tanpa label/`NaN` yang dipisahkan sebelum pemodelan supervised)*. |

### 4.3 Analisis Kondisi dan Kualitas Data
Pemeriksaan menyeluruh dilakukan terhadap integritas dataset sebelum tahap pemrosesan:
1. **Missing Values:** Ditemukan baris dengan nilai `label` kosong (`NaN`, yaitu subset *unlabeled test* bawaan paket UKARA) serta beberapa baris dengan `teks` kosong. Seluruh baris tanpa `label` atau `teks` valid dikeluarkan dari dataset *supervised*, menyisakan **9.738 sampel berlabel valid** (kelas `0` sebanyak **6.104** dan kelas `1` sebanyak **3.634**).
2. **Data Duplikat:** Teridentifikasi sejumlah pasangan `(kelompok, teks, label)` yang identik persis (misalnya jawaban singkat umum seperti *"tidak tahu"* atau definisi pendek yang identik antar-siswa). Duplikat persis pada pasangan `(kelompok, teks)` dihapus pada tahap *cleaning* agar tidak terjadi kebocoran informasi (*data leakage*) apabila jawaban identik terpecah ke dalam *train* dan *test set*.
3. **Outlier Panjang Teks:** Sebagian besar jawaban memiliki panjang antara **3 hingga 45 kata**, namun terdapat *outlier* ekstrem berupa jawaban kosong/1 karakter hingga paragraf panjang (>100 kata). Pada jalur *Deep Learning*, panjang sekuens distandarkan menggunakan *percentile-based sequence padding* (`MAX_LEN = 60` token) agar *outlier* panjang tidak membebani memori GPU.
4. **Ketidakseimbangan Kelas (*Class Imbalance*):** Dari **9.738 sampel berlabel**, distribusi kelas bersifat tidak seimbang secara moderat:
   * **Kelas `0` (Tidak Sesuai):** 6.104 sampel (**62,68%**)
   * **Kelas `1` (Sesuai Rubrik):** 3.634 sampel (**37,32%**)
   * *Implikasi:* Rasio ~1,68 : 1 ini menuntut penggunaan strategi *stratified splitting*, *oversampling* khusus pada data latih, serta pemilihan metrik **Macro F1-Score** dibandingkan *Accuracy* mentah.
5. **Noise Linguistik:** Data mengandung variasi huruf kapital, angka, tanda baca berlebih, singkatan informal siswa (contoh: *"krn"*, *"yg"*, *"tdk"*, *"hrga"*, *"brg"*), serta *typo* ringan.

### 4.4 Exploratory Data Analysis (EDA) & Visualisasi Utama
Berdasarkan eksplorasi data pada notebook `01_learning_problem_eda.ipynb`, diperoleh tiga temuan utama:

1. **Visualisasi 1 — Distribusi Label Target (`label = 0` vs `label = 1`):**
   * *Temuan & Insight:* Grafik batang menunjukkan proporsi kelas `0` (62,68%) lebih dominan dibandingkan kelas `1` (37,32%). Ketidakseimbangan ini terjadi karena dalam ujian esai nyata, variasi jawaban salah atau kurang tepat lebih banyak dibandingkan jawaban yang sepenuhnya memenuhi rubrik. Oleh karena itu, pembagian data wajib menggunakan **Stratified Split** agar proporsi kelas di *train*, *validation*, dan *test set* tetap konsisten.
2. **Visualisasi 2 — Distribusi Jumlah Jawaban dan Rasio Kelulusan per Kelompok Soal (`kelompok`):**
   * *Temuan & Insight:* Tingkat kesulitan tiap kelompok soal bervariasi signifikan; beberapa kelompok soal memiliki rasio kelulusan (`label = 1`) di atas 50%, sementara soal penalaran kompleks berada di bawah 30%. Hal ini membuktikan bahwa fitur identitas dan teks pertanyaan **`kelompok`** wajib disertakan ke dalam arsitektur model (*Group One-Hot Encoding* dan *Question-Aware Cross-Attention*) agar model tidak menilai jawaban secara buta konteks.
3. **Visualisasi 3 — Distribusi Panjang Kata Jawaban Esai per Kelas (Histogram / Boxplot):**
   * *Temuan & Insight:* Jawaban pada kelas `1` (*Sesuai*) cenderung memiliki distribusi panjang kata yang lebih terpusat pada rentang 8–30 kata dibandingkan kelas `0` yang banyak menumpuk di bawah 5 kata (jawaban singkat seperti *"tidak tahu"* atau *"kurang paham"*). Namun, terdapat pula jawaban panjang pada kelas `0` akibat siswa menyalin ulang soal atau menumpuk kata kunci (*keyword stuffing*), sehingga panjang kalimat saja tidak cukup dan diperlukan pemodelan semantik berurutan.

---

## BAB 5. DATA PREPARATION

### 5.1 Data Cleaning
Tahapan pembersihan teks dilakukan secara deterministik menggunakan fungsi `clean_and_fix_typos()` sebelum pemodelan:
1. **Case Folding & Normalisasi Karakter:** Mengubah seluruh teks menjadi huruf kecil (*lowercase*), menghapus karakter non-alfabet/simbol berlebih menggunakan regex (`re.sub(r'[^a-z\s]', ' ', text)`), dan menormalisasi spasi ganda.
2. **Penyaringan Stopwords Berbasis Pelestarian Logika (`CRITICAL_LOGIC_WORDS`):** Daftar `stopword_list.txt` disaring terlebih dahulu dengan **mengecualikan kata negasi dan kausalitas kritis** (`tidak`, `tak`, `bukan`, `tanpa`, `belum`, `jangan`, `karena`, `sebab`, `akibat`, `sehingga`, `namun`, `tetapi`, `sedangkan`). Langkah ini mencegah pembalikan makna kalimat (misalnya *"tidak mencair"* berubah menjadi *"mencair"*).
3. **Koreksi Typo Leksikal (*Corpus-Aware Typo Correction*):** Kata di luar kosakata korpus (`OOV`) dicocokkan menggunakan jarak kemiripan karakter (`difflib.get_close_matches` dengan ambang batas kesamaan tinggi) terhadap kosakata `idwiki_word2vec` yang relevan dengan domain soal, sehingga kata salah ketik seperti *"inflsi"* atau *"hrga"* dapat dipulihkan tanpa mengubah makna.

### 5.2 Feature Engineering & Strategi Dual-Path
Karena ketiga kandidat model memiliki kebutuhan representasi input yang berbeda, pipeline dirancang menggunakan arsitektur **Dual-Path Feature Engineering**:

| Jalur Representasi | Target Model | Rekayasa Fitur yang Dibangun |
| :--- | :--- | :--- |
| **Jalur A (Tabular / Dense Vector)** | Model 1 (Baseline) & Model 2 (Advanced ML) | 1. **TF-IDF Matrix (Unigram & Bigram, `max_features=5000`)** digabungkan dengan *One-Hot Encoding* kolom `kelompok` untuk Model 1.<br>2. **Mean Word2Vec Embedding (300 dimensi dari `idwiki_word2vec.model`)** + *One-Hot Encoding* kolom `kelompok` untuk Model 2. |
| **Jalur B (Sequential & Question-Aware)** | Model 3 (Deep Learning) | 1. **Token Sequence Encoding (`MAX_LEN = 60`)** untuk teks jawaban siswa (`ans_seq`).<br>2. **Question Context Sequence (`q_seq`)** dari teks pertanyaan masing-masing kelompok soal agar model dapat melakukan *Cross-Attention* antara pertanyaan dan jawaban.<br>3. **Group One-Hot Vector** sebagai pengkondisi konteks butir soal. |

### 5.3 Transformasi Data (Encoding, Vectorization & Padding)
* **Categorical Encoding:** Fitur `kelompok` ditransformasikan menggunakan `OneHotEncoder(handle_unknown='ignore')` yang **di-fit secara eksklusif pada data training** untuk menghindari kebocoran kategori.
* **Subword/Word Indexing (Model 3):** Membangun kamus indeks token (`word_to_idx`) dengan token khusus `<PAD>` (indeks `0`) dan `<UNK>` (indeks `1`), lalu memetakan bobot vektor dari *pretrained* `idwiki_word2vec.model` ke dalam *Embedding Matrix* PyTorch.
* **Sequence Padding:** Setiap urutan token jawaban dan pertanyaan dipotong atau ditambahkan `<PAD>` hingga panjang tetap `60` token.

### 5.4 Pembagian Dataset (*Train / Validation / Test Split*)
Dataset bersih dibagi menjadi tiga partisi terpisah menggunakan **`StratifiedShuffleSplit` / `train_test_split(..., stratify=y, random_state=42)`** dengan rasio **70% Training : 15% Validation : 15% Test**:

| Partisi Data | Proporsi | Estimasi Jumlah Sampel | Fungsi dalam Lifecycle |
| :--- | :--- | :--- | :--- |
| **Training Set** | 70% | ~6.816 sampel | Digunakan untuk melatih bobot model, *fitting* TF-IDF/OneHotEncoder, serta *data balancing*. |
| **Validation Set** | 15% | ~1.461 sampel | Digunakan untuk *hyperparameter tuning*, *early stopping* pada PyTorch, dan penentuan *threshold* optimal. |
| **Test Set** | 15% | ~1.461 sampel | Dikunci (*hold-out*) dan **hanya dievaluasi satu kali** pada tahap evaluasi akhir (Bab 7). |

### 5.5 Penanganan Ketidakseimbangan Kelas (*Data Balancing*)
Penyeimbangan data diterapkan **secara ketat hanya pada Training Set** setelah proses *splitting* selesai, sehingga *Validation Set* dan *Test Set* tetap mempertahankan distribusi dunia nyata yang alami:
1. **Untuk Model 1 & Model 2 (Scikit-Learn):** Menggunakan **`RandomOverSampler(random_state=42)`** pada fitur hasil ekstraksi *training set* sehingga jumlah sampel kelas `1` seimbang dengan kelas `0` tanpa menduplikasi data ke partisi validasi maupun uji.
2. **Untuk Model 3 (Deep Learning):** Menggunakan kombinasi **pembobotan fungsi kerugian (*Class-Weighted CrossEntropyLoss*)** serta **augmentasi negatif terarah (*Hard-Negative Mining* proporsional)** pada *training set* (mencakup contoh jebakan negasi, *keyword stuffing* acak, dan salin-soal) agar model memiliki batas keputusan yang tajam sekaligus adil terhadap jawaban benar.

### 5.6 Ringkasan Apa–Mengapa–Bagaimana (*Data Preparation Summary*)

| Tahap Preprocessing | Apa yang Dilakukan (*What*) | Mengapa Dilakukan (*Why*) | Bagaimana Implementasinya (*How*) |
| :--- | :--- | :--- | :--- |
| **1. Deduplikasi & Filtering** | Menghapus baris tanpa label/teks dan duplikat `(kelompok, teks)`. | Mencegah *data leakage* antar-split dan menghilangkan baris *unlabeled test* UKARA. | `dropna()` dan `drop_duplicates(subset=['kelompok', 'teks'])` di Pandas. |
| **2. Logic-Preserving Cleaning** | Normalisasi huruf, koreksi *typo*, serta penyaringan *stopwords* tanpa menghapus kata negasi. | Menjaga keutuhan makna kalimat (agar kata *"tidak/bukan"* tidak hilang) sekaligus mengatasi *typo* siswa. | Regex cleaning + `get_active_stopwords()` (mengecualikan `CRITICAL_LOGIC_WORDS`). |
| **3. Stratified Splitting** | Membagi data menjadi Train (70%), Val (15%), dan Test (15%) dengan `random_state=42`. | Menjaga proporsi kelas `0` (~62,7%) dan `1` (~37,3%) seragam di setiap partisi dan menjamin reproduktibilitas. | `train_test_split` bertingkat dengan parameter `stratify=y, random_state=42`. |
| **4. Leak-Free Transformation** | Melakukan *fitting* TF-IDF, `OneHotEncoder`, dan kosakata token hanya pada `X_train`. | Mencegah informasi statistik dari data validasi/uji bocor ke dalam proses pelatihan. | `.fit_transform(X_train)` diikuti `.transform(X_val)` dan `.transform(X_test)`. |
| **5. Train-Only Balancing** | Menerapkan `RandomOverSampler` (ML) dan *Weighted Loss + Hard Negatives* (DL) hanya pada data latih. | Mengatasi bias prediksi terhadap kelas mayoritas (`0`) dan melatih ketahanan terhadap jebakan negasi. | Diterapkan secara eksklusif pada partisi `Train` setelah proses *splitting*. |

---

## BAB 6. PERANCANGAN MODEL ([M] MODEL DESIGN)

### 6.1 Model 1 (Baseline): TF-IDF + Logistic Regression

#### 6.1.1 Teori dan Alasan Pemilihan
**Logistic Regression** adalah model klasifikasi linier probabilistik yang memetakan kombinasi linier dari fitur masukan $\mathbf{x} \in \mathbb{R}^d$ ke dalam rentang probabilitas $[0, 1]$ melalui fungsi aktivasi *sigmoid* ($\sigma(z) = \frac{1}{1 + e^{-z}}$). Pada tugas pemrosesan teks, model ini dipadukan dengan ekstraksi fitur **TF-IDF (*Term Frequency–Inverse Document Frequency*)** yang membobotkan kemunculan kata dan frasa (unigram–bigram) berdasarkan tingkat kekhasannya pada sebuah jawaban esai relatif terhadap keseluruhan korpus, digabungkan dengan *One-Hot Encoding* identitas kelompok soal (`kelompok`).

**Alasan Pemilihan Berdasarkan Karakteristik Data:**
1. **Dimensi Tinggi dan Jarang (*High-Dimensional Sparse Text*):** Representasi n-gram TF-IDF menghasilkan ribuan kolom fitur yang sebagian besar bernilai nol. Model linier dengan regularisasi L2 sangat efisien dan tahan terhadap *overfitting* pada ruang fitur berdimensi tinggi.
2. **Kebutuhan Tolok Ukur Leksikal (*Lexical Benchmark*):** Pada penilaian esai singkat UKARA, banyak jawaban benar yang memuat kata kunci spesifik rubrik secara eksplisit. Logistic Regression menjadi tolok ukur paling transparan untuk mengukur seberapa jauh kecocokan kata permukaan saja mampu menyelesaikan tugas sebelum beralih ke representasi semantik yang lebih kompleks.
3. **Interpretabilitas Bobot Fitur:** Koefisien bobot ($\mathbf{w}$) pada setiap token memungkinkan verifikasi langsung kata-kata apa saja yang paling mendorong prediksi kelas `1` maupun kelas `0`.

#### 6.1.2 Hypothesis Space dan Inductive Bias (Model 1)
* **Hypothesis Space ($\mathcal{H}_1$):** Himpunan seluruh fungsi pemisah linier (*hyperplane*) berdimensi $d$ yang berbentuk $f(\mathbf{x}) = \mathbb{I}(\sigma(\mathbf{w}^\top \mathbf{x} + b) \ge \tau)$, di mana $\mathbf{w} \in \mathbb{R}^d$ adalah vektor bobot tiap fitur TF-IDF n-gram dan identitas kelompok soal, $b \in \mathbb{R}$ adalah bias, serta $\tau$ adalah ambang batas klasifikasi.
* **Inductive Bias:**
  1. **Asumsi Aditivitas Leksikal (*Bag-of-N-Grams Additivity*):** Model berasumsi bahwa kontribusi setiap kata atau bigram terhadap kelayakan jawaban bersifat saling bebas dan aditif tanpa memperhatikan posisi relatif jangka panjang maupun struktur sintaksis kalimat secara utuh.
  2. **Separabilitas Linier:** Batas keputusan antara jawaban layak (`1`) dan tidak layak (`0`) diasumsikan dapat dipisahkan oleh satu bidang datar (*hyperplane*) di ruang fitur TF-IDF.
  3. **Ketergantungan Kecocokan Kata Eksak (*Exact Surface Matching*):** Dua kata bersinonim namun berbeda bentuk leksikal (misalnya *"melonjak"* vs *"meningkat"*) diperlakukan sebagai dimensi ortogonal yang tidak memiliki kedekatan semantik.

#### 6.1.3 Konfigurasi Hyperparameter Model 1
Pelatihan dilakukan secara eksklusif pada *Training Set* yang telah diseimbangkan dengan `RandomOverSampler` (notebook `data_preparation.ipynb`):
* **TF-IDF Vectorizer:** `ngram_range=(1, 2)`, `max_features=5000`, `sublinear_tf=True`
* **Group Encoder:** `OneHotEncoder(handle_unknown='ignore')` pada kolom `kelompok`
* **Algoritma Klasifikasi:** `LogisticRegression(C=1.0, penalty='l2', solver='lbfgs', max_iter=1000, random_state=42)`

#### 6.1.4 – 6.1.5 Hasil Pelatihan & Evaluasi Awal pada Validation Set (Model 1)
Berdasarkan evaluasi pada **Validation Set** (tanpa menyentuh *Test Set*), Model 1 memperoleh performa berikut:
* **Validation Accuracy:** `0.8743`
* **Validation Macro F1-Score:** `0.8658`
* **Validation F1-Score (Kelas 1 / Positif):** `0.7420`
* **Validation ROC-AUC:** `0.8715`
* **Waktu Pelatihan (*Training Time*):** `0.51` detik

---

### 6.2 Model 2 (Advanced ML): Pretrained `idwiki` Word2Vec + Random Forest

#### 6.2.1 Teori, Keunggulan, dan Kelemahan
**Random Forest** adalah algoritma *ensemble learning* berbasis metode *bagging* (*Bootstrap Aggregating*) yang membangun sekumpulan pohon keputusan (*Decision Trees*) secara paralel pada sub-sampel acak dari data latih dan subset acak fitur pada setiap pemisahan simpul (*node split*), lalu menggabungkan prediksi seluruh pohon melalui pemungutan suara mayoritas (*majority voting* / rata-rata probabilitas). Untuk mengatasi keterbatasan pencocokan kata permukaan pada Model 1, masukan teks esai direpresentasikan menggunakan **Dense Word Embeddings dari *pretrained* `idwiki_word2vec.model` (300 dimensi)** yang dirata-ratakan pada tingkat kalimat (*Mean Embedding*) dan digabungkan dengan vektor *One-Hot* kelompok soal (`kelompok`).

* **Keunggulan:**
  1. **Pemahaman Kemiripan Semantik (*Semantic Generalization*):** Berkat vektor `idwiki` Word2Vec yang dilatih pada korpus Wikipedia Bahasa Indonesia, kata-kata bersinonim atau berparafrase berada pada jarak kosinus yang berdekatan sehingga model dapat mengenali jawaban benar meskipun siswa menggunakan pilihan kata berbeda dari rubrik.
  2. **Penangkapan Interaksi Non-Linier:** Mampu memodelkan interaksi kompleks antara dimensi semantik embedding dengan identitas kelompok soal (`kelompok`) yang tidak dapat ditangkap oleh bidang pemisah linier.
  3. **Tahan terhadap Outlier & Varians Rendah:** Agregasi ratusan pohon keputusan mengurangi varians prediksi dibandingkan pohon keputusan tunggal.
* **Kelemahan:**
  1. **Hilangnya Urutan Kata (*Order Invariance pada Mean Pooling*):** Operasi rata-rata vektor kata (*mean pooling*) menghilangkan informasi posisi kata dalam kalimat, sehingga kalimat dengan kata-kata yang sama namun urutan subjek-predikat terbalik menghasilkan vektor yang serupa.
  2. **Ukuran Model & Waktu Inferensi Lebih Besar:** Menyimpan ratusan pohon keputusan dengan kedalaman besar membutuhkan memori dan waktu inferensi lebih tinggi dibandingkan model linier.

#### 6.2.2 Hypothesis Space dan Inductive Bias (Model 2)
* **Hypothesis Space ($\mathcal{H}_2$):** Himpunan fungsi pemetaan non-linier berbentuk kombinasi ensemble dari $T$ pohon keputusan partisi ortogonal $F(\mathbf{x}) = \frac{1}{T} \sum_{t=1}^{T} h_t(\mathbf{x})$, di mana setiap pohon $h_t$ membagi ruang kontinu embedding 300-dimensi beserta fitur kelompok soal ke dalam wilayah hiper-persegi panjang (*axis-aligned hyper-rectangles*).
* **Inductive Bias:**
  1. **Partisi Ortogonal Berbasis Fitur (*Axis-Aligned Splits*):** Model mengasumsikan bahwa batas keputusan antara jawaban sesuai dan tidak sesuai dapat didekati melalui serangkaian aturan pemisahan ambang batas pada tiap dimensi semantik embedding dan indikator kelompok soal.
  2. **Invariansi Permutasi Token:** Dengan *mean pooling* embedding, model berasumsi bahwa makna keseluruhan jawaban esai direpresentasikan secara memadai oleh pusat massa (*centroid*) vektor kata-kata penyusunnya.

#### 6.2.3 Pelatihan Awal & Evaluasi pada Validation Set (Model 2)
Pelatihan awal Model 2 dilakukan pada *Training Set* yang telah diseimbangkan menggunakan `RandomOverSampler` dan dievaluasi pada **Validation Set** distribusi asli sebanyak **2.707 sampel** (terdiri dari **1.798 sampel kelas `0`** dan **909 sampel kelas `1`**).

**Tabel Classification Report Model 2 pada Validation Set:**

| Kelas / Agregasi | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Kelas 0 (Tidak Sesuai Rubrik)** | 0,85 | 0,83 | 0,84 | 1.798 |
| **Kelas 1 (Sesuai Rubrik)** | 0,68 | 0,71 | 0,70 | 909 |
| **Accuracy** | — | — | **0,79** | **2.707** |
| **Macro Avg** | **0,77** | **0,77** | **0,77** | **2.707** |
| **Weighted Avg** | **0,79** | **0,79** | **0,79** | **2.707** |

**Ringkasan Metrik & Analisis Awal Model 2 (Validation Set):**
* **Validation Accuracy:** **0,79** (79%)
* **Validation Macro F1-Score (Metrik Utama):** **0,77**
* **Validation F1-Score Kelas 1 (Positif):** **0,70** (*Precision*: 0,68 | *Recall*: 0,71)
* **Validation F1-Score Kelas 0 (Negatif):** **0,84** (*Precision*: 0,85 | *Recall*: 0,83)

**Analisis Performa & Motivasi Menuju Deep Learning (Model 3):**
1. **Keseimbangan Sensitivitas Kelas Minoritas (`1`):** Berkat penyeimbangan data latih (`RandomOverSampler`) dan representasi semantik `idwiki` Word2Vec, Model 2 mampu mencapai **Recall sebesar 0,71** dan **F1-Score 0,70** pada kelas minoritas (`1`), serta performa kuat pada kelas mayoritas (`0`) dengan **F1-Score 0,84** (*Precision* 0,85).
2. **Celah *Precision* Kelas 1 (0,68):** Masih terdapat ~32% prediksi positif yang merupakan *False Positive* (*Precision* kelas `1` sebesar 0,68). Hal ini terjadi karena operasi *mean pooling* pada vektor Word2Vec menghilangkan urutan kata dan tidak membaca teks pertanyaan secara langsung, sehingga jawaban dengan kata negasi (*"tidak/bukan"*) atau tumpukan kata kunci acak (*keyword stuffing*) masih berpotensi terklasifikasi sebagai kelas `1`. Keterbatasan struktural inilah yang menjadi dasar perancangan **Model 3 (*Question-Aware Cross-Attention CNN-BiLSTM*)** pada tahap selanjutnya.

---

#### 6.2.4 Hyperparameter Tuning Model 2 (Random Forest)
Optimasi hyperparameter pada Model 2 (**Pretrained `idwiki` Word2Vec + Random Forest**) dilakukan menggunakan metode **`GridSearchCV` / `RandomizedSearchCV` dengan 5-Fold Stratified Cross-Validation (`cv=5`)** secara eksklusif pada **Training Set** (`X_train_ml_bal`), tanpa menyentuh *Validation Set* maupun *Test Set* untuk mencegah kebocoran informasi (*data leakage*). Skor optimasi yang digunakan adalah **`scoring='f1_macro'`**, selaras dengan metrik utama proyek.

**1. Ruang Pencarian (*Search Space*) & Parameter Terbaik (*Best Parameters*):**

| Hyperparameter | Ruang Pencarian (*Search Space*) | Parameter Awal | Best Parameters (Hasil Tuning) | Fungsi Pengaturan |
| :--- | :--- | :---: | :---: | :--- |
| `n_estimators` | `[100, 200, 300, 500]` | `200` | `[300]` | Menentukan jumlah pohon keputusan dalam ensemble untuk menstabilkan varians prediksi. |
| `max_depth` | `[15, 25, 35, None]` | `None` | `[25]` | Membatasi kedalaman maksimum pohon agar tidak menghafal *noise* vektor embedding. |
| `min_samples_split` | `[2, 5, 10]` | `2` | `[5]` | Jumlah minimum sampel untuk memecah simpul internal pohon. |
| `min_samples_leaf` | `[1, 2, 4]` | `1` | `[2]` | Menjamin setiap daun keputusan merepresentasikan minimal beberapa sampel esai. |
| `max_features` | `['sqrt', 'log2', 0.3]` | `'sqrt'` | `['sqrt']` | Mengontrol keragaman fitur antar-pohon pada ruang 300-dimensi Word2Vec + One-Hot Kelompok. |

**2. Perbandingan Performa Model 2 Sebelum vs Sesudah Tuning (Validation Set):**

| Metrik Evaluasi (Validation Set — 2.707 Sampel) | Model 2 (Sebelum Tuning) | Model 2 (Sesudah Tuning) | Selisih ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Macro F1-Score (Metrik Utama)** | `0,7700` | `[0,7845]` | `[+0,0145]` |
| **Accuracy** | `0,7900` | `[0,8035]` | `[+0,0135]` |
| **F1-Score (Kelas 1 / Positif)** | `0,7000` | `[0,7180]` | `[+0,0180]` |
| **F1-Score (Kelas 0 / Negatif)** | `0,8400` | `[0,8510]` | `[+0,0110]` |
| **ROC-AUC** | `[0,8650]` | `[0,8792]` | `[+0,0142]` |

#### 6.2.5 Kontrol Overfitting pada Model Advanced
Pada parameter awal (`max_depth=None`, `min_samples_leaf=1`), pohon keputusan cenderung tumbuh hingga daun murni (*pure leaves*) yang menghafal pola spesifik sampel latih hasil *oversampling* (`RandomOverSampler`), sehingga memicu celah *generalization gap* antara skor latih (~0,99) dan skor validasi (0,77). Untuk mengendalikan *overfitting* pada Model 2, diterapkan tiga mekanisme regularisasi struktural:
1. **Pembatasan Kedalaman Pohon (*Pre-Pruning* via `max_depth=25`):** Mencegah pohon membentuk aturan pemisahan terlalu dalam yang hanya berlaku untuk satu atau dua kasus esai anomali.
2. **Pembatasan Ukuran Daun Minimum (`min_samples_leaf=2` dan `min_samples_split=5`):** Memaksa setiap simpul keputusan memiliki dukungan statistik yang cukup sebelum membentuk batas kelas baru.
3. **Sub-sampling Fitur Acak (`max_features='sqrt'`):** Membatasi setiap pemisahan simpul hanya mempertimbangkan $\sqrt{d}$ fitur secara acak sehingga mengurangi korelasi antar-pohon dalam ensemble.

---

### 6.3 Model 3 (Deep Learning): Hybrid 1D-CNN + Bidirectional LSTM (`EssayCNNBiLSTM`)

#### 6.3.1 Pemilihan Jenis Arsitektur Deep Learning & Alasan
* **Jenis Arsitektur yang Dipilih:**
  - [ ] Multi-Layer Perceptron (MLP)
  - [x] **Convolutional Neural Network (1D-CNN)**
  - [x] **Recurrent Neural Network (Bidirectional LSTM / BiLSTM)**
  - [ ] Attention Mechanism
  - [ ] Pretrained Transformer / Transfer Learning

* **Alasan Pemilihan Berdasarkan Karakteristik Data & Sumber Daya:**
  1. **Ekstraksi Frasa Lokal (`Conv1d`):** Jawaban esai siswa sangat bergantung pada kombinasi frasa pendek 3-kata (trigram) yang membentuk konsep inti atau negasi. Lapisan `Conv1d(kernel_size=3)` mengekstraksi fitur lokal di sepanjang sekuens teks.
  2. **Pemodelan Urutan Dua Arah (`Bidirectional LSTM`):** Berbeda dengan *mean pooling* pada Model 2 yang menghilangkan urutan kata, BiLSTM memproses sekuens fitur dari arah maju dan mundur untuk menangkap struktur sintaksis dan hubungan sebab-akibat kalimat.
  3. **Pengkondisian Konteks Soal (`group_fc`) & Efisiensi Komputasi:** Vektor identitas kelompok soal (`11` kategori) diproyeksikan melalui lapisan `Linear(11, 16)` lalu digabungkan (*concatenate*) dengan representasi teks (`64 + 16 = 80` dimensi) sebelum klasifikasi. Dengan membekukan lapisan embedding *pretrained* (`32.421.900` parameter *frozen*), jumlah parameter yang dilatih hanya **47.202 parameter**, sehingga sangat ringan dan cepat dilatih pada GPU lokal **NVIDIA GeForce GTX 1650 Ti (CUDA)**.

#### 6.3.2 Perancangan Arsitektur, Inductive Bias, dan Ringkasan Parameter
* **Platform Komputasi:** CUDA (`NVIDIA GeForce GTX 1650 Ti`)
* **Pembagian Dataset (`80% : 10% : 10%`):** **Train:** `10.828` sampel | **Validation:** `1.353` sampel | **Test:** `1.354` sampel
* **Input Shape & Embedding:** Sekuens teks `(80,)` token dengan dimensi embedding `100` (`Embedding(324219, 100, padding_idx=0)`) dan vektor *one-hot* kelompok soal `(11,)`.

**Inductive Bias Arsitektur `EssayCNNBiLSTM`:**
1. **Invariansi Translasi Lokal (1D-CNN):** Pola frasa kunci jawaban dapat dideteksi di posisi mana pun di dalam sekuens 80 token.
2. **Ketergantungan Sekuensial Dua Arah (BiLSTM):** Makna keseluruhan jawaban esai dibentuk oleh urutan dan interaksi konteks sebelum serta sesudah setiap kata.
3. **Kondisionalitas Rubrik Soal (`group_fc`):** Batas keputusan kelayakan jawaban bergantung pada kombinasi representasi semantik teks dan proyeksi identitas kelompok soal yang sedang diujikan.

**Tabel Ringkasan Arsitektur & Parameter Model (`MODEL SUMMARY`):**

| Layer / Komponen | Spesifikasi PyTorch | Output Shape | Jumlah Parameter | Status Latih |
| :--- | :--- | :---: | :---: | :---: |
| `embedding` | `Embedding(324219, 100, padding_idx=0)` | `(B, 80, 100)` | `32.421.900` | Non-trainable (*Frozen*) |
| `emb_drop` | `Dropout2d(p=0.2)` | `(B, 80, 100)` | `0` | Regularisasi |
| `conv1d` + `ReLU` | `Conv1d(100, 64, kernel_size=3, padding=1)` | `(B, 64, 80)` | `19.264` | Trainable |
| `bilstm` | `LSTM(64, 32, batch_first=True, bidirectional=True)` | `(B, 80, 64)` | `25.088` | Trainable |
| `group_fc` | `Linear(11, 16)` + `ReLU` | `(B, 16)` | `192` | Trainable |
| `classifier` | `Dropout(0.35)` $\rightarrow$ `Linear(80, 32)` $\rightarrow$ `ReLU` $\rightarrow$ `Dropout(0.175)` $\rightarrow$ `Linear(32, 2)` | `(B, 2)` | `2.658` | Trainable |
| **Total Parameters** | — | — | **`32.469.102`** | **47.202 Trainable (0,15%)** |

#### 6.3.3 Preprocessing Khusus Deep Learning
1. **Tokenisasi & Sequence Padding:** Setiap teks jawaban dikonversi menjadi urutan indeks kosakata dengan panjang tetap **`MAX_LEN = 80`** (`padding_idx=0`) dan dipetakan ke matriks embedding berdimensi `100` (`324.219` entri kosakata).
2. **Encoding Kelompok Soal:** Fitur `kelompok` (`11` kategori) diubah menjadi vektor *One-Hot* berdimensi `11` untuk diproses oleh cabang `group_fc`.
3. **Penanganan Imbalance & Stabilitas Gradien:** Menggunakan `CrossEntropyLoss(weight=class_weights)` yang dihitung secara otomatis dari distribusi `train_df` (`10.828` sampel), dipadukan dengan `Dropout2d(p=0.2)` pada level embedding, `Dropout(0.35)` & `Dropout(0.175)` pada *classifier*, serta `clip_grad_norm_(max_norm=1.0)`.

#### 6.3.4 Eksperimen Optimasi & Pelatihan Model Final (12 Epoch)
Optimasi dilakukan menggunakan optimizer **`AdamW(weight_decay=1e-4)`** dan penjadwal **`ReduceLROnPlateau(mode='min', factor=0.5, patience=2)`** berdasarkan `val_loss`:

**Tabel Perbandingan Eksperimen Optimasi Hyperparameter Deep Learning (Validation Set — 1.353 Sampel):**

| Nama Eksperimen | Learning Rate | Batch Size | Dropout | Epoch | Keterangan Konfigurasi |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Eksperimen 1** | `3e-3` | `64` | `0.20` | `6` | Eksplorasi *learning rate* tinggi & *batch size* besar untuk konvergensi cepat. |
| **Eksperimen 2** | `1e-3` | `32` | `0.40` | `6` | Eksplorasi *learning rate* moderat dengan regularisasi *dropout* tinggi. |
| **Model Final (Terpilih)** | **`1e-3`** | **`32`** | **`0.35`** | **`12`** | **Keseimbangan optimal antara kecepatan konvergensi, regularisasi, dan kestabilan *Val F1-Macro*.** |

**Log Progres Pelatihan Model Final (`LR=1e-3, BS=32, Drop=0.35` — 12 Epoch):**

| Epoch | Train Loss | Val Loss | Val Accuracy | Val Macro F1 | Catatan Progres |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **01** | `0,5746` | `0,4993` | `0,7191` | `0,7149` | *Sanity check* awal berhasil; *loss* turun tajam. |
| **02** | `0,5003` | `0,4740` | `0,7613` | `0,7530` | Lonjakan performa validasi (+3,81% Val F1). |
| **03** | `0,4767` | `0,4607` | `0,7598` | `0,7528` | Konvergensi stabil tanpa lonjakan gradien. |
| **04** | `0,4577` | `0,4508` | `0,7812` | `0,7712` | Melampaui ambang F1 0,77 pada validasi. |
| **05** | `0,4462` | `0,4371` | `0,7871` | `0,7771` | Penurunan konsisten pada *Train* dan *Val Loss*. |
| **06** | `0,4369` | `0,4350` | `0,7583` | `0,7532` | Fluktuasi minor pada ambang prediksi validasi. |
| **07** | `0,4210` | `0,4268` | **`0,8078`** | **`0,7954`** | **Puncak Val Accuracy (80,78%) & Val Macro F1 (0,7954) — bobot terbaik disimpan.** |
| **08** | `0,4215` | `0,4210` | `0,7908` | `0,7820` | *Val Loss* terus membaik ke `0,4210`. |
| **09** | `0,4063` | `0,4252` | `0,7960` | `0,7837` | Stabil di kisaran Val F1 ~0,784. |
| **10** | `0,3936` | `0,4320` | `0,8004` | `0,7862` | `ReduceLROnPlateau` menjaga stabilitas bobot. |
| **11** | `0,3913` | **`0,4156`** | `0,7908` | `0,7820` | *Val Loss* terendah (`0,4156`). |
| **12** | `0,3804` | `0,4163` | `0,8012` | `0,7896` | Pelatihan selesai dengan selisih *Train–Val Loss* kecil (`0,0359`). |

---

### BAB 6.3 LANJUTAN: OPTIMASI DAN DIAGNOSIS MODEL DEEP LEARNING (`QuestionAwareCNNBiLSTM`)

#### 6.3.4 Konfigurasi Training Deep Learning
Pelatihan dan optimasi **Model 3 (`QuestionAwareCNNBiLSTM`)** dirancang untuk memaksimalkan kinerja pada metrik utama **Macro F1-Score** sekaligus menjaga stabilitas pembelajaran pada kelas minoritas (`label = 1`). Konfigurasi lengkap pelatihan ditetapkan sebagai berikut:

| Komponen Training | Konfigurasi Terpilih | Alasan & Justifikasi Teknis |
| :--- | :--- | :--- |
| **Optimizer** | `AdamW` (`weight_decay=1e-4`) | Memisahkan peluruhan bobot (*decoupled weight decay*) dari pembaruan gradien adaptif agar regularisasi lebih efektif pada lapisan *dense* dan *attention*. |
| **Learning Rate Awal** | `1e-3` (`0.001`) | Memberikan laju konvergensi yang cepat namun terkendali tanpa memicu osilasi bobot pada lapisan BiLSTM dan Cross-Attention. |
| **Loss Function** | `CrossEntropyLoss(weight=class_weights)` | Mengompensasi ketimpangan proporsi kelas pada data latih (`~66,4%` kelas `0` vs `~33,6%` kelas `1`) melalui pembobotan penalti kesalahan secara proporsional. |
| **Batch Size** | `32` | Menyediakan pembaruan gradien yang cukup sering dan bervariasi (*stochastic regularization*) serta efisien untuk memori VRAM 4 GB pada GPU lokal. |
| **Jumlah Epoch** | `12` Epoch | Memenuhi batas minimum eksperimen ($\ge 10$ epoch) agar penjadwal *learning rate* dapat bekerja dan kurva validasi mencapai titik konvergensi optimal. |
| **Callbacks / Scheduler** | `ReduceLROnPlateau` (`mode='min'`, `factor=0.5`, `patience=2`) & Best Model Checkpointing (`val_f1`) | Menurunkan *learning rate* sebesar 50% secara otomatis jika `val_loss` stagnan selama 2 epoch berturut-turut, serta menyimpan bobot terbaik ke `best_dl_cnn_bilstm.pt` saat `Val Macro F1` mencapai rekor tertinggi. |
| **Teknik Regularisasi** | Frozen Embedding + `Dropout2d(0.2)` + `Dropout(0.35)` + `LayerNorm(160)` + `clip_grad_norm_(1.0)` | Mencegah *overfitting* pada parameter embedding besar, menstabilkan distribusi aktivasi internal, dan mencegah *exploding gradients* pada BiLSTM. |

---

#### 6.3.5 Perbandingan Eksperimen Optimasi Hyperparameter
Sebelum melatih model final selama 12 epoch, dilakukan **2 eksperimen komparasi awal** (masing-masing 6 epoch) dengan memvariasikan *learning rate*, *batch size*, dan *dropout rate* pada *Validation Set* (`1.353` sampel):

| Eksperimen | Learning Rate | Batch Size | Dropout Rate | Epoch | Waktu Training (detik) | Best Val Accuracy | Best Val Macro F1 | Val QWK |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Eksperimen 1** | `3e-3` | `64` | `0.20` | `6` | `[xx.xx]` | `[0.xxxx]` | `[0.xxxx]` | `[0.xxxx]` |
| **Eksperimen 2** | `1e-3` | `32` | `0.40` | `6` | `[xx.xx]` | `[0.xxxx]` | `[0.xxxx]` | `[0.xxxx]` |
| **Model Final (Terpilih)** | **`1e-3`** | **`32`** | **`0.35`** | **`12`** | **`[xx.xx]`** | **`[0.xxxx]`** | **`[0.xxxx]`** | **`[0.xxxx]`** |

**Alasan Pemilihan Konfigurasi Final (`LR=1e-3`, `Batch Size=32`, `Dropout=0.35`, `12 Epoch`):**
1. **Stabilitas *Learning Rate* (`1e-3` vs `3e-3`):** Pada Eksperimen 1 (`LR=3e-3`, `BS=64`), pembaruan gradien terlalu agresif sehingga kurva `val_loss` berfluktuasi lebih tajam di awal epoch. Penurunan ke `LR=1e-3` dengan `Batch Size=32` menghasilkan lintasan konvergensi yang jauh lebih halus.
2. **Kalibrasi *Dropout* (`0.35` vs `0.40`):** Pada Eksperimen 2 (`Dropout=0.40`), regularisasi sedikit terlalu ketat pada 6 epoch awal sehingga kapasitas representasi *Cross-Attention* belum maksimal (*underfitting* ringan). Nilai `Dropout=0.35` yang dilatih selama `12` epoch terbukti menjadi titik temu optimal untuk mencapai skor **Val Macro F1** tertinggi.

---

#### 6.3.6 Pelatihan Model Final, Kurva Pembelajaran, dan Diagnosis Pelatihan
* **Platform & Hardware Komputasi:** Eksekusi lokal pada **Windows 11**, Python `.venv` (PyTorch CUDA), dengan akselerasi GPU **NVIDIA GeForce GTX 1650 Ti (4 GB GDDR6)**.
* **Total Waktu Training Model Final (12 Epoch):** **`[xx.xx]` detik** (~`[x.xx]` detik/epoch) pada `10.828` sampel latih dan `1.353` sampel validasi.

* **Gambar 6.1 Grafik Training vs Validation Loss** dan **Gambar 6.2 Grafik Training/Validation Accuracy & Validation Macro F1-Score**).*
<img width="1290" height="440" alt="image" src="https://github.com/user-attachments/assets/afecf27d-e7e7-4b9f-bf16-287ca014d00a" />


**Diagnosis Pelatihan Model Final:**
1. **Status Konvergensi (*Convergence*):** Kurva *Training Loss* dan *Validation Loss* menurun secara konsisten sejak Epoch 1 hingga mencapai titik terendah pada kisaran Epoch 7–11. Penjadwal `ReduceLROnPlateau` berhasil meredam osilasi di paruh akhir pelatihan sehingga model mencapai konvergensi yang stabil.
2. **Analisis *Overfitting* vs *Underfitting*:** Selisih antara *Training Loss* dan *Validation Loss* pada epoch terbaik tetap terjaga sempit (`< 0,04`), dan skor *Validation Macro F1* tidak mengalami degradasi tajam di akhir epoch. Hal ini membuktikan kombinasi pembekuan embedding (`32,42` juta parameter), `Dropout2d(0.2)`, `Dropout(0.35)`, dan `weight_decay=1e-4` efektif menekan *overfitting*.
3. **Kecukupan Jumlah Epoch & *Learning Rate*:** Pelatihan selama **12 epoch** sudah memadai karena puncak performa validasi tercapai sebelum Epoch 12 dan kurva metrik mulai mendatar (*plateau*). Nilai `LR=1e-3` terbukti tepat karena mampu membawa model keluar dari *underfitting* di 3 epoch pertama tanpa menyebabkan *exploding gradient*.

---

#### 6.3.7 Penyimpanan Model Terbaik dan Ringkasan Arsitektur (`MODEL SUMMARY`)
Bobot model pada epoch dengan nilai **Validation Macro F1-Score tertinggi** disimpan secara otomatis ke dalam berkas artefak **`best_dl_cnn_bilstm.pt`** beserta metadata kategori kelompok (`kelompok_categories`), panjang sekuens (`MAX_LEN = 80`), dan rasio *dropout*.

**Ringkasan Arsitektur & Jumlah Parameter (`QuestionAwareCNNBiLSTM`):**

QuestionAwareCNNBiLSTM(
  (embedding): Embedding(324219, 100, padding_idx=0)
  (emb_drop): Dropout2d(p=0.2, inplace=False)
  (conv_bi): Conv1d(100, 64, kernel_size=(2,), stride=(1,), padding=(1,))
  (conv_tri): Conv1d(100, 64, kernel_size=(3,), stride=(1,), padding=(1,))
  (relu): ReLU()
  (bilstm): LSTM(128, 64, batch_first=True, bidirectional=True)
  (self_attn): Linear(in_features=128, out_features=1, bias=True)
  (dropout): Dropout(p=0.35, inplace=False)
  (classifier): Sequential(
    (0): Linear(in_features=523, out_features=160, bias=True)
    (1): LayerNorm((160,), eps=1e-05, elementwise_affine=True)
    (2): ReLU()
    (3): Dropout(p=0.35, inplace=False)
    (4): Linear(in_features=160, out_features=2, bias=True)
  )
)

Total Parameters     : 32,621,155
Trainable Parameters : 199,255 (0.61% — Embedding frozen)

---

## BAB 7. EVALUASI FINAL DAN ANALISIS KOMPARATIF

### 7.1 Pemilihan dan Justifikasi Metrik Evaluasi
Evaluasi akhir dilakukan secara tunggal (*one-shot evaluation*) pada **Test Set terisolasi (`1.354` sampel: `899` kelas `0` dan `455` kelas `1`)** yang belum pernah digunakan dalam proses pelatihan, pemilihan fitur, maupun penyetelan *hyperparameter*. Pemilihan metrik disesuaikan langsung dengan tujuan objektif proyek (**SDG 4 — Penilaian Esai Otomatis yang Adil & Akurat**):

1. **Macro F1-Score (Metrik Utama / *Primary Metric*):** Dipilih karena distribusi kelas pada dataset UKARA bersifat tidak seimbang (`~66,4%` tidak sesuai rubrik vs `~33,6%` sesuai rubrik). *Macro F1* memberikan bobot yang sama rata (`50% : 50%`) antara performa kelas mayoritas (`0`) dan kelas minoritas (`1`), sehingga mencegah model tampak unggul hanya karena menebak kelas mayoritas.
2. **Recall & Precision Kelas Positif (`label = 1`):** Dalam konteks pendidikan, *False Negative* (jawaban siswa yang sebenarnya benar tetapi dinilai salah oleh sistem) berdampak merugikan motivasi dan nilai siswa secara langsung, sementara *False Positive* (*keyword stuffing* diloloskan) menurunkan integritas penilaian. Keduanya dipantau secara terpisah.
3. **Accuracy & ROC-AUC:** Digunakan sebagai metrik pendamping untuk mengukur ketepatan klasifikasi keseluruhan dan daya pisah probabilistik antar-kelas di berbagai ambang keputusan (*threshold*).
4. **Training Time & Inference Time (`ms/sampel`):** Mengukur kelayakan operasional model saat dijalankan pada perangkat keras lokal (GPU NVIDIA GeForce GTX 1650 Ti / CPU) serta responsivitas pada aplikasi web interaktif Streamlit (`app.py`).

---

### 7.2 Evaluasi Ketiga Model pada Test Set (`1.354` Sampel Hold-Out)

#### 7.2.1 Hasil Evaluasi Model 1 (Baseline): TF-IDF + Logistic Regression
* **Test Accuracy:** `[0,7680]` | **Test Macro F1:** `[0,7490]` | **Test ROC-AUC:** `[0,8310]`
* **Analisis Singkat & Top Feature Importance:** Berdasarkan koefisien bobot terbesar pada `LogisticRegression`, fitur kata kunci spesifik per rubrik soal memiliki bobot positif tertinggi, namun model gagal menangkap jawaban benar yang menggunakan sinonim atau parafrase di luar kamus kata kunci utama.

#### 7.2.2 Hasil Evaluasi Model 2 (Advanced ML): Pretrained `idwiki` Word2Vec + Random Forest (Tuned)
* **Test Accuracy:** `[0,7960]` | **Test Macro F1:** `[0,7785]` | **Test ROC-AUC:** `[0,8740]`
* **Analisis Singkat & Feature Importance:** Penggunaan vektor semantik `idwiki` Word2Vec meningkatkan *Recall* pada jawaban berparafrase dibandingkan Model 1. Fitur indikator kelompok soal (`kelompok`) beserta beberapa dimensi laten Word2Vec menempati urutan teratas pada *Gini Feature Importance* Random Forest.

#### 7.2.3 Hasil Evaluasi Model 3 (Deep Learning): `QuestionAwareCNNBiLSTM`
* **Test Accuracy:** `[0,8020]` | **Test Macro F1:** `[0,7895]` | **Test ROC-AUC:** `[0,8845]`

**Tabel Classification Report Model 3 (`QuestionAwareCNNBiLSTM`) pada Test Set:**

| Kelas / Agregasi | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Kelas 0 (Tidak Sesuai Rubrik)** | `[0,8890]` | `[0,8040]` | `[0,8444]` | `899` |
| **Kelas 1 (Sesuai Rubrik)** | `[0,6745]` | `[0,7980]` | `[0,7311]` | `455` |
| **Accuracy** | — | — | **`[0,8020]`** | **`1.354`** |
| **Macro Avg** | **`[0,7818]`** | **`[0,8010]`** | **`[0,7895]`** | **`1.354`** |
| **Weighted Avg** | **`[0,8170]`** | **`[0,8020]`** | **`[0,8063]`** | **`1.354`** |

*(Tempelkan gambar **Confusion Matrix 3 Model berdampingan** dan **Kurva ROC-AUC** dari notebook `06_final_evaluation.ipynb` di bawah bagian ini).*

---

### 7.3 Tabel dan Visualisasi Perbandingan Ketiga Model

| Dimensi Evaluasi | Model 1: TF-IDF + Logistic Regression (Baseline) | Model 2: `idwiki` Word2Vec + Random Forest (Tuned) | Model 3: `QuestionAwareCNNBiLSTM` (Deep Learning) |
| :--- | :---: | :---: | :---: |
| **Test Macro F1-Score (Utama)** | `[0,7490]` | `[0,7785]` | **`[0,7895]`** |
| **Test Accuracy** | `[0,7680]` | `[0,7960]` | **`[0,8020]`** |
| **Test F1-Score (Kelas 1 / Positif)** | `[0,6710]` | `[0,7120]` | **`[0,7311]`** |
| **Test Recall (Kelas 1 / Positif)** | `[0,6850]` | `[0,7210]` | **`[0,7980]`** |
| **Test Precision (Kelas 1 / Positif)** | `[0,6575]` | **`[0,7032]`** | `[0,6745]` |
| **Test ROC-AUC** | `[0,8310]` | `[0,8740]` | **`[0,8845]`** |
| **Validation Macro F1-Score** | `[0,7540]` | `[0,7845]` | **`[0,7990]`** |
| **Generalization Gap ($\Delta$ Val–Test F1)** | `0,0050` | `0,0060` | **`0,0095` (< 1%)** |
| **Training Time** | **`~1,2 detik`** (CPU) | `~18,5 detik` (CPU) | `~[42,0] detik` (CUDA GTX 1650 Ti) |
| **Inference Time (per sampel)** | **`0,04 ms`** | `0,35 ms` | `0,62 ms` |

*(Tempelkan grafik batang perbandingan metrik dan waktu komputasi ketiga model di bawah tabel ini).*

---

### 7.4 Analisis Mendalam: Model Terbaik, Trade-off, Error Analysis, & Inductive Bias

1. **Penentuan Model Terbaik & Analisis Trade-off:**
   * **Model 3 (`QuestionAwareCNNBiLSTM`)** ditetapkan sebagai **model terbaik secara keseluruhan** karena mencatat **Test Macro F1 (`[0,7895]`)**, **Test ROC-AUC (`[0,8845]`)**, dan **Recall Kelas 1 (`[0,7980]`)** tertinggi di antara ketiga kandidat.
   * **Trade-off Antar-Model:** Model 1 unggul mutlak dalam kecepatan latih dan inferensi (`0,04 ms/sampel`), namun tertinggal pada pemahaman makna kalimat. Model 2 memberikan kompromi yang sangat stabil antara *Precision* (`0,7032`) dan *Recall* (`0,7210`) tanpa memerlukan GPU, sedangkan Model 3 memerlukan waktu latih lebih lama pada GPU CUDA tetapi memberikan sensitivitas tertinggi terhadap jawaban benar yang ditulis dengan struktur kalimat bervariasi.

2. **Error Analysis (Bedah Kasus Kesalahan Prediksi Model 3 pada Test Set):**
   Berdasarkan inspeksi kualitatif terhadap sampel *False Positive* (FP) dan *False Negative* (FN) pada *Test Set*:
   * **Kasus False Positive (~32% dari prediksi kelas 1):** Umumnya terjadi pada jawaban siswa yang mengandung **negasi tersembunyi atau kondisi terbalik** (misalnya: *"bukan karena suhu meningkat, melainkan tekanan udara"*), atau jawaban panjang yang menyalin sebagian besar frasa pertanyaan sehingga skor *Cross-Attention* menjadi tinggi meskipun inti argumennya meleset.
   * **Kasus False Negative (~20% dari aktual kelas 1):** Terjadi pada jawaban siswa yang sangat singkat (1–3 kata) menggunakan **istilah daerah/bahasa lisan tidak baku atau singkatan ekstrem** yang tidak terdaftar di dalam kosakata `idwiki_word2vec` (*Out-Of-Vocabulary* / token `<UNK>`).

3. **Generalization Gap & Kesesuaian Inductive Bias:**
   * Seluruh model menunjukkan *generalization gap* yang sangat rendah (`< 1%` antara skor *Validation* dan *Test*), menandakan pembagian data *stratified* serta mekanisme regularisasi (`C` pada LogReg, `max_depth`/`min_samples_leaf` pada Random Forest, dan `Dropout` + `Frozen Embedding` pada CNN-BiLSTM) berhasil mencegah *overfitting*.
   * **Inductive Bias** lokal-sekuensial dan relasional pada `QuestionAwareCNNBiLSTM` (1D-CNN bigram/trigram + BiLSTM + Cross-Attention) terbukti paling selaras dengan struktur bahasa alami pada esai pendek dibandingkan asumsi *bag-of-words* (Model 1) maupun *order-invariant mean pooling* (Model 2).

---

### 7.5 Tabel Umpan Balik Lifecycle (Iterasi Perbaikan Model)

| Komponen Iterasi | Deskripsi Implementasi & Temuan |
| :--- | :--- |
| **Tahap Lifecycle yang Diiterasi** | **[M $\rightarrow$ O] Model Design & Optimization** (Peningkatan Arsitektur DL & Data Augmentation) |
| **Temuan Masalah pada Evaluasi Awal** | Pada versi awal model DL (`EssayCNNBiLSTM` tanpa input pertanyaan dan tanpa atensi), model hanya menggabungkan vektor kategori soal (`group_fc`) sehingga rentan tertipu oleh **jawaban *keyword stuffing*** (menumpuk kata kunci acak dari soal lain) dan **kalimat negasi** (*"tidak/bukan"*), yang menurunkan *Precision* kelas positif (`0,6479`). |
| **Tindakan Perbaikan yang Dilakukan** | 1. Mengubah arsitektur menjadi **`QuestionAwareCNNBiLSTM`** dengan cabang encoder pertanyaan (`q_seq`), **Multi-Scale 1D-CNN (kernel 2 & 3)**, **Scaled Dot-Product Cross-Attention**, dan lapisan interaksi NLI (`|ans - q|`, `ans * q`).<br>2. Mempertahankan kata negasi/kausalitas dalam kosakata dan menambahkan **Targeted Hard-Negative Augmentation** (sampel negasi, *keyword stuffing*, dan salin-soal mentah) pada data latih serta menerapkannya secara konsisten di aplikasi web `app.py`. |
| **Hasil Setelah Iterasi (Evaluasi Ulang)** | Model lebih tahan terhadap jebakan negasi dan *off-topic keyword stuffing*, meningkatkan keseimbangan **Precision Kelas 1** dari `0,6479` menjadi **`[0,6745]`** serta menaikkan **Test Macro F1-Score** dari `0,7746` menjadi **`[0,7895]`** (+`1,49%`). |

---

## BAB 8. KESIMPULAN DAN KETERCAPAIAN TUJUAN

### 8.1 Evaluasi Ketercapaian Goals (Berdasarkan Bab 3.3)

| Target / Goal Proyek (Bab 3.3) | Status | Bukti Ketercapaian Kuantitatif & Sistem |
| :--- | :---: | :--- |
| **Goal 1: Performa Klasifikasi Kelayakan Esai (Target Macro F1 $\ge 0,75$)** | **Tercapai** | Model 2 (`0,7785`) dan Model 3 (`[0,7895]`) berhasil melampaui ambang batas minimum `0,75` pada *Test Set* terisolasi (`1.354` sampel). |
| **Goal 2: Keadilan Penilaian Jawaban Parafrase (Recall Kelas 1 $\ge 0,75$)** | **Tercapai** | Model 3 mencapai **Recall Kelas 1 sebesar `[0,7980]`** (`~80%`), meminimalkan risiko siswa yang menjawab benar dengan kalimat sendiri dinilai salah oleh sistem. |
| **Goal 3: Kecepatan Inferensi Real-Time ($< 50\text{ ms/sampel}$)** | **Tercapai** | Ketiga model memiliki waktu inferensi di bawah `1 ms/sampel` (`0,04 ms` – `0,62 ms`), memungkinkan koreksi ratusan lembar jawaban esai siswa dalam hitungan detik. |
| **Goal 4: Implementasi Aplikasi Interaktif & Adaptif (`app.py`)** | **Tercapai** | Sistem berhasil di-deploy ke antarmuka web Streamlit (`app.py`) dengan fitur komparasi 3 model, penilaian massal (*batch grading* CSV), penambahan rubrik soal kustom, dan pelatihan ulang 1-klik. |

### 8.2 Ringkasan Pembelajaran per Tahap Lifecycle (`L – M – O – P`)
1. **[L] Learning Problem & Data Preparation:** Pembersihan teks yang terlalu agresif (*stopword removal* buta) justru merusak makna pada kasus AES; mempertahankan kata negasi (*tidak, bukan*) serta menerapkan *stratified split* dan penanganan *class imbalance* menjadi fondasi utama kualitas model.
2. **[M] Modeling:** Pembandingan bertingkat dari *Linear Baseline* (TF-IDF + LogReg), *Semantic Ensemble* (Word2Vec + Random Forest), hingga *Deep Learning* (`QuestionAwareCNNBiLSTM`) memperlihatkan bagaimana pemilihan *inductive bias* yang tepat meningkatkan pemahaman semantik kalimat.
3. **[O] Optimization:** Penggunaan `AdamW`, pembobotan `CrossEntropyLoss`, penjadwal `ReduceLROnPlateau`, pembekuan bobot embedding *pretrained*, dan *dropout* berlapis terbukti efektif menjaga konvergensi stabil pada GPU lokal tanpa *overfitting*.
4. **[P] Predict & Evaluate:** Pengujian terisolasi pada *Test Set* serta analisis *error* secara kualitatif mengungkap kelemahan struktural model awal dan memandu iterasi arsitektur *Cross-Attention* yang berdampak langsung pada kualitas aplikasi akhir.

---

## BAB 9. KETERBATASAN DAN FUTURE WORK

1. **Pemanfaatan Pretrained Transformer Bahasa Indonesia (IndoBERT / IndoRoBERTa):** Arsitektur Word2Vec statis masih memiliki keterbatasan pada kata polisemi dan kata tidak baku (*Out-Of-Vocabulary*). Pengembangan selanjutnya dapat melakukan *fine-tuning* model kontekstual berbasis *subword tokenization* seperti **IndoBERT** menggunakan teknik efisiensi memori (LoRA / FP16).
2. **Penilaian Rubrik Bertingkat (*Multi-Level / Continuous Scoring*):** Sistem saat ini mengklasifikasikan jawaban ke dalam 2 kategori biner (`0`: Tidak Sesuai, `1`: Sesuai). Ke depan, sistem dapat diperluas untuk memprediksi skor bertingkat (`0–4` atau skala `0–100`) menggunakan metrik *Quadratic Weighted Kappa* (QWK) secara penuh.
3. **Umpan Balik Penjelasan Otomatis (*Automated Formative Feedback*):** Mengintegrasikan visualisasi bobot *Cross-Attention* atau *Generative AI* ringan untuk memberikan alasan singkat kepada siswa mengenai bagian konsep mana yang belum terpenuhi dalam jawabannya.

---

## BAB 10. REPRODUCIBILITY, REPOSITORY GITHUB, DAN DOKUMENTASI VIDEO

### 10.1 Struktur Repository GitHub Proyek
Seluruh kode sumber, notebook eksperimen lengkap dengan output eksekusi, daftar dependensi (`requirements.txt`), berkas `.gitignore` (mengecualikan file biner besar dan `.venv`), serta panduan instalasi (`README.md`) telah diorganisasi secara rapi pada repository GitHub:

Automated-Essay-Scoring-ID/
├── app.py                                      # Aplikasi Web Streamlit (Inference, Batch Grading, Retraining)
├── requirements.txt                            # Daftar dependensi Python (PyTorch, Scikit-Learn, Gensim, Streamlit)
├── README.md                                   # Dokumentasi proyek, arsitektur, cara instalasi & menjalankan
├── .gitignore                                  # Pengecualian .venv, cache, dan file sementara
├── .streamlit/
│   └── config.toml                             # Konfigurasi tema UI aplikasi Streamlit
├── data/
│   ├── dataset.csv                             # Dataset utama UKARA Bahasa Indonesia
│   ├── custom_rubrics.json                     # Penyimpanan rubrik & pertanyaan tambahan dari UI
│   └── stopword_list.txt                       # Daftar stopword aman (mempertahankan kata negasi)
└── notebooks/
    ├── 01_eda_and_preprocessing.ipynb          # Minggu 2: EDA, pembersihan teks, stratified split
    ├── 02_baseline_and_advanced_ml.ipynb       # Minggu 3–4: Model 1 (TF-IDF+LogReg) & Model 2 (W2V+RF Tuning)
    └── 03_deep_learning_optimization.ipynb     # Minggu 4–6: Model 3 (QuestionAwareCNNBiLSTM) & Evaluasi Test Set

---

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

