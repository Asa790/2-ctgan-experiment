from pathlib import Path

# Base paths
ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DATA_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results"

PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Raw CSV paths
HAM_PATH = RAW_DATA_DIR / "ham_gabungan_unique.csv"
SPAM_PATH = RAW_DATA_DIR / "spam_gabungan_unique.csv"

# Saklar PCA & konfigurasi fitur
USE_PCA = False
PCA_COMPONENTS = 64

# Path dataset asli (781 fitur) - dibaca oleh step1b_apply_pca.py
FULL_TRAIN_PATH = PROCESSED_DATA_DIR / "train.parquet"
FULL_VAL_PATH = PROCESSED_DATA_DIR / "val.parquet"
FULL_TEST_PATH = PROCESSED_DATA_DIR / "test.parquet"

# Path aktif yang otomatis dipakai step2, step3, step4
if USE_PCA:
    TRAIN_PATH = PROCESSED_DATA_DIR / "train_pca.parquet"
    VAL_PATH = PROCESSED_DATA_DIR / "val_pca.parquet"
    TEST_PATH = PROCESSED_DATA_DIR / "test_pca.parquet"
    SYN_SPAM_PATH = PROCESSED_DATA_DIR / "synthetic_spam_pca.parquet"
else:
    TRAIN_PATH = FULL_TRAIN_PATH
    VAL_PATH = FULL_VAL_PATH
    TEST_PATH = FULL_TEST_PATH
    SYN_SPAM_PATH = PROCESSED_DATA_DIR / "synthetic_spam.parquet"

# Konfigurasi umum
TEXT_COL = "teks"
SEED = 42
MODEL_NAME = "indobenchmark/indobert-base-p1"
BATCH_SIZE = 64

NUMERIC_META_COLS = [
    "message_length", "word_count", "avg_word_length", "url_count",
    "digit_ratio", "uppercase_ratio", "exclamation_count", "question_count",
]
BINARY_COLS = [
    "has_url", "has_apk_flag", "has_pdf_flag", "has_phone_number", "has_money_mention",
]

# Konfigurasi eksperimen (epochs dinaikkan untuk kualitas CTGAN lebih baik)
CTGAN_EPOCHS = 250
CTGAN_PAC = 10
CTGAN_N_GENERATE = 3500
PROPORTIONS = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 0.67, 1.0]
SEEDS = [42, 100, 2024, 7, 99]
