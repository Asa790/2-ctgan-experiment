import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import HAM_PATH, SPAM_PATH, TEXT_COL, SEED, TRAIN_PATH, VAL_PATH, TEST_PATH
from src.features import extract_metadata, extract_indobert


def main():
    print("Membaca dataset...")
    ham_df = pd.read_csv(HAM_PATH, encoding="utf-8")
    spam_df = pd.read_csv(SPAM_PATH, encoding="utf-8")

    ham_df["label"] = 0
    spam_df["label"] = 1

    df = pd.concat(
        [ham_df[[TEXT_COL, "label"]], spam_df[[TEXT_COL, "label"]]], ignore_index=True
    )
    df = df.dropna(subset=[TEXT_COL]).reset_index(drop=True)
    print(f"Total data: {len(df)} (HAM: {(df['label']==0).sum()}, SPAM: {(df['label']==1).sum()})")

    print("Mengekstrak 13 fitur metadata...")
    meta_df = extract_metadata(df[TEXT_COL])

    clean_texts = (
        df[TEXT_COL]
        .astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .tolist()
    )
    emb_df = extract_indobert(clean_texts)

    full_df = pd.concat([meta_df, emb_df, df[["label"]]], axis=1)

    # Stratified split 70 : 10 : 20
    train_df, temp_df = train_test_split(
        full_df, test_size=0.30, stratify=full_df["label"], random_state=SEED
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=(2 / 3), stratify=temp_df["label"], random_state=SEED
    )

    train_df.to_parquet(TRAIN_PATH, index=False)
    val_df.to_parquet(VAL_PATH, index=False)
    test_df.to_parquet(TEST_PATH, index=False)

    print(f"\nSelesai! Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")


if __name__ == "__main__":
    main()