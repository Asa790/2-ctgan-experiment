import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from src.config import (
    FULL_TRAIN_PATH, FULL_VAL_PATH, FULL_TEST_PATH,
    PROCESSED_DATA_DIR, PCA_COMPONENTS, SEED,
)


def transform_and_merge(df: pd.DataFrame, emb_cols, other_cols, scaler, pca, pca_cols) -> pd.DataFrame:
    X_scaled = scaler.transform(df[emb_cols])
    X_pca = pca.transform(X_scaled)
    pca_df = pd.DataFrame(X_pca, columns=pca_cols)
    other_df = df[other_cols].reset_index(drop=True)
    # Susunan: 13 metadata + 64 PCA + label
    meta_only = [c for c in other_cols if c != "label"]
    return pd.concat([other_df[meta_only], pca_df, other_df[["label"]]], axis=1)


def main():
    train_df = pd.read_parquet(FULL_TRAIN_PATH)
    val_df = pd.read_parquet(FULL_VAL_PATH)
    test_df = pd.read_parquet(FULL_TEST_PATH)

    emb_cols = [c for c in train_df.columns if c.startswith("emb_")]
    other_cols = [c for c in train_df.columns if not c.startswith("emb_")]
    pca_cols = [f"pca_{i}" for i in range(PCA_COMPONENTS)]

    # Fit Scaler & PCA HANYA pada data train
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(train_df[emb_cols])

    pca = PCA(n_components=PCA_COMPONENTS, random_state=SEED)
    pca.fit(X_train_scaled)

    explained_var = pca.explained_variance_ratio_.sum() * 100
    print(f"PCA {len(emb_cols)} -> {PCA_COMPONENTS} dimensi | Explained Variance: {explained_var:.2f}%")

    train_pca = transform_and_merge(train_df, emb_cols, other_cols, scaler, pca, pca_cols)
    val_pca = transform_and_merge(val_df, emb_cols, other_cols, scaler, pca, pca_cols)
    test_pca = transform_and_merge(test_df, emb_cols, other_cols, scaler, pca, pca_cols)

    train_pca.to_parquet(PROCESSED_DATA_DIR / "train_pca.parquet", index=False)
    val_pca.to_parquet(PROCESSED_DATA_DIR / "val_pca.parquet", index=False)
    test_pca.to_parquet(PROCESSED_DATA_DIR / "test_pca.parquet", index=False)

    print(f"Selesai! Total fitur baru: {train_pca.shape[1] - 1} (13 metadata + {PCA_COMPONENTS} PCA)")


if __name__ == "__main__":
    main()