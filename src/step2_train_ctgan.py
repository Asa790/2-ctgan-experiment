import pandas as pd
from ctgan import CTGAN
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from src.config import (
    TRAIN_PATH, SYN_SPAM_PATH, BINARY_COLS,
    CTGAN_EPOCHS, CTGAN_PAC, CTGAN_N_GENERATE,
)


def main():
    train_df = pd.read_parquet(TRAIN_PATH)
    feature_cols = [c for c in train_df.columns if c != "label"]
    train_spam = train_df[train_df["label"] == 1][feature_cols].reset_index(drop=True)

    print(f"Melatih CTGAN pada {len(train_spam)} sampel SPAM...")
    ctgan = CTGAN(epochs=CTGAN_EPOCHS, batch_size=500, pac=CTGAN_PAC, verbose=True)
    ctgan.fit(train_spam, discrete_columns=BINARY_COLS)

    print(f"Generating {CTGAN_N_GENERATE} sampel SPAM sintetis...")
    syn_raw = ctgan.sample(CTGAN_N_GENERATE)

    # Nearest Neighbors Label Integrity Filter
    scaler = StandardScaler()
    X_real_all = scaler.fit_transform(train_df[feature_cols])
    y_real_all = train_df["label"].values
    X_syn = scaler.transform(syn_raw[feature_cols])

    nn = NearestNeighbors(n_neighbors=5, metric="euclidean")
    nn.fit(X_real_all)
    _, indices = nn.kneighbors(X_syn)

    neighbor_labels = y_real_all[indices]
    keep_mask = neighbor_labels.mean(axis=1) >= 0.5
    syn_filtered = syn_raw[keep_mask].reset_index(drop=True)
    syn_filtered["label"] = 1

    print(f"Filter NN: {len(syn_raw)} -> {len(syn_filtered)} valid ({len(syn_raw) - len(syn_filtered)} dibuang).")
    syn_filtered.to_parquet(SYN_SPAM_PATH, index=False)
    print(f"Disimpan ke {SYN_SPAM_PATH}")


if __name__ == "__main__":
    main()