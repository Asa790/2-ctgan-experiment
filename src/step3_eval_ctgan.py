import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sdmetrics.single_column import KSComplement, TVComplement
from sdmetrics.single_table import LogisticDetection
from src.config import TRAIN_PATH, SYN_SPAM_PATH, RESULTS_DIR, BINARY_COLS, NUMERIC_META_COLS


def main():
    train_df = pd.read_parquet(TRAIN_PATH)
    syn_df = pd.read_parquet(SYN_SPAM_PATH)

    feature_cols = [c for c in train_df.columns if c != "label"]
    cont_cols = [c for c in feature_cols if c not in BINARY_COLS]
    meta_cols = NUMERIC_META_COLS + BINARY_COLS

    real_spam = train_df[train_df["label"] == 1][feature_cols].reset_index(drop=True)
    syn_spam = syn_df[feature_cols].reset_index(drop=True)

    ks_scores = [KSComplement.compute(real_spam[c], syn_spam[c]) for c in cont_cols]
    tvd_scores = [TVComplement.compute(real_spam[c], syn_spam[c]) for c in BINARY_COLS]
    w_meta = {c: wasserstein_distance(real_spam[c], syn_spam[c]) for c in NUMERIC_META_COLS}

    corr_real = real_spam[meta_cols].corr().fillna(0).values
    corr_syn = syn_spam[meta_cols].corr().fillna(0).values
    corr_sim = 1.0 - np.mean(np.abs(corr_real - corr_syn)) / 2.0

    det_score = LogisticDetection.compute(
        real_data=real_spam[meta_cols], synthetic_data=syn_spam[meta_cols]
    )

    scaler = StandardScaler()
    X_real = scaler.fit_transform(real_spam)
    X_syn = scaler.transform(syn_spam)
    nn = NearestNeighbors(n_neighbors=1).fit(X_real)
    dists, _ = nn.kneighbors(X_syn)
    dcr_mean, dcr_min = float(np.mean(dists)), float(np.min(dists))

    exact_dupes = len(pd.merge(real_spam.round(4), syn_spam.round(4), how="inner"))

    summary = {
        "Mean_KS_Complement": round(float(np.mean(ks_scores)), 4),
        "Mean_TVD_Complement": round(float(np.mean(tvd_scores)), 4),
        "Correlation_Similarity_Meta": round(float(corr_sim), 4),
        "LogisticDetection_C2ST": round(float(det_score), 4),
        "DCR_Mean": round(dcr_mean, 4),
        "DCR_Min": round(dcr_min, 4),
        "Exact_Duplicates": int(exact_dupes),
    }

    pd.DataFrame([summary]).to_csv(RESULTS_DIR / "ctgan_metrics.csv", index=False)

    print("=== HASIL EVALUASI KUALITAS CTGAN ===")
    for k, v in summary.items():
        print(f"  {k:30s}: {v}")
    print("\nWasserstein Distance (Numeric Metadata):")
    for k, v in w_meta.items():
        print(f"  - {k:20s}: {v:.4f}")


if __name__ == "__main__":
    main()