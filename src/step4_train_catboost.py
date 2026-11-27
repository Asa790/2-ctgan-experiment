import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from src.config import TRAIN_PATH, VAL_PATH, TEST_PATH, SYN_SPAM_PATH, RESULTS_DIR, PROPORTIONS, SEEDS


def eval_catboost(X_train, y_train, X_val, y_val, X_test, y_test, seed):
    model = CatBoostClassifier(
        iterations=1000,
        learning_rate=0.05,
        depth=6,
        eval_metric="F1",
        random_seed=seed,
        verbose=0,
    )
    model.fit(
        X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=50, verbose=False
    )
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    return {
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1_Score": f1_score(y_test, y_pred),
        "ROC_AUC": roc_auc_score(y_test, y_prob),
        "FN": fn,
        "FP": fp,
    }


def summarize_runs(label, n_r, n_s, run_metrics):
    df_m = pd.DataFrame(run_metrics)
    return {
        "Scenario": label,
        "Real_SPAM": n_r,
        "Syn_SPAM": n_s,
        "Precision_Mean": round(df_m["Precision"].mean(), 4),
        "Precision_Std": round(df_m["Precision"].std(), 4),
        "Recall_Mean": round(df_m["Recall"].mean(), 4),
        "Recall_Std": round(df_m["Recall"].std(), 4),
        "F1_Mean": round(df_m["F1_Score"].mean(), 4),
        "F1_Std": round(df_m["F1_Score"].std(), 4),
        "ROC_AUC_Mean": round(df_m["ROC_AUC"].mean(), 4),
        "Avg_FN": round(df_m["FN"].mean(), 1),
        "Avg_FP": round(df_m["FP"].mean(), 1),
    }


def main():
    train_df = pd.read_parquet(TRAIN_PATH)
    val_df = pd.read_parquet(VAL_PATH)
    test_df = pd.read_parquet(TEST_PATH)
    syn_spam = pd.read_parquet(SYN_SPAM_PATH)

    feature_cols = [c for c in train_df.columns if c != "label"]
    train_ham = train_df[train_df["label"] == 0]
    train_spam_real = train_df[train_df["label"] == 1]

    X_val, y_val = val_df[feature_cols], val_df["label"]
    X_test, y_test = test_df[feature_cols], test_df["label"]

    n_real_spam = len(train_spam_real)
    results = []

    # 1. Looping semua proporsi CTGAN dengan 5 seeds
    for p in PROPORTIONS:
        pct = int(round(p * 100))
        run_metrics = []

        for seed in SEEDS:
            if p == 0.0:
                spam_mix = train_spam_real
                n_r, n_s = n_real_spam, 0
            elif p == 1.0:
                n_s = min(n_real_spam, len(syn_spam))
                spam_mix = syn_spam.sample(n=n_s, random_state=seed)
                n_r = 0
            else:
                n_s = int(round((p / (1.0 - p)) * n_real_spam))
                syn_sample = syn_spam.sample(n=n_s, random_state=seed)
                spam_mix = pd.concat([train_spam_real, syn_sample], ignore_index=True)
                n_r = n_real_spam

            train_mix = pd.concat([train_ham, spam_mix], ignore_index=True).sample(
                frac=1, random_state=seed
            )
            m = eval_catboost(
                train_mix[feature_cols], train_mix["label"], X_val, y_val, X_test, y_test, seed
            )
            run_metrics.append(m)

        row = summarize_runs(f"CTGAN {pct}%", n_r, n_s, run_metrics)
        results.append(row)
        print(f"Selesai {row['Scenario']:10s} -> F1: {row['F1_Mean']} ± {row['F1_Std']} | Recall: {row['Recall_Mean']}")

    # 2. Pembanding SMOTE pada proporsi 30% (jumlah SPAM total = n_real_spam + 435)
    n_s_30 = int(round((0.30 / 0.70) * n_real_spam))
    target_spam_30 = n_real_spam + n_s_30
    smote_metrics = []

    for seed in SEEDS:
        smote = SMOTE(sampling_strategy={1: target_spam_30}, random_state=seed)
        X_res, y_res = smote.fit_resample(train_df[feature_cols], train_df["label"])
        m = eval_catboost(X_res, y_res, X_val, y_val, X_test, y_test, seed)
        smote_metrics.append(m)

    smote_row = summarize_runs("SMOTE 30%", n_real_spam, n_s_30, smote_metrics)
    results.append(smote_row)
    print(f"Selesai {smote_row['Scenario']:10s} -> F1: {smote_row['F1_Mean']} ± {smote_row['F1_Std']} | Recall: {smote_row['Recall_Mean']}")

    res_df = pd.DataFrame(results)
    res_df.to_csv(RESULTS_DIR / "final_multiseed_comparison.csv", index=False)
    print("\n=== TABEL FINAL MULTI-SEED (781 FITUR) ===")
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()