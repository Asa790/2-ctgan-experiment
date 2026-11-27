import pandas as pd
import matplotlib.pyplot as plt
from src.config import RESULTS_DIR


def main():
    df = pd.read_csv(RESULTS_DIR / "final_multiseed_comparison.csv")

    # Pisahkan CTGAN (0% sampai 67%) agar skala kurva jelas, dan ambil baris SMOTE 30%
    ctgan_df = df[df["Scenario"].str.startswith("CTGAN")].copy()
    ctgan_df["Prop"] = ctgan_df["Scenario"].str.extract(r"(\d+)").astype(int)
    ctgan_plot = ctgan_df[ctgan_df["Prop"] <= 67]

    smote_row = df[df["Scenario"] == "SMOTE 30%"].iloc[0]

    plt.figure(figsize=(9, 5.5), dpi=150)

    # Plot F1-Score & Recall CTGAN dengan error bar (Std Dev)
    plt.errorbar(
        ctgan_plot["Prop"], ctgan_plot["F1_Mean"], yerr=ctgan_plot["F1_Std"],
        marker="o", linewidth=2, capsize=4, label="CTGAN F1-Score (Mean ± Std)", color="#1f77b4"
    )
    plt.errorbar(
        ctgan_plot["Prop"], ctgan_plot["Recall_Mean"], yerr=ctgan_plot["Recall_Std"],
        marker="s", linewidth=2, capsize=4, label="CTGAN Recall (Mean ± Std)", color="#d62728"
    )
    plt.plot(
        ctgan_plot["Prop"], ctgan_plot["Precision_Mean"],
        marker="^", linestyle="--", linewidth=1.5, label="CTGAN Precision", color="#2ca02c"
    )

    # Titik pembanding SMOTE 30%
    plt.scatter(
        [30], [smote_row["F1_Mean"]], color="purple", s=90, zorder=5,
        marker="D", label=f"SMOTE 30% F1 ({smote_row['F1_Mean']:.4f})"
    )

    # Highlight sweet spot
    best_idx = ctgan_plot["F1_Mean"].idxmax()
    best_prop = ctgan_plot.loc[best_idx, "Prop"]
    best_f1 = ctgan_plot.loc[best_idx, "F1_Mean"]
    plt.axvline(x=best_prop, color="gray", linestyle=":", alpha=0.7)
    plt.annotate(
        f"Optimal: {best_prop}%\n(F1={best_f1:.4f})",
        xy=(best_prop, best_f1), xytext=(best_prop + 4, best_f1 + 0.004),
        arrowprops=dict(arrowstyle="->", color="black"), fontsize=9, fontweight="bold"
    )

    plt.title("Impact of CTGAN Synthetic Data Proportion on CatBoost Performance (5-Seed Avg)", fontsize=11, fontweight="bold")
    plt.xlabel("Synthetic SPAM Proportion in Training Set (%)", fontsize=10)
    plt.ylabel("Score (Test Set)", fontsize=10)
    plt.xticks(ctgan_plot["Prop"])
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(loc="lower right", fontsize=9)
    plt.tight_layout()

    out_path = RESULTS_DIR / "proportion_curve.png"
    plt.savefig(out_path)
    print(f"Grafik disimpan ke {out_path}")


if __name__ == "__main__":
    main()