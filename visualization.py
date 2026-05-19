"""
dashboard/visualization.py
All charts for the final dashboard (saved as PNG files).
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

PALETTE = {
    "NORMAL":     "#2196F3",
    "DDoS":       "#F44336",
    "PortScan":   "#FF9800",
    "BruteForce": "#9C27B0",
    "WebAttack":  "#4CAF50",
}
MODEL_COLORS = ["#1976D2", "#388E3C", "#F57C00", "#7B1FA2"]


# ── Chart 1 : EDA Dashboard ──────────────────────────────────────
def plot_eda(df, label_col="Label", feature_cols=None, save_path="eda_dashboard.png"):
    if feature_cols is None:
        feature_cols = ["Flow_Bytes_s", "Total_Fwd_Packets",
                        "SYN_Flag_Count", "Flow_Duration"]

    fig = plt.figure(figsize=(16, 10))
    fig.suptitle("Exploratory Data Analysis – Network Traffic Logs",
                 fontsize=16, fontweight="bold", y=1.01)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # 1. Bar — traffic distribution
    ax0 = fig.add_subplot(gs[0, 0])
    counts = df[label_col].value_counts()
    bars = ax0.bar(counts.index, counts.values,
                   color=[PALETTE.get(l, "#90A4AE") for l in counts.index],
                   edgecolor="white", linewidth=1.2)
    ax0.set_title("Traffic Type Distribution", fontweight="bold")
    ax0.set_ylabel("Count")
    ax0.tick_params(axis="x", rotation=30)
    for b in bars:
        ax0.text(b.get_x() + b.get_width()/2, b.get_height() + 20,
                 f"{int(b.get_height())}", ha="center", fontsize=9)

    # 2-4. Box plots per feature
    for i, feat in enumerate(feature_cols[:3]):
        ax = fig.add_subplot(gs[0, i] if i == 0 else gs[0 if i < 3 else 1, i % 3])
        if i == 0:
            ax = fig.add_subplot(gs[0, 1])
        elif i == 1:
            ax = fig.add_subplot(gs[0, 2])
        elif i == 2:
            ax = fig.add_subplot(gs[1, 0])

        data_by_label = [df[df[label_col] == lbl][feat].values
                         for lbl in counts.index]
        bp = ax.boxplot(data_by_label, patch_artist=True, notch=False,
                        medianprops=dict(color="white", linewidth=2))
        for patch, lbl in zip(bp["boxes"], counts.index):
            patch.set_facecolor(PALETTE.get(lbl, "#90A4AE"))
            patch.set_alpha(0.8)
        ax.set_xticklabels(counts.index, rotation=30, fontsize=8)
        ax.set_title(feat.replace("_", " "), fontweight="bold")

    # 5. Correlation heatmap
    ax_heat = fig.add_subplot(gs[1, 1:])
    num_features = ["Flow_Bytes_s", "Total_Fwd_Packets", "SYN_Flag_Count",
                    "Flow_Duration", "Flow_Packets_s", "RST_Flag_Count"]
    corr = df[num_features].corr()
    sns.heatmap(corr, ax=ax_heat, cmap="coolwarm", annot=True, fmt=".2f",
                linewidths=0.5, annot_kws={"size": 8}, vmin=-1, vmax=1)
    ax_heat.set_title("Feature Correlation Matrix", fontweight="bold")
    ax_heat.tick_params(axis="x", rotation=45, labelsize=8)
    ax_heat.tick_params(axis="y", rotation=0, labelsize=8)

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   ✓ EDA dashboard saved → {save_path}")


# ── Chart 2 : Confusion Matrices (2×2 grid) ─────────────────────
def plot_confusion_matrices(results, label_names, save_path="confusion_matrices.png"):
    n = len(results)
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle("Confusion Matrices – All Models", fontsize=15, fontweight="bold")
    axes_flat = axes.flatten()

    for idx, res in enumerate(results):
        ax = axes_flat[idx]
        cm = res["cm"]
        # Normalise for colour, keep raw for annotation
        cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)

        ln = label_names if cm.shape[0] == len(label_names) else ["Normal", "Anomaly"]
        sns.heatmap(cm_norm, ax=ax, cmap="Blues", annot=cm, fmt="d",
                    xticklabels=ln, yticklabels=ln,
                    linewidths=0.5, linecolor="white",
                    annot_kws={"size": 9})
        ax.set_title(f"{res['model']}  (Acc: {res['accuracy']*100:.1f}%)",
                     fontweight="bold", fontsize=11)
        ax.set_ylabel("Actual", fontsize=10)
        ax.set_xlabel("Predicted", fontsize=10)
        ax.tick_params(axis="x", rotation=30, labelsize=8)
        ax.tick_params(axis="y", rotation=0, labelsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   ✓ Confusion matrices saved → {save_path}")


# ── Chart 3 : Model Comparison Bar Chart ────────────────────────
def plot_model_comparison(results, save_path="model_comparison.png"):
    models  = [r["model"] for r in results]
    metrics = ["accuracy", "precision", "recall", "f1"]
    labels  = ["Accuracy", "Precision", "Recall", "F1-Score"]

    x = np.arange(len(models))
    width = 0.2

    fig, ax = plt.subplots(figsize=(13, 6))
    for i, (metric, label) in enumerate(zip(metrics, labels)):
        vals = [r[metric] * 100 for r in results]
        bars = ax.bar(x + i * width, vals, width,
                      label=label, color=MODEL_COLORS[i],
                      edgecolor="white", linewidth=0.8, alpha=0.88)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.3,
                    f"{v:.1f}%", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_ylim(60, 105)
    ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   ✓ Model comparison saved → {save_path}")


# ── Chart 4 : Feature Importance (RF) ───────────────────────────
def plot_feature_importance(rf_model, feature_names, save_path="feature_importance.png"):
    imp  = rf_model.feature_importances_
    idx  = np.argsort(imp)
    cols = np.array(feature_names)[idx]
    vals = imp[idx]

    fig, ax = plt.subplots(figsize=(10, 7))
    bar_colors = ["#F44336" if v > np.percentile(imp, 75) else
                  "#FF9800" if v > np.percentile(imp, 50) else "#90CAF9"
                  for v in vals]
    bars = ax.barh(cols, vals, color=bar_colors, edgecolor="white", linewidth=0.8)
    for bar, val in zip(bars, vals):
        ax.text(val + 0.001, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=9)

    ax.set_title("Feature Importance – Random Forest", fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance Score", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#F44336", label="High importance (top 25%)"),
        Patch(facecolor="#FF9800", label="Medium importance"),
        Patch(facecolor="#90CAF9", label="Lower importance"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   ✓ Feature importance saved → {save_path}")


# ── Chart 5 : Neural Network Training Loss ──────────────────────
def plot_nn_loss(losses, save_path="nn_training_loss.png"):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(losses, color="#7B1FA2", linewidth=2.5, label="Training Loss")
    ax.fill_between(range(len(losses)), losses, alpha=0.15, color="#7B1FA2")
    ax.set_title("Neural Network Training Loss", fontsize=14, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Cross-Entropy Loss", fontsize=12)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=11)

    # Annotate min loss
    min_loss = min(losses)
    min_ep   = losses.index(min_loss)
    ax.annotate(f"Min: {min_loss:.4f}", xy=(min_ep, min_loss),
                xytext=(min_ep + 3, min_loss + 0.05),
                arrowprops=dict(arrowstyle="->", color="#333"),
                fontsize=10, color="#333")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   ✓ NN training loss saved → {save_path}")
