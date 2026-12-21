"""
Introduction to Machine Learning and Practice (115-1 Term Project)
細胞核特徵分組對乳癌良惡性分類效能之影響：以 UCI WDBC 資料集為例

可重現實驗腳本：
- 資料集：UCI Breast Cancer Wisconsin (Diagnostic) (569 筆：良性 357、惡性 212；30 特徵)
- 正類定義：1 = Malignant (惡性), 0 = Benign (良性)
- 4 特徵組：Mean (10), SE (10), Worst (10), All (30)
- 3 模型：Logistic Regression (LR), Decision Tree (DT), Random Forest (RF)
- 驗證設計：Stratified 80/20 Split -> Training 內 Stratified 5-Fold CV -> Refit on all Training -> Test 評估
- 額外檢驗：10-Seed Split 敏感度分析、LR 係數與 RF 特徵重要性分析
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    accuracy_score,
)

# ---------------------------------------------------------------------------
# 全域設定
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

PRIMARY_SEED = 42
SENSITIVITY_SEEDS = [42, 0, 1, 2, 3, 7, 11, 21, 99, 2026]

# 中文字型與視覺樣式設定
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300

GROUP_ORDER = ["Mean", "SE", "Worst", "All"]
MODEL_ORDER = ["LR", "DT", "RF"]
MODEL_FULL_NAMES = {
    "LR": "Logistic Regression (LR)",
    "DT": "Decision Tree (DT)",
    "RF": "Random Forest (RF)",
}
GROUP_COLORS = {
    "Mean": "#2E86AB",   # 青藍
    "SE": "#E69F00",     # 琥珀橘
    "Worst": "#D64541",  # 珊瑚紅
    "All": "#1E3A6D",    # 深藍 (簡報主色)
}


def load_wdbc():
    """載入 UCI WDBC 資料集，並將惡性 (Malignant) 設為正類 1、良性 (Benign) 設為 0。"""
    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data.copy()
    # sklearn 預設 0=malignant, 1=benign -> 反轉為 1=malignant, 0=benign
    y = (dataset.target == 0).astype(int)
    assert len(X) == 569 and X.shape[1] == 30
    assert int(y.sum()) == 212 and int((y == 0).sum()) == 357

    cols = list(X.columns)
    feature_groups = {
        "Mean": cols[0:10],
        "SE": cols[10:20],
        "Worst": cols[20:30],
        "All": cols[0:30],
    }
    return X, y, feature_groups


def build_model(model_key: str, seed: int = PRIMARY_SEED):
    """建立固定超參數之基準模型（LR 內含 StandardScaler 防止資料洩漏）。"""
    if model_key == "LR":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=seed)),
        ])
    elif model_key == "DT":
        return DecisionTreeClassifier(random_state=seed)
    elif model_key == "RF":
        return RandomForestClassifier(n_estimators=200, random_state=seed)
    else:
        raise ValueError(f"Unknown model key: {model_key}")


def compute_metrics(y_true, y_pred, y_prob):
    """計算二元分類評估指標（正類=1 惡性，負類=0 良性）。"""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    auc = roc_auc_score(y_true, y_prob)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    accuracy = accuracy_score(y_true, y_pred)
    return {
        "roc_auc": float(auc),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "accuracy": float(accuracy),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def run_primary_experiment(X, y, feature_groups):
    """執行主實驗：80/20 Stratified Split + Training 內 5-Fold CV + Refit 後 Test 評估。"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=PRIMARY_SEED
    )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=PRIMARY_SEED)
    records = []
    roc_data = {}       # (model_key, group_name) -> (fpr, tpr, auc)
    cm_data = {}        # (model_key, group_name) -> np.array([[tn, fp], [fn, tp]])
    fitted_all_models = {}

    for m_key in MODEL_ORDER:
        for g_name in GROUP_ORDER:
            cols = feature_groups[g_name]
            X_tr_g = X_train[cols]
            X_te_g = X_test[cols]

            # 1. Stratified 5-Fold CV within training set
            fold_aucs, fold_sens, fold_specs, fold_accs, fold_fns = [], [], [], [], []
            for tr_idx, val_idx in skf.split(X_tr_g, y_train):
                clf_cv = build_model(m_key, seed=PRIMARY_SEED)
                clf_cv.fit(X_tr_g.iloc[tr_idx], y_train.iloc[tr_idx])
                y_val_prob = clf_cv.predict_proba(X_tr_g.iloc[val_idx])[:, 1]
                y_val_pred = clf_cv.predict(X_tr_g.iloc[val_idx])
                m_cv = compute_metrics(y_train.iloc[val_idx], y_val_pred, y_val_prob)
                fold_aucs.append(m_cv["roc_auc"])
                fold_sens.append(m_cv["sensitivity"])
                fold_specs.append(m_cv["specificity"])
                fold_accs.append(m_cv["accuracy"])
                fold_fns.append(m_cv["fn"])

            # 2. Refit on all training data & evaluate test set
            clf_full = build_model(m_key, seed=PRIMARY_SEED)
            clf_full.fit(X_tr_g, y_train)
            y_te_prob = clf_full.predict_proba(X_te_g)[:, 1]
            y_te_pred = clf_full.predict(X_te_g)
            m_te = compute_metrics(y_test, y_te_pred, y_te_prob)

            fpr, tpr, _ = roc_curve(y_test, y_te_prob)
            roc_data[(m_key, g_name)] = (fpr, tpr, m_te["roc_auc"])
            cm_data[(m_key, g_name)] = np.array([[m_te["tn"], m_te["fp"]], [m_te["fn"], m_te["tp"]]])

            if g_name == "All":
                fitted_all_models[m_key] = clf_full

            records.append({
                "Model": m_key,
                "Feature_Group": g_name,
                "Num_Features": len(cols),
                "CV_AUC_Mean": np.mean(fold_aucs),
                "CV_AUC_SD": np.std(fold_aucs, ddof=1),
                "CV_Sens_Mean": np.mean(fold_sens),
                "CV_Sens_SD": np.std(fold_sens, ddof=1),
                "CV_Spec_Mean": np.mean(fold_specs),
                "CV_Spec_SD": np.std(fold_specs, ddof=1),
                "CV_Acc_Mean": np.mean(fold_accs),
                "CV_Acc_SD": np.std(fold_accs, ddof=1),
                "CV_FN_Total": int(np.sum(fold_fns)),
                "Test_AUC": m_te["roc_auc"],
                "Test_Sens": m_te["sensitivity"],
                "Test_Spec": m_te["specificity"],
                "Test_Acc": m_te["accuracy"],
                "Test_TN": m_te["tn"],
                "Test_FP": m_te["fp"],
                "Test_FN": m_te["fn"],
                "Test_TP": m_te["tp"],
            })

    df = pd.DataFrame(records)

    # 計算相對於各模型 All 基準組之差值 (Delta)
    ref_map = df[df["Feature_Group"] == "All"].set_index("Model")
    df["Delta_CV_AUC"] = df.apply(lambda r: r["CV_AUC_Mean"] - ref_map.loc[r["Model"], "CV_AUC_Mean"], axis=1)
    df["Delta_Test_AUC"] = df.apply(lambda r: r["Test_AUC"] - ref_map.loc[r["Model"], "Test_AUC"], axis=1)
    df["Delta_Test_Sens"] = df.apply(lambda r: r["Test_Sens"] - ref_map.loc[r["Model"], "Test_Sens"], axis=1)
    df["Delta_Test_Acc"] = df.apply(lambda r: r["Test_Acc"] - ref_map.loc[r["Model"], "Test_Acc"], axis=1)
    df["Delta_Test_FN"] = df.apply(lambda r: r["Test_FN"] - ref_map.loc[r["Model"], "Test_FN"], axis=1)

    split_info = {
        "total_n": int(len(y)),
        "total_malignant": int(y.sum()),
        "total_benign": int((y == 0).sum()),
        "train_n": int(len(y_train)),
        "train_malignant": int(y_train.sum()),
        "train_benign": int((y_train == 0).sum()),
        "test_n": int(len(y_test)),
        "test_malignant": int(y_test.sum()),
        "test_benign": int((y_test == 0).sum()),
    }
    return df, roc_data, cm_data, fitted_all_models, split_info


def run_seed_sensitivity(X, y, feature_groups):
    """以 10 組不同隨機種子重複 80/20 Stratified Split，檢驗結論穩健性。"""
    rows = []
    for seed in SENSITIVITY_SEEDS:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.20, stratify=y, random_state=seed
        )
        for m_key in MODEL_ORDER:
            for g_name in GROUP_ORDER:
                cols = feature_groups[g_name]
                clf = build_model(m_key, seed=seed)
                clf.fit(X_tr[cols], y_tr)
                y_prob = clf.predict_proba(X_te[cols])[:, 1]
                y_pred = clf.predict(X_te[cols])
                m = compute_metrics(y_te, y_pred, y_prob)
                rows.append({
                    "Seed": seed,
                    "Model": m_key,
                    "Feature_Group": g_name,
                    "Test_AUC": m["roc_auc"],
                    "Test_Sens": m["sensitivity"],
                    "Test_Spec": m["specificity"],
                    "Test_Acc": m["accuracy"],
                    "Test_FN": m["fn"],
                })
    df_sens = pd.DataFrame(rows)
    df_sens_summary = (
        df_sens.groupby(["Model", "Feature_Group"], sort=False)
        .agg(
            AUC_Mean=("Test_AUC", "mean"),
            AUC_SD=("Test_AUC", "std"),
            Sens_Mean=("Test_Sens", "mean"),
            Sens_SD=("Test_Sens", "std"),
            Acc_Mean=("Test_Acc", "mean"),
            Acc_SD=("Test_Acc", "std"),
            FN_Mean=("Test_FN", "mean"),
            FN_Min=("Test_FN", "min"),
            FN_Max=("Test_FN", "max"),
        )
        .reset_index()
    )
    return df_sens, df_sens_summary


def extract_feature_importance(X, fitted_all_models):
    """抽取 All 組模型中 LR 標準化係數絕對值與 RF Gini Importance。"""
    cols = list(X.columns)

    def get_group(col_name: str) -> str:
        if col_name.startswith("mean "):
            return "Mean"
        elif col_name.endswith(" error"):
            return "SE"
        elif col_name.startswith("worst "):
            return "Worst"
        return "Other"

    lr_pipe = fitted_all_models["LR"]
    lr_coefs = np.abs(lr_pipe.named_steps["clf"].coef_[0])

    rf_clf = fitted_all_models["RF"]
    rf_imps = rf_clf.feature_importances_

    df_imp = pd.DataFrame({
        "Feature": cols,
        "Group": [get_group(c) for c in cols],
        "LR_AbsCoef": lr_coefs,
        "RF_Importance": rf_imps,
    })
    return df_imp


# ---------------------------------------------------------------------------
# 繪圖函式
# ---------------------------------------------------------------------------
def plot_roc_curves(roc_data):
    """圖 1：三種模型各自之 4 特徵組 ROC 曲線比較（Test set）。"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, m_key in zip(axes, MODEL_ORDER):
        for g_name in GROUP_ORDER:
            fpr, tpr, auc_val = roc_data[(m_key, g_name)]
            lw = 2.6 if g_name in ("Worst", "All") else 1.8
            ls = "--" if g_name == "All" else "-"
            ax.plot(
                fpr, tpr,
                color=GROUP_COLORS[g_name],
                lw=lw,
                linestyle=ls,
                label=f"{g_name} (AUC = {auc_val:.4f})",
            )
        ax.plot([0, 1], [0, 1], color="#AAAAAA", lw=1, linestyle=":")
        ax.set_title(MODEL_FULL_NAMES[m_key], fontsize=12.5, fontweight="bold", pad=10)
        ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=10.5)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.04)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=9.5, frameon=True, facecolor="white", framealpha=0.92)
    axes[0].set_ylabel("True Positive Rate (Sensitivity)", fontsize=10.5)
    fig.suptitle("Test Set ROC 曲線比較：各模型於 4 種細胞核特徵分組之表現", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_roc_curves.png", bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(cm_data):
    """圖 2：12 種組合 Test set 混淆矩陣（3×4 網格），紅框標註漏判惡性 FN。"""
    fig, axes = plt.subplots(3, 4, figsize=(14.5, 10.2))
    labels = ["Benign (0)", "Malignant (1)"]

    for r_idx, m_key in enumerate(MODEL_ORDER):
        for c_idx, g_name in enumerate(GROUP_ORDER):
            ax = axes[r_idx, c_idx]
            cm = cm_data[(m_key, g_name)]
            tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]

            ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0, vmax=75)
            for i in range(2):
                for j in range(2):
                    val = cm[i, j]
                    tag = [["TN", "FP"], ["FN", "TP"]][i][j]
                    text_color = "white" if val > 38 else "#1A1A1A"
                    if i == 1 and j == 0:  # FN 特別強調
                        text_color = "#B71C1C" if val <= 38 else "white"
                    ax.text(
                        j, i, f"{val}\n({tag})",
                        ha="center", va="center",
                        fontsize=10.5, fontweight="bold" if (i == 1 and j == 0) else "normal",
                        color=text_color,
                    )

            # 紅框標示 FN 儲存格
            rect = patches.Rectangle((-0.48, 0.52), 0.96, 0.96, linewidth=2.2, edgecolor="#D64541", facecolor="none")
            ax.add_patch(rect)

            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(labels if r_idx == 2 else ["", ""], fontsize=9)
            ax.set_yticklabels(labels if c_idx == 0 else ["", ""], fontsize=9)
            if r_idx == 0:
                ax.set_title(f"{g_name} ({10 if g_name != 'All' else 30} 特徵)", fontsize=11.5, fontweight="bold", pad=8)
            if c_idx == 0:
                ax.set_ylabel(f"{m_key}\nActual", fontsize=10.5, fontweight="bold")
            if r_idx == 2:
                ax.set_xlabel("Predicted", fontsize=9.5)

    fig.suptitle("Test Set 混淆矩陣總覽（12 種組合；紅框標註惡性漏判 FN 筆數，Test 惡性共 42 例）", fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(FIG_DIR / "fig2_confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)


def plot_cross_model_comparison(df):
    """圖 3：跨模型一致性比較（左：5-Fold CV 與 Test ROC-AUC；右：Test FN 漏判筆數）。"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    x = np.arange(len(MODEL_ORDER))
    width = 0.19

    # 左圖：Test ROC-AUC (實心) + CV ROC-AUC (散點誤差線)
    ax = axes[0]
    for idx, g_name in enumerate(GROUP_ORDER):
        sub = df[df["Feature_Group"] == g_name].set_index("Model").loc[MODEL_ORDER]
        offset = (idx - 1.5) * width
        bars = ax.bar(
            x + offset, sub["Test_AUC"], width=width,
            color=GROUP_COLORS[g_name], alpha=0.88, label=f"{g_name} (Test)"
        )
        ax.errorbar(
            x + offset, sub["CV_AUC_Mean"], yerr=sub["CV_AUC_SD"],
            fmt="o", color="#111111", markersize=4.5, capsize=3, lw=1.2,
            label="5-Fold CV (Mean ± SD)" if idx == 0 else None,
        )
        for bar, val, cv_m, cv_sd in zip(bars, sub["Test_AUC"], sub["CV_AUC_Mean"], sub["CV_AUC_SD"]):
            # 避免文字壓到 CV 誤差線上端
            y_pos = max(val, cv_m + cv_sd) + 0.006 if abs(val - cv_m) < cv_sd + 0.015 else val + 0.005
            ax.text(
                bar.get_x() + bar.get_width() / 2, y_pos,
                f"{val:.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold"
            )
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_FULL_NAMES[m] for m in MODEL_ORDER], fontsize=10)
    ax.set_ylabel("ROC-AUC", fontsize=11)
    ax.set_ylim(0.75, 1.045)
    ax.set_title("(A) ROC-AUC 比較（柱狀為 Test，黑點為 5-Fold CV）", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower left", fontsize=8.8, ncol=2, frameon=True)

    # 右圖：Test 惡性漏判 FN 筆數
    ax2 = axes[1]
    for idx, g_name in enumerate(GROUP_ORDER):
        sub = df[df["Feature_Group"] == g_name].set_index("Model").loc[MODEL_ORDER]
        offset = (idx - 1.5) * width
        bars = ax2.bar(
            x + offset, sub["Test_FN"], width=width,
            color=GROUP_COLORS[g_name], alpha=0.90, label=g_name
        )
        for bar, val in zip(bars, sub["Test_FN"]):
            ax2.text(
                bar.get_x() + bar.get_width() / 2, val + 0.15,
                f"{int(val)}", ha="center", va="bottom", fontsize=9.5, fontweight="bold"
            )
    ax2.set_xticks(x)
    ax2.set_xticklabels([MODEL_FULL_NAMES[m] for m in MODEL_ORDER], fontsize=10)
    ax2.set_ylabel("漏判惡性個案數 (False Negatives, FN)", fontsize=11)
    ax2.set_ylim(0, max(df["Test_FN"].max() + 2, 10))
    ax2.set_title("(B) Test Set 惡性漏判筆數比較（越低越安全；共 42 例惡性）", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=9.5, frameon=True)

    fig.suptitle("跨模型一致性檢驗：特徵分組於三種分類器之效能與安全性", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_cross_model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(df_imp):
    """圖 4：All 組特徵重要性前 10 名（LR |係數| vs. RF Gini Importance），依特徵組著色。"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))

    top_lr = df_imp.sort_values("LR_AbsCoef", ascending=False).head(10).iloc[::-1]
    axes[0].barh(
        top_lr["Feature"], top_lr["LR_AbsCoef"],
        color=[GROUP_COLORS[g] for g in top_lr["Group"]], alpha=0.9
    )
    axes[0].set_title("(A) Logistic Regression 標準化係數 |w| Top 10", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("|Standardized Coefficient|", fontsize=10.5)
    axes[0].grid(axis="x", alpha=0.25)

    top_rf = df_imp.sort_values("RF_Importance", ascending=False).head(10).iloc[::-1]
    axes[1].barh(
        top_rf["Feature"], top_rf["RF_Importance"],
        color=[GROUP_COLORS[g] for g in top_rf["Group"]], alpha=0.9
    )
    axes[1].set_title("(B) Random Forest Gini Importance Top 10", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Feature Importance", fontsize=10.5)
    axes[1].grid(axis="x", alpha=0.25)

    legend_handles = [
        patches.Patch(color=GROUP_COLORS[g], label=g) for g in ["Worst", "Mean", "SE"]
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=3, fontsize=10, frameon=True)
    fig.suptitle("All 特徵組（30 特徵）關鍵預測特徵分析：呼應文獻 Worst 特徵主導現象", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(FIG_DIR / "fig4_feature_importance.png", bbox_inches="tight")
    plt.close(fig)


def plot_seed_sensitivity(df_sens):
    """圖 5：10 組隨機種子重複切分之 Test ROC-AUC 分佈（穩健性檢驗）。"""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), sharey=True)
    for ax, m_key in zip(axes, MODEL_ORDER):
        sub_m = df_sens[df_sens["Model"] == m_key]
        data_by_group = [sub_m[sub_m["Feature_Group"] == g]["Test_AUC"].values for g in GROUP_ORDER]
        bp = ax.boxplot(
            data_by_group,
            tick_labels=GROUP_ORDER,
            patch_artist=True,
            widths=0.52,
            medianprops={"color": "#111111", "linewidth": 1.8},
        )
        for patch, g_name in zip(bp["boxes"], GROUP_ORDER):
            patch.set_facecolor(GROUP_COLORS[g_name])
            patch.set_alpha(0.75)
        # 疊加 10 個種子點
        for i, vals in enumerate(data_by_group, start=1):
            jitter = np.linspace(-0.12, 0.12, len(vals))
            ax.scatter(np.full_like(vals, i, dtype=float) + jitter, vals, color="#222222", s=16, alpha=0.7, zorder=3)
        ax.set_title(MODEL_FULL_NAMES[m_key], fontsize=11.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Test ROC-AUC (10 Random Splits)", fontsize=10.5)
    axes[0].set_ylim(0.78, 1.018)
    fig.suptitle("敏感度分析：10 組不同 80/20 分層切分下之 Test ROC-AUC 分佈", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig5_seed_sensitivity.png", bbox_inches="tight")
    plt.close(fig)


def main():
    X, y, feature_groups = load_wdbc()
    df_primary, roc_data, cm_data, fitted_all_models, split_info = run_primary_experiment(X, y, feature_groups)
    df_sens, df_sens_summary = run_seed_sensitivity(X, y, feature_groups)
    df_imp = extract_feature_importance(X, fitted_all_models)

    # 儲存數據檔案
    df_primary.to_csv(OUT_DIR / "results_summary.csv", index=False, encoding="utf-8-sig")
    df_sens.to_csv(OUT_DIR / "seed_sensitivity_raw.csv", index=False, encoding="utf-8-sig")
    df_sens_summary.to_csv(OUT_DIR / "seed_sensitivity_summary.csv", index=False, encoding="utf-8-sig")
    df_imp.to_csv(OUT_DIR / "feature_importance.csv", index=False, encoding="utf-8-sig")
    with open(OUT_DIR / "split_info.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, ensure_ascii=False, indent=2)

    # 產出圖表
    plot_roc_curves(roc_data)
    plot_confusion_matrices(cm_data)
    plot_cross_model_comparison(df_primary)
    plot_feature_importance(df_imp)
    plot_seed_sensitivity(df_sens)

    # 印出關鍵摘要
    print("=== Split Info ===")
    print(json.dumps(split_info, ensure_ascii=False))
    print("\n=== Primary Experiment Results (12 Configurations) ===")
    cols_show = [
        "Model", "Feature_Group", "CV_AUC_Mean", "CV_AUC_SD",
        "Test_AUC", "Delta_Test_AUC", "Test_Sens", "Test_Spec", "Test_Acc", "Test_FN", "Delta_Test_FN"
    ]
    print(df_primary[cols_show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n=== 10-Seed Sensitivity Summary ===")
    print(df_sens_summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n=== Top 5 Features (RF Importance) ===")
    print(df_imp.sort_values("RF_Importance", ascending=False).head(5)[["Feature", "Group", "RF_Importance"]].to_string(index=False))

    print("\n=== Top 5 Features (LR |Coef|) ===")
    print(df_imp.sort_values("LR_AbsCoef", ascending=False).head(5)[["Feature", "Group", "LR_AbsCoef"]].to_string(index=False))


if __name__ == "__main__":
    main()
