# 細胞核特徵分組對乳癌良惡性分類效能之影響：以 UCI WDBC 資料集為例

**Introduction to Machine Learning and Practice — 115-1 Term Project**  
**組員**：范哲豪、賴瑞宗、徐柏安

---

## 專題簡介

承接 Zhu et al. (2025, *Scientific Reports*, Vol. 15, 13015) 於 UCI Breast Cancer Wisconsin (Diagnostic) (WDBC) 資料集中發現 SHAP 影響力前三名皆屬 `Worst` 特徵的現象，本專題系統性評估 4 種細胞核特徵分組（`Mean` 10、`SE` 10、`Worst` 10、`All` 30）於 3 種分類器（Logistic Regression、Decision Tree、Random Forest）共 12 種組合之良惡性分類效能與惡性漏判風險（FN）。

### 研究問題
1. **RQ1**：單獨使用 `Worst` 特徵組（10 項特徵）保留了多少分類資訊？
2. **RQ2**：單一 10 特徵組與完整 30 特徵組（`All`）相比表現如何？結論是否跨三種模型一致？

---

## 核心實驗結果（Stratified 80/20 Split，Test 惡性共 42 例）

| 模型 | 特徵組 | 5-Fold CV AUC | Test AUC | ΔAUC (vs All) | Test Sens. | Test Spec. | Test Acc. | Test FN |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LR** | Mean (10) | 0.9852 ± 0.0065 | 0.9841 | -0.0119 | 92.86% | 93.06% | 92.98% | 3 |
| **LR** | SE (10) | 0.9356 ± 0.0299 | 0.9656 | -0.0304 | 73.81% | 97.22% | 88.60% | 11 |
| **LR** | **Worst (10)** | **0.9913 ± 0.0094** | **0.9970** | **+0.0010** | **97.62%** | **100.00%** | **99.12%** | **1** |
| **LR** | All (30) | 0.9958 ± 0.0052 | 0.9960 | Ref | 92.86% | 98.61% | 96.49% | 3 |
| **DT** | Mean (10) | 0.9255 ± 0.0210 | 0.8819 | -0.0427 | 83.33% | 93.06% | 89.47% | 7 |
| **DT** | SE (10) | 0.8122 ± 0.0470 | 0.8750 | -0.0496 | 83.33% | 91.67% | 88.60% | 7 |
| **DT** | Worst (10) | 0.9132 ± 0.0377 | 0.9028 | -0.0218 | 83.33% | 97.22% | 92.11% | 7 |
| **DT** | All (30) | 0.9172 ± 0.0420 | 0.9246 | Ref | 90.48% | 94.44% | 92.98% | 4 |
| **RF** | Mean (10) | 0.9842 ± 0.0084 | 0.9858 | -0.0084 | 90.48% | 95.83% | 93.86% | 4 |
| **RF** | SE (10) | 0.9383 ± 0.0210 | 0.9630 | -0.0312 | 85.71% | 97.22% | 92.98% | 6 |
| **RF** | **Worst (10)** | **0.9833 ± 0.0108** | **0.9969** | **+0.0026** | **92.86%** | **100.00%** | **97.37%** | **3** |
| **RF** | All (30) | 0.9889 ± 0.0078 | 0.9942 | Ref | 90.48% | 100.00% | 96.49% | 4 |

- **跨模型一致排序**：`All ≈ Worst > Mean >> SE`（亦通過 10 組隨機種子敏感度分析驗證）。

---

## 專案檔案結構

- `experiment.py`：可重現實驗腳本（主實驗、10-Seed 敏感度分析、特徵重要性與 5 張 300 DPI 圖表）
- `build_report_pdf.py`：自動讀取實驗數據與圖表並編譯書面報告 PDF
- `build_presentation_pptx.py`：自動產出 14 頁期末簡報 PPTX
- `ML_115-1_Term_Project_Report.pdf`：期末書面報告（PDF）
- `ML_115-1_Term_Project_Final.pptx`：期末發表簡報（PPTX）
- `outputs/`：實驗數據（`.csv`、`.json`）與高解析度圖表（`outputs/figures/`）

## 重現方式

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install numpy pandas scikit-learn matplotlib seaborn pillow python-pptx
python experiment.py
python build_report_pdf.py
python build_presentation_pptx.py
```
