"""
產出期末書面報告 PDF：
讀取 outputs/ 內實驗數據與高解析度圖表 -> 產生排版精美的 HTML -> 透過 Edge Headless 轉出 A4 PDF。
"""

from pathlib import Path
import base64
import json
import subprocess
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
HTML_PATH = OUT_DIR / "report_source.html"
PDF_PATH = BASE_DIR / "ML_115-1_Term_Project_Report.pdf"


def img_to_data_uri(img_path: Path) -> str:
    data = img_path.read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:image/png;base64,{b64}"


def fmt_delta(val: float, is_int: bool = False) -> str:
    if is_int:
        v = int(round(val))
        if v == 0:
            return "0 (Ref)" if False else "0"
        return f"+{v}" if v > 0 else f"{v}"
    if abs(val) < 1e-9:
        return "0.0000"
    return f"+{val:.4f}" if val > 0 else f"{val:.4f}"


def build_primary_table_html(df: pd.DataFrame) -> str:
    rows_html = []
    model_names = {"LR": "Logistic Regression", "DT": "Decision Tree", "RF": "Random Forest"}
    for m_key in ["LR", "DT", "RF"]:
        sub = df[df["Model"] == m_key]
        for idx, (_, r) in enumerate(sub.iterrows()):
            is_ref = r["Feature_Group"] == "All"
            is_worst = r["Feature_Group"] == "Worst"
            tr_cls = ' class="row-worst"' if is_worst else (' class="row-ref"' if is_ref else "")
            m_cell = f'<td rowspan="4" class="model-cell">{model_names[m_key]}<br><span class="sub-tag">({m_key})</span></td>' if idx == 0 else ""
            d_auc = "Ref" if is_ref else fmt_delta(r["Delta_Test_AUC"])
            d_fn = "Ref" if is_ref else fmt_delta(r["Delta_Test_FN"], is_int=True)
            fn_cls = ' class="fn-high"' if r["Test_FN"] >= 6 else (' class="fn-low"' if r["Test_FN"] <= 2 else "")
            rows_html.append(f"""
            <tr{tr_cls}>
                {m_cell}
                <td><strong>{r['Feature_Group']}</strong> ({int(r['Num_Features'])})</td>
                <td>{r['CV_AUC_Mean']:.4f} ± {r['CV_AUC_SD']:.4f}</td>
                <td><strong>{r['Test_AUC']:.4f}</strong></td>
                <td>{d_auc}</td>
                <td>{r['Test_Sens']*100:.2f}%</td>
                <td>{r['Test_Spec']*100:.2f}%</td>
                <td>{r['Test_Acc']*100:.2f}%</td>
                <td{fn_cls}><strong>{int(r['Test_FN'])}</strong> ({d_fn})</td>
            </tr>""")
    return "\n".join(rows_html)


def build_sensitivity_table_html(df_sens: pd.DataFrame) -> str:
    rows_html = []
    for m_key in ["LR", "DT", "RF"]:
        sub = df_sens[df_sens["Model"] == m_key]
        for idx, (_, r) in enumerate(sub.iterrows()):
            tr_cls = ' class="row-worst"' if r["Feature_Group"] == "Worst" else (' class="row-ref"' if r["Feature_Group"] == "All" else "")
            m_cell = f'<td rowspan="4" class="model-cell">{m_key}</td>' if idx == 0 else ""
            rows_html.append(f"""
            <tr{tr_cls}>
                {m_cell}
                <td><strong>{r['Feature_Group']}</strong></td>
                <td>{r['AUC_Mean']:.4f} ± {r['AUC_SD']:.4f}</td>
                <td>{r['Sens_Mean']*100:.2f}% ± {r['Sens_SD']*100:.2f}%</td>
                <td>{r['Acc_Mean']*100:.2f}% ± {r['Acc_SD']*100:.2f}%</td>
                <td>{r['FN_Mean']:.1f} ({int(r['FN_Min'])}–{int(r['FN_Max'])})</td>
            </tr>""")
    return "\n".join(rows_html)


def generate_html() -> str:
    df = pd.read_csv(OUT_DIR / "results_summary.csv")
    df_sens = pd.read_csv(OUT_DIR / "seed_sensitivity_summary.csv")
    split_info = json.loads((OUT_DIR / "split_info.json").read_text(encoding="utf-8"))

    fig1 = img_to_data_uri(FIG_DIR / "fig1_roc_curves.png")
    fig2 = img_to_data_uri(FIG_DIR / "fig2_confusion_matrices.png")
    fig3 = img_to_data_uri(FIG_DIR / "fig3_cross_model_comparison.png")
    fig4 = img_to_data_uri(FIG_DIR / "fig4_feature_importance.png")
    fig5 = img_to_data_uri(FIG_DIR / "fig5_seed_sensitivity.png")

    primary_rows = build_primary_table_html(df)
    sens_rows = build_sensitivity_table_html(df_sens)

    # 動態抓取關鍵指標供內文引用
    def get_row(model, group):
        return df[(df["Model"] == model) & (df["Feature_Group"] == group)].iloc[0]

    lr_w, lr_a, lr_s = get_row("LR", "Worst"), get_row("LR", "All"), get_row("LR", "SE")
    rf_w, rf_a = get_row("RF", "Worst"), get_row("RF", "All")
    dt_w, dt_a = get_row("DT", "Worst"), get_row("DT", "All")

    html = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8">
<title>細胞核特徵分組對乳癌良惡性分類效能之影響：以 UCI WDBC 資料集為例</title>
<style>
  @page {{
    size: A4;
    margin: 18mm 16mm 18mm 16mm;
  }}
  * {{
    box-sizing: border-box;
  }}
  body {{
    font-family: "Microsoft JhengHei", "PingFang TC", "Noto Sans TC", "Segoe UI", sans-serif;
    font-size: 9.8pt;
    line-height: 1.58;
    color: #1F2937;
    margin: 0;
    padding: 0;
  }}
  /* Cover Header */
  .report-header {{
    background: linear-gradient(135deg, #1E3A6D 0%, #274C8E 100%);
    color: #FFFFFF;
    padding: 22px 26px 20px 26px;
    border-radius: 8px;
    margin-bottom: 16px;
  }}
  .course-tag {{
    font-size: 9pt;
    letter-spacing: 0.8px;
    text-transform: uppercase;
    color: #F4B6B0;
    font-weight: 700;
    margin-bottom: 6px;
  }}
  .report-title {{
    font-size: 18.5pt;
    font-weight: 800;
    line-height: 1.3;
    margin: 0 0 6px 0;
  }}
  .report-subtitle {{
    font-size: 11.5pt;
    font-weight: 400;
    color: #E2E8F0;
    margin: 0 0 14px 0;
  }}
  .meta-bar {{
    display: flex;
    justify-content: space-between;
    border-top: 1px solid rgba(255,255,255,0.25);
    padding-top: 10px;
    font-size: 9pt;
    color: #F1F5F9;
  }}
  /* Abstract Box */
  .abstract-box {{
    background: #F8FAFC;
    border-left: 4px solid #1E3A6D;
    border-radius: 0 6px 6px 0;
    padding: 12px 16px;
    margin-bottom: 16px;
  }}
  .abstract-title {{
    font-weight: 800;
    color: #1E3A6D;
    font-size: 10.5pt;
    margin-bottom: 4px;
  }}
  .keywords {{
    margin-top: 8px;
    font-size: 8.8pt;
    color: #475569;
  }}
  /* KPI Strip */
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin: 12px 0 16px 0;
  }}
  .kpi-card {{
    background: #FFF6F5;
    border: 1px solid #F2D0CC;
    border-radius: 6px;
    padding: 10px 12px;
    text-align: center;
  }}
  .kpi-card.primary {{
    background: #EFF4FB;
    border-color: #C7D7EE;
  }}
  .kpi-val {{
    font-size: 15pt;
    font-weight: 800;
    color: #1E3A6D;
    line-height: 1.2;
  }}
  .kpi-card:not(.primary) .kpi-val {{
    color: #C0392B;
  }}
  .kpi-label {{
    font-size: 8.2pt;
    color: #475569;
    margin-top: 3px;
  }}
  /* Headings */
  h2 {{
    font-size: 12.8pt;
    font-weight: 800;
    color: #1E3A6D;
    border-bottom: 2px solid #1E3A6D;
    padding-bottom: 3px;
    margin: 18px 0 8px 0;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.5pt;
    font-weight: 700;
    color: #2C5282;
    margin: 12px 0 5px 0;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 8px 0;
    text-align: justify;
  }}
  ul, ol {{
    margin: 4px 0 10px 0;
    padding-left: 20px;
  }}
  li {{
    margin-bottom: 4px;
  }}
  /* Callout */
  .callout {{
    background: #FFF8F7;
    border: 1px solid #F1C4BF;
    border-left: 4px solid #D64541;
    border-radius: 4px;
    padding: 9px 13px;
    margin: 10px 0;
    font-size: 9.3pt;
  }}
  .callout strong {{
    color: #B71C1C;
  }}
  /* Tables */
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 10px 0 14px 0;
    font-size: 8.6pt;
    page-break-inside: avoid;
  }}
  thead th {{
    background: #1E3A6D;
    color: #FFFFFF;
    font-weight: 700;
    padding: 6.5px 6px;
    text-align: center;
    border: 1px solid #1E3A6D;
  }}
  tbody td {{
    padding: 5.5px 6px;
    border: 1px solid #CBD5E1;
    text-align: center;
  }}
  tbody td.left {{
    text-align: left;
  }}
  .model-cell {{
    background: #F8FAFC;
    font-weight: 700;
    color: #1E3A6D;
    vertical-align: middle;
  }}
  .sub-tag {{
    font-weight: 400;
    font-size: 8pt;
    color: #64748B;
  }}
  .row-worst {{
    background: #FFF4F3;
  }}
  .row-ref {{
    background: #F1F5FB;
  }}
  .fn-high {{
    color: #B71C1C;
    background: #FDECEA;
  }}
  .fn-low {{
    color: #1B5E20;
    background: #E8F5E9;
  }}
  /* Figures */
  .figure-block {{
    margin: 12px 0 14px 0;
    text-align: center;
    page-break-inside: avoid;
  }}
  .figure-block img {{
    max-width: 100%;
    height: auto;
    border: 1px solid #E2E8F0;
    border-radius: 4px;
    padding: 4px;
    background: #FFFFFF;
  }}
  .figure-caption {{
    font-size: 8.5pt;
    color: #475569;
    margin-top: 5px;
    text-align: left;
    line-height: 1.45;
  }}
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin: 8px 0;
  }}
  .card {{
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 6px;
    padding: 10px 13px;
  }}
  .card-title {{
    font-weight: 700;
    color: #1E3A6D;
    margin-bottom: 5px;
    font-size: 9.6pt;
  }}
  .page-break {{
    page-break-before: always;
  }}
  .ref-list {{
    font-size: 8.7pt;
    color: #334155;
    padding-left: 18px;
  }}
  .ref-list li {{
    margin-bottom: 5px;
  }}
</style>
</head>
<body>

<div class="report-header">
  <div class="course-tag">Introduction to Machine Learning and Practice · 115-1 Term Project Final Report</div>
  <h1 class="report-title">細胞核特徵分組對乳癌良惡性分類效能之影響</h1>
  <div class="report-subtitle">以 UCI Breast Cancer Wisconsin (Diagnostic) 資料集為例</div>
  <div class="meta-bar">
    <div><strong>組員：</strong>范哲豪、賴瑞宗、徐柏安</div>
    <div><strong>資料集：</strong>UCI WDBC (N = 569)</div>
    <div><strong>日期：</strong>2026 年 12 月</div>
  </div>
</div>

<div class="abstract-box">
  <div class="abstract-title">摘要（Abstract）</div>
  <p>乳癌為全球女性最常見的惡性腫瘤，早期準確判別良惡性對降低死亡率至關重要。近期文獻（Zhu et al., 2025）於 UCI WDBC 資料集結合 SHAP 特徵選擇與 LightGBM 達到 99% 準確率，並指出影響預測最大的前三項特徵皆屬 <code>Worst</code>（最大三值平均）特徵組。受此啟發，本研究系統性評估 WDBC 四種細胞核特徵分組（<code>Mean</code> 10 項、<code>SE</code> 10 項、<code>Worst</code> 10 項與 <code>All</code> 30 項）在三種代表性分類器——邏輯斯迴歸（LR）、決策樹（DT）與隨機森林（RF）——共 12 種組合下的良惡性判別效能，並以各模型內 <code>All</code> 組作為比較基準。</p>
  <p style="margin-bottom:0;">實驗採分層 80/20 切分（訓練集 455 筆、測試集 114 筆，惡性為正類）並於訓練集內執行 5 折分層交叉驗證，另以 10 組不同隨機種子進行切分敏感度檢驗。結果顯示，<strong>僅使用 10 項 <code>Worst</code> 特徵即可保留絕大部分分類資訊，於 LR 與 RF 測試集分別達成 ROC-AUC {lr_w['Test_AUC']:.4f}（漏判 FN = {int(lr_w['Test_FN'])}）與 {rf_w['Test_AUC']:.4f}（FN = {int(rf_w['Test_FN'])}），甚至微幅優於使用全部 30 項特徵的 <code>All</code> 組（LR AUC {lr_a['Test_AUC']:.4f}, FN = {int(lr_a['Test_FN'])}；RF AUC {rf_a['Test_AUC']:.4f}, FN = {int(rf_a['Test_FN'])}）</strong>。相反地，<code>SE</code> 組效能最差且漏判風險高（LR FN 高達 {int(lr_s['Test_FN'])} 例）。10 組隨機種子敏感度分析亦一致驗證 <code>All ≈ Worst &gt; Mean &gt;&gt; SE</code> 之跨模型規律，證實極端細胞核形態（Worst）為乳癌良惡性鑑別的核心資訊來源。</p>
  <div class="keywords"><strong>關鍵字：</strong>乳癌分類（Breast Cancer Classification）、UCI WDBC、細胞核特徵分組、Worst 特徵、ROC-AUC、偽陰性（False Negative）</div>
</div>

<div class="kpi-grid">
  <div class="kpi-card primary">
    <div class="kpi-val">12 組</div>
    <div class="kpi-label">4 特徵組 × 3 模型對照實驗</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-val">{lr_w['Test_AUC']:.4f}</div>
    <div class="kpi-label">LR + Worst (10 特徵) Test AUC</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-val">FN = {int(lr_w['Test_FN'])} / 42</div>
    <div class="kpi-label">LR + Worst 最低惡性漏判數</div>
  </div>
  <div class="kpi-card primary">
    <div class="kpi-val">−66.7%</div>
    <div class="kpi-label">Worst 相較 All 減少之特徵維度</div>
  </div>
</div>

<h2>1. 緒論與文獻回顧（Introduction &amp; Literature Review）</h2>
<h3>1.1 臨床背景與自動化輔助診斷需求</h3>
<p>乳癌是全球女性發生率最高且致死率居前的惡性腫瘤。由於早期病灶常無明顯症狀，臨床上仰賴細針抽吸細胞學（Fine Needle Aspirate, FNA）影像與病理醫師人工判讀。然而人工判讀不僅耗時，亦可能因主觀判讀差異產生偽陽性（增加不必要切片）或偽陰性（延誤治療時機）。因此，建構高準確度、低漏判風險且具備臨床可解釋性的自動化輔助診斷模型，一直是醫學機器學習的核心議題。</p>

<h3>1.2 參考文獻評析：Zhu et al. (2025, <em>Scientific Reports</em>)</h3>
<p>前人於 UCI WDBC 資料集上已普遍取得 97%–99% 的準確率（如 KNN 97.7%、FLN 98.37%、Soft Voting 99.42%），但 Zhu 等人（2025）指出既有研究仍存在三大研究缺口：（1）使用主成分分析（PCA）降維會造成原始特徵語意流失，難以臨床解讀；（2）資料不平衡處理（如 A-SMOTE）易在邊界外選錯樣本而引入雜訊；（3）黑箱模型缺乏決策依據，難以獲得醫師信任。</p>
<p>為解決上述問題，Zhu 等人提出整合 <strong>SHAP-RF-RFE 特徵選擇</strong>、<strong>Borderline-SMOTE1 邊界過採樣</strong>與<strong>粒子群最佳化（PSO）</strong>的 LightGBM 模型，比較 RF、SVM、LR、KNN 與 LightGBM 五種分類器。其最佳模型（LightGBM 使用 26 項特徵）於測試集達到 <strong>99% 準確率、AUC 0.987、100% 精確率與特異度、97.4% 召回率</strong>（十折交叉驗證準確率 98.08%）；而 KNN 僅用 12 項特徵亦達 98.5%。然而該研究有兩項關鍵發現特別值得深入探討：</p>
<ul>
  <li><strong>Worst 特徵主導預測</strong>：SHAP 可解釋性分析顯示，對模型預測影響最大的前三名依序為 <code>radius_worst</code>（最大半徑）、<code>area_worst</code>（最大面積）與 <code>perimeter_worst</code>（最大周長），皆屬於 <code>Worst</code> 特徵群；影響最小者為 <code>concavity_se</code>。</li>
  <li><strong>臨床安全性限制</strong>：即便準確率高達 99%，97.4% 的召回率仍意味測試集中有 <strong>2 例惡性個案被誤判為非惡性（False Negative, FN）</strong>，凸顯醫療診斷不能僅以準確率作為唯一評量指標。</li>
</ul>

<h3>1.3 本專題研究問題</h3>
<p>呼應 Zhu 等人（2025）發現 <code>Worst</code> 特徵佔據 SHAP 排名主導地位的現象，本研究直接針對 WDBC 的三種統計彙整維度（<code>Mean</code>、<code>SE</code>、<code>Worst</code>）設計對照實驗，聚焦回答以下兩個核心研究問題：</p>
<div class="callout">
  <strong>RQ1：</strong>單獨使用 <code>Worst</code> 特徵組（10 項特徵）保留了多少良惡性分類資訊？<br>
  <strong>RQ2：</strong>單一 10 項特徵組（<code>Mean</code>、<code>SE</code>、<code>Worst</code>）與完整 30 項特徵（<code>All</code>）相比，在整體判別力（ROC-AUC）與惡性漏判風險（FN）上表現如何？此結論在不同類型分類器之間是否一致？
</div>

<h2>2. 資料集與實驗設計（Dataset &amp; Experimental Design）</h2>
<h3>2.1 資料集與特徵分組</h3>
<p>本研究採用 UCI 機器學習資料庫之 Breast Cancer Wisconsin (Diagnostic)（WDBC）資料集，共計 <strong>{split_info['total_n']} 筆個案</strong>（良性 Benign {split_info['total_benign']} 筆，佔 62.7%；惡性 Malignant {split_info['total_malignant']} 筆，佔 37.3%），無任何缺漏值。每筆個案由 FNA 數位化影像萃取 10 項細胞核形態性質（半徑、紋理、周長、面積、平滑度、緊實度、凹度、凹點數、對稱性、碎形維度），分別計算平均值（<code>Mean</code>）、標準誤（<code>SE</code>）與最大三個數值之平均（<code>Worst</code>），共 30 項實數特徵。本研究依臨床篩檢定義將<strong>惡性設為正類（1）、良性設為負類（0）</strong>，並依表 1 劃分為 4 組特徵輸入。</p>

<table>
  <thead>
    <tr>
      <th style="width:16%;">輸入特徵組</th>
      <th style="width:12%;">特徵數</th>
      <th style="width:42%;">統計定義</th>
      <th style="width:30%;">涵蓋細胞核形態性質（10 項）</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Mean</strong></td><td>10</td><td class="left">各細胞核形態性質之平均值，反映整體平均狀態</td>
      <td rowspan="4" class="left" style="vertical-align:middle;">Radius, Texture, Perimeter, Area, Smoothness, Compactness, Concavity, Concave Points, Symmetry, Fractal Dimension</td>
    </tr>
    <tr>
      <td><strong>SE</strong></td><td>10</td><td class="left">各細胞核形態性質之標準誤，反映細胞核異質性與離散度</td>
    </tr>
    <tr class="row-worst">
      <td><strong>Worst</strong></td><td>10</td><td class="left">各性質最大三個數值之平均，反映最極端異常之細胞核</td>
    </tr>
    <tr class="row-ref">
      <td><strong>All（基準）</strong></td><td>30</td><td class="left">合併 Mean、SE 與 Worst 全部 30 項特徵</td>
    </tr>
  </tbody>
</table>

<h3>2.2 模型配置、驗證流程與防資料洩漏設計</h3>
<p>為檢驗特徵分組之效應是否跨模型一致，本研究選取三種具代表性且機制互異的分類器（4 特徵組 × 3 模型 = <strong>12 種實驗組合</strong>），並固定超參數以排除過度調參造成的干擾：</p>
<ul>
  <li><strong>Logistic Regression（LR）</strong>：線性機率分類模型，估計惡性機率。因對特徵尺度敏感，透過 <code>scikit-learn Pipeline</code> 將 <code>StandardScaler</code> 封裝於模型之前，確保標準化僅於訓練折內擬合，完全杜絕資料洩漏（設定 <code>C=1.0, max_iter=1000</code>）。</li>
  <li><strong>Decision Tree（DT）</strong>：非線性單一樹狀分支規則模型，具直覺可解釋性但變異數較高（採預設基準參數）。</li>
  <li><strong>Random Forest（RF）</strong>：Bagging 整合多棵決策樹之非線性模型，兼顧高判別力與抗過擬合能力（設定 <code>n_estimators=200</code>）。</li>
</ul>
<p>驗證流程嚴格遵守三階段設計（主實驗 <code>random_state=42</code>）：（1）<strong>分層切分 80/20</strong>：訓練集 {split_info['train_n']} 筆（惡性 {split_info['train_malignant']}、良性 {split_info['train_benign']}），測試集 {split_info['test_n']} 筆（惡性 {split_info['test_malignant']}、良性 {split_info['test_benign']}）；（2）<strong>訓練集內分層 5 折交叉驗證（Stratified 5-Fold CV）</strong>評估訓練穩定度；（3）<strong>於完整訓練集重新擬合（Refit）</strong>後，於未見過之測試集進行最終評估。為回應單一 split 可能造成抽樣變異之限制，本研究另追加 <strong>10 組隨機種子重複 80/20 分層切分之敏感度分析</strong>，並抽取 <code>All</code> 組的 LR 標準化係數與 RF 特徵重要性以對照文獻。</p>

<h3>2.3 評估指標</h3>
<p>本研究以 <strong>ROC-AUC</strong> 為主要指標（衡量跨所有決策閾值之整體良惡性區分能力），並輔以 <strong>Sensitivity（惡性召回率）</strong>、<strong>Specificity（良性特異度）</strong>、<strong>Accuracy（整體準確率）</strong>與 <strong>Confusion Matrix（特別關注漏判惡性個案數 FN）</strong>。所有比較皆以各模型內之 <code>All</code> 組作為參考基準（Reference）。</p>

<h2>3. 實驗結果（Results）</h2>
<h3>3.1 十二種組合完整效能比較</h3>
<p>表 2 彙整主實驗 12 種組合於訓練集 5 折交叉驗證（Mean ± SD）與獨立測試集之完整表現，並標示各 10 特徵組相對於同模型 <code>All</code> 基準組的 ROC-AUC 差值（ΔAUC）與漏判筆數差值（ΔFN）。</p>

<table>
  <thead>
    <tr>
      <th style="width:15%;">模型</th>
      <th style="width:11%;">特徵組</th>
      <th style="width:16%;">5-Fold CV AUC<br>(Mean ± SD)</th>
      <th style="width:10%;">Test<br>AUC</th>
      <th style="width:9%;">ΔAUC<br>(vs All)</th>
      <th style="width:10%;">Test<br>Sens.</th>
      <th style="width:10%;">Test<br>Spec.</th>
      <th style="width:9%;">Test<br>Acc.</th>
      <th style="width:10%;">Test FN<br>(ΔFN)</th>
    </tr>
  </thead>
  <tbody>
    {primary_rows}
  </tbody>
</table>

<p>由表 2 可歸納三項核心結果：（1）在線性模型 <strong>LR</strong> 中，僅含 10 項特徵的 <code>Worst</code> 組於測試集取得全實驗最高效能（AUC = <strong>{lr_w['Test_AUC']:.4f}</strong>、Accuracy = <strong>{lr_w['Test_Acc']*100:.2f}%</strong>、Specificity = 100.0%、Sensitivity = <strong>{lr_w['Test_Sens']*100:.2f}%</strong>），42 例惡性個案中僅漏判 <strong>{int(lr_w['Test_FN'])} 例</strong>，表現反而優於 30 特徵的 <code>All</code> 組（AUC = {lr_a['Test_AUC']:.4f}、FN = {int(lr_a['Test_FN'])}）；（2）在整合樹模型 <strong>RF</strong> 中同樣觀察到一致趨勢，<code>Worst</code> 組測試集 AUC（<strong>{rf_w['Test_AUC']:.4f}</strong>）與 Accuracy（<strong>{rf_w['Test_Acc']*100:.2f}%</strong>）皆略高於 <code>All</code> 組（AUC = {rf_a['Test_AUC']:.4f}、Acc = {rf_a['Test_Acc']*100:.2f}%），且惡性漏判減少 1 例（FN = {int(rf_w['Test_FN'])} vs. {int(rf_a['Test_FN'])}）；（3）單棵決策樹 <strong>DT</strong> 整體效能與穩定度顯著低於 LR 與 RF（CV SD 達 0.021–0.047），此時 <code>All</code> 組（AUC = {dt_a['Test_AUC']:.4f}, FN = {int(dt_a['Test_FN'])}）保有小幅優勢，但 <code>Worst</code>（AUC = {dt_w['Test_AUC']:.4f}）仍明顯領先 <code>Mean</code>（0.8819）與 <code>SE</code>（0.8750）。</p>

<h3>3.2 ROC 曲線分析</h3>
<div class="figure-block">
  <img src="{fig1}" alt="ROC Curves">
  <div class="figure-caption"><strong>圖 1：測試集 ROC 曲線比較。</strong>三種分類器各自疊合 4 組特徵之 ROC 曲線。於 LR 與 RF 中，<code>Worst</code>（紅實線）與 <code>All</code>（深藍虛線）幾乎貼合左上角（AUC &gt; 0.994），而 <code>SE</code>（琥珀線）在低假陽性區間明顯下陷，顯示單靠標準誤特徵難以在高特異度下維持高敏感度。</div>
</div>

<h3>3.3 混淆矩陣與惡性漏判（FN）分析</h3>
<div class="figure-block">
  <img src="{fig2}" alt="Confusion Matrices" style="max-width: 96%;">
  <div class="figure-caption"><strong>圖 2：12 種組合測試集混淆矩陣總覽（N = 114；良性 72 例、惡性 42 例）。</strong>紅框標示臨床風險最高的惡性漏判（FN）。<code>SE</code> 組於 LR 出現高達 11 例漏判（漏判率 26.2%），於 RF 亦有 6 例漏判；相較之下，<code>Worst</code> 組於 LR 僅漏判 1 例（2.4%）且零偽陽性（FP = 0），於 RF 亦僅漏判 3 例且零偽陽性。</div>
</div>

<div class="page-break"></div>

<h3>3.4 跨模型一致性檢驗</h3>
<div class="figure-block">
  <img src="{fig3}" alt="Cross Model Comparison">
  <div class="figure-caption"><strong>圖 3：跨模型一致性比較。</strong>（A）各特徵組於三種分類器下之 Test ROC-AUC（柱狀）與 5-Fold CV ROC-AUC（黑點與誤差線），四組排序於所有模型高度一致：<code>All ≈ Worst &gt; Mean &gt;&gt; SE</code>；（B）測試集惡性漏判筆數（FN）比較，顯示 <code>Worst</code> 在 LR 與 RF 中不僅未因特徵減量而增加漏判，反而達到最低或更低的 FN。</div>
</div>

<h3>3.5 特徵重要性與 10 組隨機種子敏感度分析</h3>
<div class="figure-block">
  <img src="{fig4}" alt="Feature Importance">
  <div class="figure-caption"><strong>圖 4：All 組（30 特徵）關鍵預測特徵 Top 10。</strong>（A）LR 標準化係數絕對值前 10 名涵蓋 5 項 <code>Worst</code>、3 項 <code>SE</code> 與 2 項 <code>Mean</code>，因幾何尺寸特徵間存在高度共線性，線性權重分散至紋理與對稱性等互補特徵；（B）RF Gini Importance 前 5 名中有 4 項屬 <code>Worst</code>（<code>worst perimeter</code>、<code>worst area</code>、<code>worst concave points</code>、<code>worst radius</code>），與 Zhu et al. (2025) 之 SHAP 前三名（<code>radius_worst</code>、<code>area_worst</code>、<code>perimeter_worst</code>）高度吻合。</div>
</div>

<div class="figure-block">
  <img src="{fig5}" alt="Seed Sensitivity">
  <div class="figure-caption"><strong>圖 5：10 組不同隨機種子之 80/20 分層切分敏感度分析（Test ROC-AUC 分佈）。</strong>重複 10 次切分後，各模型內 <code>All ≈ Worst &gt; Mean &gt;&gt; SE</code> 的階層排序完全不變，驗證主實驗結論並非特定單一 split 所致之偶發結果。</div>
</div>

<table>
  <thead>
    <tr>
      <th style="width:12%;">模型</th>
      <th style="width:14%;">特徵組</th>
      <th style="width:22%;">Test AUC (10-Seed Mean ± SD)</th>
      <th style="width:20%;">Sensitivity (Mean ± SD)</th>
      <th style="width:18%;">Accuracy (Mean ± SD)</th>
      <th style="width:14%;">FN 平均 (範圍)</th>
    </tr>
  </thead>
  <tbody>
    {sens_rows}
  </tbody>
</table>

<div class="page-break"></div>

<h2>4. 討論與研究限制（Discussion &amp; Limitations）</h2>
<h3>4.1 回答 RQ1：Worst 特徵組保留了多少分類資訊？</h3>
<p>綜合主實驗、5 折交叉驗證與 10 組種子敏感度分析，<strong>僅含 10 項特徵的 <code>Worst</code> 組保留了 99% 以上的整體判別資訊</strong>。以 10 組切分平均而言，<code>Worst</code> 相較 <code>All</code> 在 LR 的 AUC 差距僅 −0.0041（0.9919 vs. 0.9960），在 RF 更是完全打平（0.9887 vs. 0.9887，且平均 FN 同為 3.4 例，標準差更小），在 DT 甚至略高於 <code>All</code>（0.9269 vs. 0.9238）。從病理生物學角度解讀，惡性腫瘤細胞核常呈現局部顯著肥大、邊緣不規則與深度凹陷，<code>Worst</code>（取最大三值平均）精準捕捉了抹片中「最異常細胞核」的極端訊號，這正與病理醫師在顯微鏡下優先尋找最惡性異型細胞的臨床判讀邏輯一致。</p>

<h3>4.2 回答 RQ2：單一 10 特徵組與全部 30 特徵組之比較</h3>
<div class="two-col">
  <div class="card">
    <div class="card-title">Worst (10) vs. All (30)：精簡且具競爭力</div>
    <p style="margin-bottom:0;">特徵數減少 66.7%（30 → 10），但在 LR 與 RF 上幾乎無效能損失，甚至因移除低訊噪比的 <code>SE</code> 特徵與多餘共線維度，在主實驗中降低惡性漏判（LR FN 由 3 降至 1；RF FN 由 4 降至 3）。若實務上需降低影像量測成本或提升模型可解釋性，<code>Worst</code> 是極具吸引力的精簡替代方案。</p>
  </div>
  <div class="card">
    <div class="card-title">Mean (10) 與 SE (10)：資訊不完整與漏判風險</div>
    <p style="margin-bottom:0;"><code>Mean</code> 組雖維持 0.984–0.986（LR/RF）的次佳 AUC，但因平均化會稀釋局部極端惡性細胞的訊號，導致 Sensitivity 偏低。<code>SE</code> 組僅刻畫離散程度而缺乏絕對大小與形狀資訊，於 LR 平均漏判高達 9.2 例（主實驗 11 例），<strong>絕對不適合作為單獨診斷依據</strong>。</p>
  </div>
</div>

<h3>4.3 與 Zhu et al. (2025) 之呼應與對比</h3>
<p>本研究與 Zhu 等人（2025）在核心特徵發現上高度一致：RF 特徵重要性前 5 名中有 4 項屬 <code>Worst</code>，且 <code>worst perimeter</code>、<code>worst area</code>、<code>worst radius</code> 皆名列前茅，直接呼應原論文 SHAP 前三名（<code>radius_worst</code>、<code>area_worst</code>、<code>perimeter_worst</code>）。進一步對比方法學，Zhu 等人透過複雜管線（SHAP-RF-RFE + Borderline-SMOTE1 + PSO + LightGBM，使用 26 項特徵）達成 99% Accuracy、AUC 0.987 與 97.4% Recall（測試集 FN = 2）；而本研究顯示，僅需基於領域知識選取 10 項 <code>Worst</code> 特徵，搭配標準化 <strong>Logistic Regression</strong> 即可於獨立測試集達成 <strong>99.12% Accuracy、AUC 0.9970 與 97.62% Sensitivity（FN = 1）</strong>。這說明在 WDBC 這類低維結構化醫學資料中，<strong>具物理意義的特徵分組選擇往往比堆疊複雜模型更能兼顧效能、簡潔度與臨床信任</strong>。</p>

<h3>4.4 研究限制</h3>
<ul>
  <li><strong>單一資料集與樣本規模限制</strong>：WDBC 僅包含單一機構 569 筆個案，缺乏跨醫院、跨設備之外部驗證集（External Validation），結果外推至其他臨床族群仍需審慎驗證。</li>
  <li><strong>固定超參數設定</strong>：本研究為專注隔離「特徵分組」效應，對三種模型採用固定基準參數（未執行 GridSearch / PSO 調參）；特別是單棵決策樹未限制樹深（<code>max_depth</code>），可能使其在 30 維與 10 維間出現較大變異。</li>
  <li><strong>決策閾值未針對臨床成本最佳化</strong>：目前混淆矩陣與 Sensitivity 皆採預設機率閾值 0.50；臨床篩檢場景中，若進一步依 ROC 曲線微調閾值（例如降至 0.30–0.35），可望將 FN 進一步壓低至接近 0。</li>
</ul>

<h2>5. 結論與未來方向（Conclusion &amp; Future Work）</h2>
<p>本研究系統性驗證了 UCI WDBC 細胞核特徵分組對乳癌良惡性分類效能的影響。跨 LR、DT、RF 三種分類器與 10 組隨機種子重複切分，結果一致呈現 <strong><code>All ≈ Worst &gt; Mean &gt;&gt; SE</code></strong>。僅使用 10 項 <code>Worst</code> 特徵即可減少三分之二的特徵維度，同時在整體區分力（ROC-AUC）與惡性安全性（FN）上逼近甚至微幅超越完整 30 項特徵；反之，<code>SE</code> 特徵組因漏判率過高，不宜單獨用於臨床輔助診斷。未來工作可朝三個方向延伸：（1）結合外部多中心 FNA 資料集驗證泛化能力；（2）導入成本敏感學習（Cost-Sensitive Learning）與決策閾值校準，將惡性漏判風險最小化；（3）測試 <code>Worst + 少數關鍵 Mean/SE 特徵</code> 之精簡子集，探索最小特徵數下的臨床最優解。</p>

<h2>6. 參考文獻與組員分工</h2>
<ol class="ref-list">
  <li>Zhu, J., et al. (2025). An integrated approach for early breast cancer detection combining feature selection and machine learning. <em>Scientific Reports</em>, 15, 13015.</li>
  <li>Wolberg, W., Mangasarian, O., Street, N., &amp; Street, W. (1995). Breast Cancer Wisconsin (Diagnostic) [Dataset]. <em>UCI Machine Learning Repository</em>. https://doi.org/10.24432/C5DW2B</li>
  <li>Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. <em>Journal of Machine Learning Research</em>, 12, 2825–2830.</li>
</ol>

<table style="margin-top:8px;">
  <thead>
    <tr>
      <th style="width:22%;">組員姓名</th>
      <th style="width:16%;">貢獻比例</th>
      <th style="width:62%;">負責事項</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><strong>范哲豪</strong></td><td>33.3%</td><td class="left">文獻回顧與方法整理（Zhu et al., 2025 背景與研究缺口分析）</td></tr>
    <tr><td><strong>徐柏安</strong></td><td>33.3%</td><td class="left">參考論文實驗結果與特徵重要性對照分析、討論撰寫</td></tr>
    <tr><td><strong>賴瑞宗</strong></td><td>33.3%</td><td class="left">專題實驗設計、程式實作與 12 組合模型驗證、圖表與報告整合</td></tr>
  </tbody>
</table>

</body>
</html>
"""
    return html


def main():
    html_str = generate_html()
    HTML_PATH.write_text(html_str, encoding="utf-8")

    edge_candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    ]
    browser = next((p for p in edge_candidates if p.exists()), None)
    if browser is None:
        raise FileNotFoundError("找不到 Edge 或 Chrome，無法產生 PDF。")

    cmd = [
        str(browser),
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        HTML_PATH.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not PDF_PATH.exists():
        raise RuntimeError(f"PDF 生成失敗：{res.stderr}")
    print(f"PDF generated successfully: {PDF_PATH} ({PDF_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
