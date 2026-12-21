"""
產出期末發表簡報 PPTX（16:9 寬螢幕，14 頁）：
延續原始期中簡報「深藍 + 柔和粉橘/卡片」視覺語彙，動態讀取 outputs/ 數據與高解析度圖表。
"""

from pathlib import Path
import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
PPTX_PATH = BASE_DIR / "ML_115-1_Term_Project_Final.pptx"

# 配色系統（延續原簡報深藍 + 珊瑚粉橘語彙，並提升對比與可讀性）
NAVY = RGBColor(0x1E, 0x3A, 0x6D)       # 主深藍
NAVY_DARK = RGBColor(0x15, 0x2B, 0x52)  # 更深藍
PEACH_BG = RGBColor(0xF9, 0xEC, 0xEA)   # 柔和粉橘淺底（不刺眼、利於放圖表）
CORAL = RGBColor(0xD6, 0x45, 0x41)      # 重點紅（Worst / FN 強調）
TEAL = RGBColor(0x2E, 0x86, 0xAB)       # 輔色青藍
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CARD_BG = RGBColor(0xFF, 0xFF, 0xFF)
SOFT_BLUE = RGBColor(0xEE, 0xF4, 0xFB)
SOFT_RED = RGBColor(0xFD, 0xEE, 0xEC)
BORDER_GRAY = RGBColor(0xD8, 0xE0, 0xEA)
TEXT_DARK = RGBColor(0x1F, 0x29, 0x37)
TEXT_MUTED = RGBColor(0x52, 0x60, 0x71)
GOLD_LIGHT = RGBColor(0xF6, 0xC6, 0xBE)

FONT_NAME = "Microsoft JhengHei"


def set_slide_bg(slide, color):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title: str, subtitle: str = "", page_num: int = None):
    """加入統一頁首（頂部色條 + 主標 + 副標 + 頁碼）。"""
    # 頂部細深藍飾條
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.10))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.22), Inches(11.6), Inches(0.65))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = FONT_NAME
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = NAVY

    if subtitle:
        p2 = tf.add_paragraph()
        p2.text = subtitle
        p2.font.name = FONT_NAME
        p2.font.size = Pt(12.5)
        p2.font.color.rgb = TEXT_MUTED
        p2.space_before = Pt(2)

    if page_num is not None:
        pb = slide.shapes.add_textbox(Inches(12.2), Inches(7.05), Inches(0.8), Inches(0.32))
        ptf = pb.text_frame
        pp = ptf.paragraphs[0]
        pp.text = f"{page_num}"
        pp.alignment = PP_ALIGN.RIGHT
        pp.font.name = FONT_NAME
        pp.font.size = Pt(10.5)
        pp.font.color.rgb = TEXT_MUTED


def add_card(slide, left, top, width, height, fill_color=CARD_BG, border_color=BORDER_GRAY, radius=True):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    card = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    if radius and len(card.adjustments) > 0:
        card.adjustments[0] = 0.035 if min(width, height) > 2.0 else 0.08
    card.fill.solid()
    card.fill.fore_color.rgb = fill_color
    if border_color is not None:
        card.line.color.rgb = border_color
        card.line.width = Pt(1.0)
    else:
        card.line.fill.background()
    return card


def add_banner(slide, text, left=0.55, top=6.30, width=12.23, height=0.62, bg_color=NAVY, font_size=14.5):
    box = add_card(slide, left, top, width, height, fill_color=bg_color, border_color=None, radius=True)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.2)
    tf.margin_right = Inches(0.2)
    p = tf.paragraphs[0]
    p.text = text
    p.alignment = PP_ALIGN.CENTER
    p.font.name = FONT_NAME
    p.font.size = Pt(font_size)
    p.font.bold = True
    p.font.color.rgb = WHITE
    return box


def add_bullets(slide, left, top, width, height, items, font_size=13.5, space_after=6, text_color=TEXT_DARK):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        if isinstance(item, tuple):
            lead, body = item
            r1 = p.add_run()
            r1.text = f"▸ {lead}："
            r1.font.name = FONT_NAME
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = NAVY
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_NAME
            r2.font.size = Pt(font_size)
            r2.font.color.rgb = text_color
        else:
            p.text = f"▸ {item}"
            p.font.name = FONT_NAME
            p.font.size = Pt(font_size)
            p.font.color.rgb = text_color
    return tb


def style_cell(cell, text, font_size=11, bold=False, color=TEXT_DARK, bg_color=None, align=PP_ALIGN.CENTER):
    if bg_color is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = bg_color
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.06)
    cell.margin_right = Inches(0.06)
    cell.margin_top = Inches(0.03)
    cell.margin_bottom = Inches(0.03)
    p = cell.text_frame.paragraphs[0]
    p.text = str(text)
    p.alignment = align
    p.font.name = FONT_NAME
    p.font.size = Pt(font_size)
    p.font.bold = bold
    p.font.color.rgb = color


def add_picture_fitted(slide, img_path: Path, left, top, max_w, max_h):
    """維持原圖長寬比置中放入指定區域。"""
    from PIL import Image
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    ratio = w_px / h_px
    box_ratio = max_w / max_h
    if ratio > box_ratio:
        w = max_w
        h = max_w / ratio
        x = left
        y = top + (max_h - h) / 2
    else:
        h = max_h
        w = max_h * ratio
        x = left + (max_w - w) / 2
        y = top
    return slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def build_deck():
    df = pd.read_csv(OUT_DIR / "results_summary.csv")
    df_sens = pd.read_csv(OUT_DIR / "seed_sensitivity_summary.csv")

    def get_row(m, g):
        return df[(df["Model"] == m) & (df["Feature_Group"] == g)].iloc[0]

    lr_w, lr_a, lr_s = get_row("LR", "Worst"), get_row("LR", "All"), get_row("LR", "SE")
    rf_w, rf_a = get_row("RF", "Worst"), get_row("RF", "All")
    dt_w, dt_a = get_row("DT", "Worst"), get_row("DT", "All")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # Slide 1: 封面
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s, NAVY)
    # 頂部珊瑚飾條
    top_accent = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.16))
    top_accent.fill.solid()
    top_accent.fill.fore_color.rgb = CORAL
    top_accent.line.fill.background()

    tb = s.shapes.add_textbox(Inches(0.9), Inches(1.35), Inches(11.5), Inches(1.1))
    p = tb.text_frame.paragraphs[0]
    p.text = "Introduction to Machine Learning and Practice  ·  115-1 Term Project"
    p.alignment = PP_ALIGN.CENTER
    p.font.name = FONT_NAME
    p.font.size = Pt(17)
    p.font.bold = True
    p.font.color.rgb = GOLD_LIGHT

    tb2 = s.shapes.add_textbox(Inches(0.8), Inches(2.45), Inches(11.7), Inches(1.8))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    p = tf2.paragraphs[0]
    p.text = "細胞核特徵分組對乳癌良惡性分類效能之影響"
    p.alignment = PP_ALIGN.CENTER
    p.font.name = FONT_NAME
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf2.add_paragraph()
    p2.text = "以 UCI Breast Cancer Wisconsin (Diagnostic) 資料集為例"
    p2.alignment = PP_ALIGN.CENTER
    p2.font.name = FONT_NAME
    p2.font.size = Pt(21)
    p2.font.color.rgb = RGBColor(0xD8, 0xE4, 0xF5)
    p2.space_before = Pt(14)

    # 分隔線
    line = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(4.6), Inches(4.75), Inches(4.13), Inches(0.04))
    line.fill.solid()
    line.fill.fore_color.rgb = GOLD_LIGHT
    line.line.fill.background()

    tb3 = s.shapes.add_textbox(Inches(1.0), Inches(5.15), Inches(11.3), Inches(1.1))
    tf3 = tb3.text_frame
    p3 = tf3.paragraphs[0]
    p3.text = "Team Members：范哲豪、賴瑞宗、徐柏安"
    p3.alignment = PP_ALIGN.CENTER
    p3.font.name = FONT_NAME
    p3.font.size = Pt(17)
    p3.font.color.rgb = WHITE
    p4 = tf3.add_paragraph()
    p4.text = "Final Project Presentation  |  2026 年 12 月"
    p4.alignment = PP_ALIGN.CENTER
    p4.font.name = FONT_NAME
    p4.font.size = Pt(13)
    p4.font.color.rgb = GOLD_LIGHT
    p4.space_before = Pt(8)

    # =========================================================================
    # Slide 2: 文獻背景與研究缺口
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s, PEACH_BG)
    add_header(s, "Paper Overview & Research Gap", "參考文獻：Zhu J. et al. (2025), Scientific Reports, Vol. 15, 13015", page_num=2)

    cards_info = [
        ("01 臨床痛點與研究缺口", [
            "乳癌早期無症狀，人工判讀耗時且易有偽陽／偽陰性",
            "前人用 PCA 降維導致特徵語意流失",
            "資料不平衡與黑箱模型降低醫師信任度",
        ]),
        ("02 參考論文方法與效能", [
            "SHAP-RF-RFE 特徵選擇 + Borderline-SMOTE1 + PSO",
            "LightGBM (26 特徵)：99% Acc, 0.987 AUC",
            "100% 特異度，但 Recall 97.4% 仍有 2 例漏判 (FN)",
        ]),
        ("03 核心啟發（連結本專題）", [
            "SHAP 前三名皆為 Worst 特徵：",
            "radius_worst、area_worst、perimeter_worst",
            "影響最小為 concavity_se；醫療不能只看準確率",
        ]),
    ]
    for i, (ctitle, citems) in enumerate(cards_info):
        left = 0.55 + i * 4.18
        add_card(s, left, 1.25, 3.88, 4.75, fill_color=WHITE)
        tb = s.shapes.add_textbox(Inches(left + 0.22), Inches(1.48), Inches(3.44), Inches(0.55))
        p = tb.text_frame.paragraphs[0]
        p.text = ctitle
        p.font.name = FONT_NAME
        p.font.size = Pt(16.5)
        p.font.bold = True
        p.font.color.rgb = CORAL if i == 2 else NAVY
        add_bullets(s, left + 0.22, 2.15, 3.44, 3.6, citems, font_size=13.5, space_after=12)

    add_banner(s, "核心問題浮現：既然 SHAP 前三名皆為 Worst 特徵，單獨使用 Worst 特徵組是否就足以準確判別良惡性？")

    # =========================================================================
    # Slide 3: 研究問題
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s, PEACH_BG)
    add_header(s, "Research Questions", "承接文獻中 Worst 特徵主導現象，設計受控特徵分組對照實驗", page_num=3)

    rq_cards = [
        ("RQ 1", "Worst 特徵組保留了多少分類資訊？",
         "How much classification information does the Worst group retain?\n\n檢驗僅使用 10 項極端細胞核特徵（最大三值平均），相較完整 30 項特徵能保留多少 ROC-AUC 與惡性偵測能力。"),
        ("RQ 2", "單一 10 特徵組 vs. 全部 30 特徵組表現如何？",
         "How does one group of 10 features compare with all 30 features?\n\n同步比較 Mean、SE、Worst 與 All（基準），檢視整體區分力、惡性漏判個案數（FN）以及結論是否跨三種模型一致。"),
    ]
    for i, (tag, title, desc) in enumerate(rq_cards):
        top = 1.35 + i * 2.40
        add_card(s, 0.75, top, 11.83, 2.10, fill_color=WHITE)
        badge = add_card(s, 0.98, top + 0.35, 1.35, 1.35, fill_color=CORAL if i == 0 else NAVY, border_color=None)
        tfb = badge.text_frame
        tfb.vertical_anchor = MSO_ANCHOR.MIDDLE
        pb = tfb.paragraphs[0]
        pb.text = tag
        pb.alignment = PP_ALIGN.CENTER
        pb.font.name = FONT_NAME
        pb.font.size = Pt(22)
        pb.font.bold = True
        pb.font.color.rgb = WHITE

        tb = s.shapes.add_textbox(Inches(2.60), Inches(top + 0.22), Inches(9.70), Inches(1.70))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title
        p.font.name = FONT_NAME
        p.font.size = Pt(19)
        p.font.bold = True
        p.font.color.rgb = NAVY
        p2 = tf.add_paragraph()
        p2.text = desc
        p2.font.name = FONT_NAME
        p2.font.size = Pt(13)
        p2.font.color.rgb = TEXT_DARK
        p2.space_before = Pt(8)

    add_banner(s, "核心比較原則：以各模型內 All (30 特徵) 作為基準（Reference），同時考量效能與惡性漏判風險（FN）")

    # =========================================================================
    # Slide 4: 資料集與特徵分組
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s, PEACH_BG)
    add_header(s, "Dataset & Feature Groups", "UCI Breast Cancer Wisconsin (Diagnostic) — 569 筆個案、30 項細胞核特徵、無缺漏值", page_num=4)

    # 上方 3 個統計小卡
    stats = [
        ("569 筆", "總樣本數（FNA 細胞核影像）", NAVY),
        ("212 筆 (37.3%)", "惡性 Malignant → 設為正類 (1)", CORAL),
        ("357 筆 (62.7%)", "良性 Benign → 設為負類 (0)", TEAL),
    ]
    for i, (val, lbl, col) in enumerate(stats):
        left = 0.55 + i * 4.18
        add_card(s, left, 1.22, 3.88, 1.25, fill_color=WHITE)
        tb = s.shapes.add_textbox(Inches(left + 0.15), Inches(1.32), Inches(3.58), Inches(1.05))
        tf = tb.text_frame
        p = tf.paragraphs[0]
        p.text = val
        p.alignment = PP_ALIGN.CENTER
        p.font.name = FONT_NAME
        p.font.size = Pt(22)
        p.font.bold = True
        p.font.color.rgb = col
        p2 = tf.add_paragraph()
        p2.text = lbl
        p2.alignment = PP_ALIGN.CENTER
        p2.font.name = FONT_NAME
        p2.font.size = Pt(12)
        p2.font.color.rgb = TEXT_MUTED
        p2.space_before = Pt(4)

    # 特徵分組表格
    tbl_shape = s.shapes.add_table(5, 4, Inches(0.55), Inches(2.75), Inches(12.23), Inches(3.25))
    tbl = tbl_shape.table
    tbl.columns[0].width = Inches(1.9)
    tbl.columns[1].width = Inches(1.4)
    tbl.columns[2].width = Inches(4.63)
    tbl.columns[3].width = Inches(4.30)

    headers = ["輸入特徵組", "特徵數", "統計定義", "包含之 10 項細胞核形態性質"]
    for c, h in enumerate(headers):
        style_cell(tbl.cell(0, c), h, font_size=13, bold=True, color=WHITE, bg_color=NAVY)

    rows_data = [
        ("Mean", "10", "各細胞核形態性質之平均值（整體平均狀態）", "Radius, Texture, Perimeter, Area, Smoothness,"),
        ("SE", "10", "各細胞核形態性質之標準誤（細胞核離散程度）", "Compactness, Concavity, Concave Points,"),
        ("Worst", "10", "各性質最大三個數值之平均（最極端異常細胞核）", "Symmetry, Fractal Dimension"),
        ("All（基準）", "30", "合併 Mean、SE 與 Worst 全部 30 項特徵", "完整納入以上三組統計特徵（10 × 3 = 30）"),
    ]
    for r_idx, row in enumerate(rows_data, start=1):
        bg = SOFT_RED if row[0] == "Worst" else (SOFT_BLUE if row[0].startswith("All") else WHITE)
        for c_idx, val in enumerate(row):
            style_cell(
                tbl.cell(r_idx, c_idx), val, font_size=12,
                bold=(c_idx == 0), color=CORAL if (row[0] == "Worst" and c_idx == 0) else TEXT_DARK,
                bg_color=bg, align=PP_ALIGN.CENTER if c_idx < 2 else PP_ALIGN.LEFT
            )

    add_banner(s, "正類標籤明確定義：Malignant = 1、Benign = 0，確保 Sensitivity 直接對應「惡性個案偵測率」")

    # =========================================================================
    # Slide 5: 實驗設計與驗證流程
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s, PEACH_BG)
    add_header(s, "Models & Experimental Design", "4 特徵組 × 3 模型 = 12 種實驗組合；嚴格防止資料洩漏並追加敏感度檢驗", page_num=5)

    # 左欄：三種模型
    add_card(s, 0.55, 1.25, 5.85, 4.85, fill_color=WHITE)
    tb = s.shapes.add_textbox(Inches(0.80), Inches(1.42), Inches(5.35), Inches(0.45))
    p = tb.text_frame.paragraphs[0]
    p.text = "三種代表性分類器（固定基準超參數）"
    p.font.name = FONT_NAME
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = NAVY

    add_bullets(s, 0.80, 2.00, 5.35, 3.85, [
        ("Logistic Regression (LR)", "線性機率模型；透過 Pipeline 封裝 StandardScaler，僅於訓練折 fit 以防資料洩漏（C=1.0）"),
        ("Decision Tree (DT)", "非線性單一樹狀規則分類器，直覺可解釋但變異數較高（預設參數）"),
        ("Random Forest (RF)", "Bagging 整合 200 棵決策樹，具高度非線性表達力與抗過擬合能力"),
    ], font_size=13.5, space_after=14)

    # 右欄：驗證流程與指標
    add_card(s, 6.68, 1.25, 6.10, 4.85, fill_color=WHITE)
    tb2 = s.shapes.add_textbox(Inches(6.93), Inches(1.42), Inches(5.60), Inches(0.45))
    p2 = tb2.text_frame.paragraphs[0]
    p2.text = "資料切分、驗證流程與評估指標"
    p2.font.name = FONT_NAME
    p2.font.size = Pt(16)
    p2.font.bold = True
    p2.font.color.rgb = NAVY

    add_bullets(s, 6.93, 2.00, 5.60, 3.85, [
        ("Step 1｜Stratified 80/20 Split", "訓練集 455 筆（惡性 170）、測試集 114 筆（惡性 42），維持類別比例一致"),
        ("Step 2｜Stratified 5-Fold CV", "僅於訓練集內進行 5 折交叉驗證，評估穩定度（Mean ± SD）"),
        ("Step 3｜Refit & Test Evaluation", "以全訓練集重訓後評估測試集：ROC-AUC（主）、Sens / Spec、Acc 與 FN"),
        ("追加穩健性檢驗", "10 組隨機種子重複 80/20 切分，檢驗結論是否受單一 split 影響"),
    ], font_size=13, space_after=11)

    add_banner(s, "設計亮點：標準化嚴格封裝於 Pipeline、無資料洩漏，並以 10-Seed 敏感度分析驗證穩健性")

    # =========================================================================
    # Slide 6: 12 組合效能總覽
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s, PEACH_BG)
    add_header(s, "Primary Results: 12 Configurations Overview", "主實驗（Stratified 80/20, seed=42）12 種組合完整效能比較表（Test 惡性共 42 例）", page_num=6)

    # 頂部 4 KPI 條
    kpis = [
        (f"{lr_w['Test_AUC']:.4f}", "LR + Worst Test AUC (全場最高)", CORAL),
        (f"FN = {int(lr_w['Test_FN'])}", "LR + Worst 最低惡性漏判（All 為 3）", CORAL),
        (f"{rf_w['Test_AUC']:.4f}", "RF + Worst Test AUC（All 為 0.9942）", NAVY),
        ("−66.7%", "Worst 相較 All 減少之特徵維度", TEAL),
    ]
    for i, (val, lbl, col) in enumerate(kpis):
        left = 0.55 + i * 3.12
        add_card(s, left, 1.12, 2.92, 0.92, fill_color=WHITE)
        tb = s.shapes.add_textbox(Inches(left + 0.08), Inches(1.16), Inches(2.76), Inches(0.84))
        tf = tb.text_frame
        p = tf.paragraphs[0]
        p.text = val
        p.alignment = PP_ALIGN.CENTER
        p.font.name = FONT_NAME
        p.font.size = Pt(18)
        p.font.bold = True
        p.font.color.rgb = col
        p2 = tf.add_paragraph()
        p2.text = lbl
        p2.alignment = PP_ALIGN.CENTER
        p2.font.name = FONT_NAME
        p2.font.size = Pt(9.5)
        p2.font.color.rgb = TEXT_MUTED

    # 12 列主表格
    tbl_shape = s.shapes.add_table(13, 9, Inches(0.55), Inches(2.18), Inches(12.23), Inches(4.78))
    tbl = tbl_shape.table
    col_widths = [0.95, 1.15, 1.95, 1.25, 1.20, 1.25, 1.25, 1.23, 2.00]
    for idx, w in enumerate(col_widths):
        tbl.columns[idx].width = Inches(w)

    headers = ["模型", "特徵組", "5-Fold CV AUC", "Test AUC", "ΔAUC", "Test Sens.", "Test Spec.", "Test Acc.", "Test FN (ΔFN)"]
    for c, h in enumerate(headers):
        style_cell(tbl.cell(0, c), h, font_size=10.5, bold=True, color=WHITE, bg_color=NAVY)

    for r_i, (_, r) in enumerate(df.iterrows(), start=1):
        is_w = r["Feature_Group"] == "Worst"
        is_a = r["Feature_Group"] == "All"
        bg = SOFT_RED if is_w else (SOFT_BLUE if is_a else WHITE)
        d_auc = "Ref" if is_a else f"{r['Delta_Test_AUC']:+.4f}"
        d_fn = "Ref" if is_a else f"{int(r['Delta_Test_FN']):+d}"
        vals = [
            r["Model"], r["Feature_Group"],
            f"{r['CV_AUC_Mean']:.4f} ± {r['CV_AUC_SD']:.4f}",
            f"{r['Test_AUC']:.4f}", d_auc,
            f"{r['Test_Sens']*100:.2f}%", f"{r['Test_Spec']*100:.2f}%",
            f"{r['Test_Acc']*100:.2f}%", f"{int(r['Test_FN'])} ({d_fn})",
        ]
        for c_i, v in enumerate(vals):
            txt_col = CORAL if (c_i == 8 and r["Test_FN"] >= 6) else (CORAL if (is_w and c_i in (1, 3)) else TEXT_DARK)
            style_cell(tbl.cell(r_i, c_i), v, font_size=10, bold=(c_i in (0, 1, 3, 8)), color=txt_col, bg_color=bg)

    # =========================================================================
    # Slide 7: ROC 曲線
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s, PEACH_BG)
    add_header(s, "ROC Curve Comparison (Test Set)", "於 LR 與 RF 中，僅 10 項 Worst 特徵之 ROC 曲線即與 30 項 All 幾乎重合", page_num=7)
    add_card(s, 0.55, 1.18, 12.23, 4.90, fill_color=WHITE)
    add_picture_fitted(s, FIG_DIR / "fig1_roc_curves.png", 0.70, 1.28, 11.93, 4.70)
    add_banner(s, "LR 與 RF 下 Worst (紅線) 與 All (藍虛線) AUC 均 > 0.994；SE (橘線) 在低假陽性區明顯落後")

    # =========================================================================
    # Slide 8: 混淆矩陣與 FN 分析
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s, PEACH_BG)
    add_header(s, "Confusion Matrices & Malignant Cases Missed (FN)", "臨床安全關鍵：比較 12 組測試集漏判惡性個案數（Test 惡性共 42 例）", page_num=8)
    add_card(s, 0.55, 1.15, 8.20, 5.75, fill_color=WHITE)
    add_picture_fitted(s, FIG_DIR / "fig2_confusion_matrices.png", 0.65, 1.23, 8.00, 5.58)

    add_card(s, 8.95, 1.15, 3.83, 5.75, fill_color=WHITE)
    tb = s.shapes.add_textbox(Inches(9.18), Inches(1.35), Inches(3.38), Inches(0.45))
    p = tb.text_frame.paragraphs[0]
    p.text = "惡性漏判（FN）重點發現"
    p.font.name = FONT_NAME
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = CORAL

    add_bullets(s, 9.18, 1.95, 3.38, 4.75, [
        ("LR + Worst 表現最安全", "42 例惡性僅漏判 1 例（FN=1, Sens 97.6%），且零偽陽性（FP=0），優於 All 組（FN=3）。"),
        ("RF + Worst 同步減少漏判", "Worst 漏判 3 例（FP=0），優於 All（4 例）與 SE（6 例）。"),
        ("SE 具嚴重漏判風險", "LR + SE 漏判高達 11 例（漏判率 26.2%），絕對不宜單獨使用。"),
        ("DT 單樹漏判較多", "各 10 特徵組皆漏判 7 例，All 漏判 4 例，顯示單棵決策樹不穩定。"),
    ], font_size=12.5, space_after=12)

    # =========================================================================
    # Slide 9: 跨模型一致性檢驗
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s, PEACH_BG)
    add_header(s, "Cross-Model Consistency Check", "檢驗特徵分組優劣排序是否跨 LR、DT、RF 三種分類器保持一致", page_num=9)
    add_card(s, 0.55, 1.18, 12.23, 4.90, fill_color=WHITE)
    add_picture_fitted(s, FIG_DIR / "fig3_cross_model_comparison.png", 0.70, 1.28, 11.93, 4.70)
    add_banner(s, "三種分類器一致呈現 All ≈ Worst > Mean >> SE；整合／線性模型搭配 Worst 可兼顧高 AUC 與低 FN")

    # =========================================================================
    # Slide 10: 特徵重要性與文獻對照
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s, PEACH_BG)
    add_header(s, "Feature Importance Analysis vs. Zhu et al. (2025)", "分析 All 組（30 特徵）關鍵預測因子，直接驗證文獻 SHAP 發現", page_num=10)
    add_card(s, 0.55, 1.18, 12.23, 4.90, fill_color=WHITE)
    add_picture_fitted(s, FIG_DIR / "fig4_feature_importance.png", 0.70, 1.28, 11.93, 4.70)
    add_banner(s, "RF 前 5 名中有 4 項屬 Worst（perimeter / area / concave points / radius），高度呼應 Zhu et al. SHAP 前 3 名", font_size=13.5)

    # =========================================================================
    # Slide 11: 10 組隨機種子敏感度分析
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s, PEACH_BG)
    add_header(s, "Sensitivity Analysis: 10 Random Stratified Splits", "針對單一 train-test split 限制，重複 10 組隨機種子驗證結論穩健性", page_num=11)
    add_card(s, 0.55, 1.18, 12.23, 4.25, fill_color=WHITE)
    add_picture_fitted(s, FIG_DIR / "fig5_seed_sensitivity.png", 0.70, 1.25, 11.93, 4.10)

    # 底部 3 摘要卡片
    sens_notes = [
        ("LR (10-Seed Avg)", "All AUC 0.9960 (FN 1.8) vs. Worst 0.9919 (FN 2.3)；SE 僅 0.9500 (FN 9.2)"),
        ("RF (10-Seed Avg)", "Worst 與 All 平均 AUC 完全打平 (0.9887)、平均 FN 同為 3.4，且 Worst 更穩"),
        ("DT (10-Seed Avg)", "Worst 平均 AUC 0.9269 略勝 All (0.9238)；SE 暴跌至 0.8352 (FN 8.3)"),
    ]
    for i, (t, desc) in enumerate(sens_notes):
        left = 0.55 + i * 4.18
        add_card(s, left, 5.62, 3.88, 1.28, fill_color=NAVY if i == 1 else WHITE, border_color=NAVY if i == 1 else BORDER_GRAY)
        tb = s.shapes.add_textbox(Inches(left + 0.16), Inches(5.72), Inches(3.56), Inches(1.08))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = t
        p.font.name = FONT_NAME
        p.font.size = Pt(12.5)
        p.font.bold = True
        p.font.color.rgb = GOLD_LIGHT if i == 1 else NAVY
        p2 = tf.add_paragraph()
        p2.text = desc
        p2.font.name = FONT_NAME
        p2.font.size = Pt(10.8)
        p2.font.color.rgb = WHITE if i == 1 else TEXT_DARK
        p2.space_before = Pt(4)

    # =========================================================================
    # Slide 12: 討論與研究限制
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s, PEACH_BG)
    add_header(s, "Discussion & Limitations", "直接回答研究問題 RQ1 & RQ2，並誠實檢視實驗限制與臨床延伸方向", page_num=12)

    # 左：回答 RQ1 & RQ2
    add_card(s, 0.55, 1.25, 6.00, 5.60, fill_color=WHITE)
    tb = s.shapes.add_textbox(Inches(0.80), Inches(1.42), Inches(5.50), Inches(0.45))
    p = tb.text_frame.paragraphs[0]
    p.text = "研究問題回應（RQ1 & RQ2）"
    p.font.name = FONT_NAME
    p.font.size = Pt(17)
    p.font.bold = True
    p.font.color.rgb = NAVY

    add_bullets(s, 0.80, 2.02, 5.50, 4.65, [
        ("RQ1｜Worst 保留 >99% 判別資訊", "捕捉最極端異常細胞核形態，與病理醫師判讀邏輯一致；10 組切分下 RF 與 All 完全打平，LR 差距僅 0.004。"),
        ("RQ2｜10 特徵 vs. 30 特徵取捨", "Worst 減少 66.7% 特徵數卻維持甚至提升安全性（主實驗 LR FN 3→1）；Mean 易稀釋極端訊號；SE 漏判過高不可單用。"),
        ("與 Zhu et al. (2025) 對照", "簡潔的 LR + 10 Worst 特徵即可達 99.12% Acc、0.9970 AUC、FN=1，顯示具物理意義之特徵分組比堆疊複雜模型更兼顧可解釋性。"),
    ], font_size=13, space_after=14)

    # 右：研究限制與未來方向
    add_card(s, 6.78, 1.25, 6.00, 5.60, fill_color=WHITE)
    tb2 = s.shapes.add_textbox(Inches(7.03), Inches(1.42), Inches(5.50), Inches(0.45))
    p2 = tb2.text_frame.paragraphs[0]
    p2.text = "研究限制與未來工作（Limitations）"
    p2.font.name = FONT_NAME
    p2.font.size = Pt(17)
    p2.font.bold = True
    p2.font.color.rgb = CORAL

    add_bullets(s, 7.03, 2.02, 5.50, 4.65, [
        ("單一資料集與樣本數限制", "僅使用單一機構 569 筆 WDBC 資料，缺乏跨醫院／跨設備外部驗證集。"),
        ("固定超參數設定", "為隔離特徵分組效應而採用固定參數，未針對 DT 樹深或正則化係數調參。"),
        ("決策閾值未依臨床成本校準", "採預設 0.50 閾值；未來可結合成本敏感學習與閾值微調，將惡性 FN 壓低至近乎 0。"),
        ("進階特徵子集探索", "未來可測試 Worst + 少數互補特徵，探索更精簡之臨床輔助指標組合。"),
    ], font_size=13, space_after=12)

    # =========================================================================
    # Slide 13: 結論與組員分工
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s, PEACH_BG)
    add_header(s, "Conclusion & Team Contribution", "研究總結與期末專題分工", page_num=13)

    add_card(s, 0.55, 1.22, 12.23, 2.55, fill_color=WHITE)
    tb = s.shapes.add_textbox(Inches(0.80), Inches(1.38), Inches(11.7), Inches(0.40))
    p = tb.text_frame.paragraphs[0]
    p.text = "核心結論（Take-Home Messages）"
    p.font.name = FONT_NAME
    p.font.size = Pt(16.5)
    p.font.bold = True
    p.font.color.rgb = NAVY

    add_bullets(s, 0.80, 1.88, 11.7, 1.80, [
        ("跨模型一致排序", "在 LR、DT、RF 與 10 組分層切分下，特徵分組效能一致呈現 All ≈ Worst > Mean >> SE。"),
        ("精簡且安全的替代方案", "僅用 10 項 Worst 特徵即可減少 66.7% 維度，並於 LR 達成 0.9970 AUC 與全場最低惡性漏判（FN = 1）。"),
        ("臨床實務警示", "SE 特徵組雖具一定特異度，但惡性漏判率過高（LR 達 26.2%），臨床輔助診斷必須將 Sensitivity 與 FN 列為核心指標。"),
    ], font_size=13.5, space_after=8)

    # 分工表
    tbl_shape = s.shapes.add_table(4, 3, Inches(0.55), Inches(4.05), Inches(12.23), Inches(2.75))
    tbl = tbl_shape.table
    tbl.columns[0].width = Inches(2.4)
    tbl.columns[1].width = Inches(1.8)
    tbl.columns[2].width = Inches(8.03)
    for c, h in enumerate(["組員姓名", "貢獻比例", "負責事項"]):
        style_cell(tbl.cell(0, c), h, font_size=13, bold=True, color=WHITE, bg_color=NAVY)
    team = [
        ("范哲豪", "33.3%", "文獻回顧與方法整理（Zhu et al., 2025 背景與研究缺口分析）"),
        ("徐柏安", "33.3%", "參考論文結果與特徵重要性對照分析、臨床討論撰寫"),
        ("賴瑞宗", "33.3%", "專題實驗設計、Python 實作與 12 組合驗證、圖表與報告整合"),
    ]
    for r_i, row in enumerate(team, start=1):
        bg = SOFT_BLUE if r_i % 2 == 0 else WHITE
        for c_i, val in enumerate(row):
            style_cell(tbl.cell(r_i, c_i), val, font_size=12.5, bold=(c_i == 0), color=TEXT_DARK,
                       bg_color=bg, align=PP_ALIGN.CENTER if c_i < 2 else PP_ALIGN.LEFT)

    # =========================================================================
    # Slide 14: Thank You
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s, NAVY)
    top_accent = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.16))
    top_accent.fill.solid()
    top_accent.fill.fore_color.rgb = CORAL
    top_accent.line.fill.background()

    tb = s.shapes.add_textbox(Inches(1.0), Inches(2.65), Inches(11.33), Inches(1.5))
    tf = tb.text_frame
    p = tf.paragraphs[0]
    p.text = "Thank You for Listening!"
    p.alignment = PP_ALIGN.CENTER
    p.font.name = FONT_NAME
    p.font.size = Pt(42)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = "Q & A  |  細胞核特徵分組對乳癌良惡性分類效能之影響（UCI WDBC）"
    p2.alignment = PP_ALIGN.CENTER
    p2.font.name = FONT_NAME
    p2.font.size = Pt(16)
    p2.font.color.rgb = GOLD_LIGHT
    p2.space_before = Pt(18)

    prs.save(str(PPTX_PATH))
    print(f"PPTX generated successfully: {PPTX_PATH} ({PPTX_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_deck()
