"""Build presentation/On-Device_ETL_Assistant.pptx.

    python presentation/build_deck.py

Design: one palette on every slide. A solid indigo band with a white title across the top of each slide, content on
white below. Only standard python-pptx shapes are used (no copied XML), so PowerPoint opens the file without repair.

Numbers come from the repo: Testing Data/score_base.json and score_model.json (evaluation charts), the training curves
in plots/training_curves.png, and one exact record from Training Data/dataset_101.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "presentation" / "assets"
OUT = ROOT / "presentation" / "Data_Pipeline_Assistant.pptx"

# One palette for every slide. The accent is the indigo already used in the training and evaluation charts
# (plots/*.png), so charts, images and slides share the same colours.
NAVY = RGBColor(0x31, 0x2E, 0x81)       # deep indigo: the band, strong cards, the fine-tuned chart
STEEL = RGBColor(0x4F, 0x46, 0xE5)      # indigo: small labels and arrows (the charts' "training" colour)
SKY = RGBColor(0xE0, 0xE7, 0xFF)        # light indigo: cards
PAPER = RGBColor(0xFF, 0xFF, 0xFF)
INK = RGBColor(0x11, 0x18, 0x27)
MUTED = RGBColor(0x4B, 0x55, 0x63)
GRAY = RGBColor(0x9C, 0xA3, 0xAF)       # the base model in the charts
CODE_BG = RGBColor(0x1E, 0x1B, 0x4B)    # darkest indigo, for the training example
CODE_FG = RGBColor(0xEE, 0xF2, 0xFF)
CODE_KEY = RGBColor(0xA5, 0xB4, 0xFC)
FONT = "Aptos"
FONT_DISPLAY = "Aptos Display"
MONO = "Consolas"

W, H = Emu(12192000), Emu(6858000)      # exactly 16:9
MX = Inches(0.8)
BAND_H = Inches(1.55)                   # band height on content slides
BODY_TOP = BAND_H + Inches(0.45)


def add_band(slide, height=None, full=False):
    """A solid indigo band across the top (or the whole slide), made of plain rectangles."""
    h = H if full else (height or BAND_H)
    band = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, int(W), int(h))
    band.fill.solid()
    band.fill.fore_color.rgb = NAVY
    band.line.fill.background()
    band.shadow.inherit = False
    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, int(Inches(0.22)), int(h))
    strip.fill.solid()
    strip.fill.fore_color.rgb = STEEL
    strip.line.fill.background()
    strip.shadow.inherit = False


# --- text helpers -----------------------------------------------------------------------------------------------
def _style(run, size, color=INK, bold=False, mono=False, display=False):
    run.font.name = MONO if mono else (FONT_DISPLAY if display else FONT)
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def text(slide, x, y, w, h, value, size=20, color=INK, bold=False, align=PP_ALIGN.LEFT, mono=False,
         anchor=MSO_ANCHOR.TOP, spacing=1.1, display=False, gap=6):
    box = slide.shapes.add_textbox(int(x), int(y), int(w), int(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    lines = value if isinstance(value, list) else [value]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        p.space_after = Pt(gap)
        runs = line if isinstance(line, list) else [line]
        for r in runs:
            s, opt = (r, {}) if isinstance(r, str) else r
            run = p.add_run()
            run.text = s
            _style(run, opt.get("size", size), opt.get("color", color), opt.get("bold", bold), opt.get("mono", mono),
                   opt.get("display", display))
    return box


def rect(slide, x, y, w, h, fill=SKY, rounded=True):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                                 int(x), int(y), int(w), int(h))
    if rounded:
        shp.adjustments[0] = 0.07
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def arrow(slide, x, y, w, color=GRAY):
    shp = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, int(x), int(y), int(w), int(Inches(0.36)))
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def new_slide(prs, notes=""):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = PAPER
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def content_slide(prs, title, notes=""):
    s = new_slide(prs, notes)
    add_band(s)
    text(s, Inches(1.25), Inches(0.35), W - Inches(2.2), BAND_H - Inches(0.5), title, size=36, bold=True, color=PAPER,
         anchor=MSO_ANCHOR.MIDDLE, display=True)
    return s


def card(slide, x, y, w, h, title, body, strong=False, title_size=22, body_size=17):
    rect(slide, x, y, w, h, fill=NAVY if strong else SKY)
    text(slide, x + Inches(0.35), y + Inches(0.32), w - Inches(0.7), Inches(0.9), title, size=title_size, bold=True,
         color=PAPER if strong else NAVY, display=True)
    text(slide, x + Inches(0.35), y + Inches(1.25), w - Inches(0.7), h - Inches(1.4), body, size=body_size,
         color=PAPER if strong else MUTED)


def picture(slide, path, x, y, max_w, max_h, center=True):
    """Add an image scaled to fit (max_w x max_h), centred in that box."""
    from PIL import Image
    iw, ih = Image.open(path).size
    scale = min(max_w / iw, max_h / ih)
    w, h = int(iw * scale), int(ih * scale)
    px = x + (max_w - w) // 2 if center else x
    py = y + (max_h - h) // 2 if center else y
    return slide.shapes.add_picture(str(path), int(px), int(py), width=w, height=h)


# --- charts -----------------------------------------------------------------------------------------------------
def accuracy_chart(slide, summary, x, y, w, h, title, color):
    labels = [("Overall", None), ("Patch", "patch"), ("Formula", "derive_column"), ("Inspect", "inspection"),
              ("Clarify", "clarification"), ("Refuse", "refusal")]
    cd = CategoryChartData()
    cd.categories = [lab for lab, _ in labels]
    cd.add_series("Correct", [summary["overall"]["accuracy"] if k is None else summary["by_intent"][k]["accuracy"]
                              for _, k in labels])
    ch = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, int(x), int(y), int(w), int(h), cd).chart
    ch.has_legend = False
    ch.has_title = True
    ch.chart_title.text_frame.text = title
    _style(ch.chart_title.text_frame.paragraphs[0].runs[0], 20, NAVY, bold=True, display=True)
    plot = ch.plots[0]
    plot.gap_width = 55
    ser = plot.series[0]
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = color
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = "0%"
    dl.number_format_is_linked = False
    dl.font.size = Pt(14)
    dl.font.bold = True
    dl.font.color.rgb = INK
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    va = ch.value_axis
    va.minimum_scale, va.maximum_scale = 0, 1.15
    va.major_unit = 0.25
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xE5, 0xE9, 0xEF)
    va.tick_labels.number_format = "0%"
    va.tick_labels.number_format_is_linked = False
    va.tick_labels.font.size = Pt(12)
    va.tick_labels.font.color.rgb = MUTED
    va.format.line.fill.background()
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(13)
    ca.tick_labels.font.color.rgb = INK
    ca.format.line.color.rgb = RGBColor(0xD1, 0xD5, 0xDB)
    return ch


# --- the training example ----------------------------------------------------------------------------------------
def training_record(dataset="dataset_101", startswith="Remove all entries with an empty or null reading"):
    """The exact chat record the trainer builds for one verified example (training/train_lora.load_jsonl_dataset)."""
    sys.path.insert(0, str(ROOT))
    from training.train_lora import load_jsonl_dataset
    for r in load_jsonl_dataset(str(ROOT / "Training Data")):
        user = json.loads(r["messages"][1]["content"])
        if user["dataset_id"] == dataset and user["request"].startswith(startswith):
            return r["messages"]
    raise SystemExit(f"training example not found in {dataset}")


def pretty_input(user_json: str) -> list:
    """The user message, unchanged except for line breaks: one column per line, values on a second line."""
    u = json.loads(user_json)
    lines = ["{", f'  "dataset_id": "{u["dataset_id"]}",', '  "schema": [']
    for i, col in enumerate(u["schema"]):
        comma = "," if i < len(u["schema"]) - 1 else ""
        lines.append(f'    {{"name": {json.dumps(col["name"])}, "dtype": {json.dumps(col["dtype"])},')
        lines.append(f'     "sample_values": {json.dumps(col["sample_values"], ensure_ascii=False)}}}{comma}')
    lines += ["  ],", f'  "request": {json.dumps(u["request"], ensure_ascii=False)}', "}"]
    return lines


def pretty_output(assistant_json: str) -> list:
    """The assistant message, unchanged except for line breaks."""
    a = json.loads(assistant_json)
    params = a["op"]["params"]
    lines = ["{", f'  "kind": "{a["kind"]}",', '  "op": {', f'    "op_type": "{a["op"]["op_type"]}",', '    "params": {']
    keys = list(params)
    for i, k in enumerate(keys):
        lines.append(f'      "{k}": {json.dumps(params[k])}' + ("," if i < len(keys) - 1 else ""))
    lines += ["    }", "  }", "}"]
    return lines


def code(slide, x, y, w, h, lines, size=12, label=None):
    rect(slide, x, y, w, h, fill=CODE_BG)
    top = y + Inches(0.25)
    if label:
        text(slide, x + Inches(0.3), top, w - Inches(0.6), Inches(0.35), label, size=13, bold=True, color=CODE_KEY)
        top += Inches(0.45)
    text(slide, x + Inches(0.3), top, w - Inches(0.6), y + h - top - Inches(0.2), lines, size=size, color=CODE_FG,
         mono=True, spacing=1.0, gap=1)


# --- deck -------------------------------------------------------------------------------------------------------
def build() -> Presentation:
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    # Exact 16:9, as PowerPoint writes it (python-pptx's template says 4:3, which no longer matches the new size)
    size = prs.part._element.find("{http://schemas.openxmlformats.org/presentationml/2006/main}sldSz")
    size.attrib.pop("type", None)
    base = json.loads((ROOT / "Testing Data" / "score_base.json").read_text(encoding="utf-8"))["summary"]
    tuned = json.loads((ROOT / "Testing Data" / "score_model.json").read_text(encoding="utf-8"))["summary"]

    # 1. Title ------------------------------------------------------------------------------------------------------
    s = new_slide(prs, "Introduce the project.")
    add_band(s, full=True)
    text(s, Inches(1.45), Inches(2.3), Inches(10.5), Inches(1.5), "Data Pipeline Assistant", size=60, bold=True,
         color=PAPER, display=True, anchor=MSO_ANCHOR.BOTTOM)
    text(s, Inches(1.45), Inches(4.0), Inches(10.5), Inches(0.6), "Eric Zeng", size=26, color=SKY)

    # 2. Motivation -------------------------------------------------------------------------------------------------
    s = content_slide(prs, "Why I built this",
                      "AI models now run on phones and laptops, and LoRA makes them cheap to specialise. "
                      "Data cleaning is repetitive, so that is where a local assistant helps.")
    cw = (W - 2 * MX - Inches(0.6)) / 3
    items = [("On-device AI", "Small AI models now run on phones and laptops. Private, offline, and free per use."),
             ("Cleaning is repetitive", "Nulls, duplicates, casing, dates, units. Easy to describe, slow to do by hand."),
             ("A local assistant", "Describe the change in natural language. The app validates and makes the changes "
                                   "for you.")]
    for i, (t, b) in enumerate(items):
        card(s, MX + i * (cw + Inches(0.3)), BODY_TOP + Inches(0.25), cw, Inches(3.6), t, b, strong=(i == 2))

    # 3. Architecture -----------------------------------------------------------------------------------------------
    s = content_slide(prs, "The model: Gemma 4 E2B",
                      "Gemma 4 E2B is an open model from Google, small enough for a laptop. LoRA fine-tunes it for "
                      "data cleaning, and it answers with one action.")
    steps = [("START", "Gemma 4 E2B", "a small open AI model from Google, built for laptops and phones"),
             ("SPECIALISE", "LoRA", "a small add-on to fine-tune the model"),
             ("ANSWER", "One action", "a single cleaning step, a formula, a question, or a refusal")]
    bw = Inches(3.45)
    gapw = (W - 2 * MX - 3 * bw) / 2
    for i, (k, t, b) in enumerate(steps):
        x = MX + i * (bw + gapw)
        strong = i == 1
        rect(s, x, BODY_TOP + Inches(0.35), bw, Inches(3.5), fill=NAVY if strong else SKY)
        text(s, x + Inches(0.35), BODY_TOP + Inches(0.7), bw - Inches(0.7), Inches(0.35), k, size=13, bold=True,
             color=SKY if strong else STEEL)
        text(s, x + Inches(0.35), BODY_TOP + Inches(1.1), bw - Inches(0.7), Inches(0.7), t, size=28, bold=True,
             color=PAPER if strong else NAVY, display=True)
        text(s, x + Inches(0.35), BODY_TOP + Inches(1.95), bw - Inches(0.7), Inches(1.7), b, size=17,
             color=PAPER if strong else MUTED)
        if i < 2:
            arrow(s, x + bw + Inches(0.1), BODY_TOP + Inches(1.9), gapw - Inches(0.2))

    # 4. LoRA (your diagram and source) -----------------------------------------------------------------------------
    s = content_slide(prs, "What is LoRA?",
                      "LoRA keeps the big model frozen and trains a small add-on next to it. Only the add-on is "
                      "trained, so it is fast and the file is small.")
    picture(s, ASSETS / "lora_diagram.png", MX, BODY_TOP + Inches(0.2), W - 2 * MX, Inches(3.6))
    text(s, MX, BODY_TOP + Inches(4.1), W - 2 * MX, Inches(0.5),
         [[("Base model 3.4 GB, frozen   ·   ", {"color": MUTED}), ("LoRA adapter 48 MB, the only part trained",
                                                                   {"color": NAVY, "bold": True})]],
         size=18, align=PP_ALIGN.CENTER)
    text(s, W - MX - Inches(4.5), H - Inches(0.6), Inches(4.5), Inches(0.35), "Source: https://gemma.ai/tuning/qlora/",
         size=12, color=GRAY, align=PP_ALIGN.RIGHT)

    # 5. A real training example ------------------------------------------------------------------------------------
    msgs = training_record()
    s = content_slide(prs, "A real training example",
                      "This is one exact record from the training set (Training Data/dataset_101), as the trainer "
                      "feeds it to the model. The input is the table's columns and four sample values each, plus the "
                      "request. The output is the answer the model learns to give. About 6,000 records like this, "
                      "all synthetic and each checked by running it.")
    left_w = Inches(7.3)
    code(s, MX, BODY_TOP, left_w, Inches(4.75), pretty_input(msgs[1]["content"]), size=12, label="INPUT")
    rx = MX + left_w + Inches(0.55)
    arrow(s, MX + left_w + Inches(0.1), BODY_TOP + Inches(2.2), Inches(0.35), color=STEEL)
    code(s, rx, BODY_TOP, W - rx - MX, Inches(4.75), pretty_output(msgs[2]["content"]), size=13, label="OUTPUT")

    # 6. Evaluation: base vs fine-tuned -----------------------------------------------------------------------------
    s = content_slide(prs, "Before and after fine-tuning",
                      f"Both models answered the same {tuned['overall']['n']:,} held-out test requests they never "
                      f"saw in training. Left: the base model. Right: the same model with the LoRA.")
    cw = (W - 2 * MX - Inches(0.4)) / 2
    ch_h = H - BODY_TOP - Inches(0.35)
    accuracy_chart(s, base, MX, BODY_TOP - Inches(0.1), cw, ch_h, "Base Gemma 4 E2B", GRAY)
    accuracy_chart(s, tuned, MX + cw + Inches(0.4), BODY_TOP - Inches(0.1), cw, ch_h, "Fine-tuned with LoRA", NAVY)

    # 7. Training metrics -------------------------------------------------------------------------------------------
    s = content_slide(prs, "Training progress",
                      "Loss is how wrong the model is, lower is better. Token accuracy is the share of each answer the "
                      "model predicts exactly right. Pink is the validation set, tables the model never trained on.")
    cw = (W - 2 * MX - Inches(0.4)) / 2
    ph = H - BODY_TOP - Inches(0.35)
    picture(s, ASSETS / "loss.png", MX, BODY_TOP - Inches(0.1), cw, ph)
    picture(s, ASSETS / "token_accuracy.png", MX + cw + Inches(0.4), BODY_TOP - Inches(0.1), cw, ph)

    # 8. Tools ------------------------------------------------------------------------------------------------------
    s = content_slide(prs, "Tools I used", "The tools I used to build this.")
    cw = (W - 2 * MX - Inches(0.6)) / 3
    tools = [("IBM Consulting Advantage", "Created plan for application include features, models, and UI"),
             ("IBM Bob", "AI coding assistant for development"),
             ("Claude Code", "The AI coding partner for model selection and training")]
    for i, (t, b) in enumerate(tools):
        card(s, MX + i * (cw + Inches(0.3)), BODY_TOP + Inches(0.25), cw, Inches(3.6), t, b)

    # 9. Demo -------------------------------------------------------------------------------------------------------
    s = new_slide(prs, "Live demo.")
    add_band(s, full=True)
    text(s, Inches(1.45), Inches(2.3), Inches(10.5), Inches(1.5), "Demo", size=60, bold=True, color=PAPER,
         display=True, anchor=MSO_ANCHOR.BOTTOM)
    return prs


def main() -> None:
    prs = build()
    prs.save(OUT)
    print(f"wrote {OUT} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
