"""Figure 1 redrawn at print size: 17 cm wide, all text 10 pt, no panel letters, no outer frame."""
import re, sys
from pptx import Presentation
from pptx.util import Cm, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from lxml import etree

W, H = 17.1, 9.75
prs = Presentation(); prs.slide_width = Cm(W); prs.slide_height = Cm(H)
s = prs.slides.add_slide(prs.slide_layouts[6])
FONT = 'Arial'; FS = 10
INK = RGBColor(0x1F, 0x2A, 0x3C)
PAL = {
    'blue':   (RGBColor(0xE8, 0xEE, 0xF7), RGBColor(0x4A, 0x5A, 0x7A)),
    'yellow': (RGBColor(0xFF, 0xF2, 0xCC), RGBColor(0xC9, 0x9A, 0x00)),
    'green':  (RGBColor(0xD5, 0xF0, 0xE8), RGBColor(0x2E, 0x8B, 0x74)),
    'red':    (RGBColor(0xFA, 0xD9, 0xCF), RGBColor(0xC9, 0x4A, 0x2E)),
    'white':  (RGBColor(0xFF, 0xFF, 0xFF), RGBColor(0x4A, 0x5A, 0x7A)),
}

def add_runs(par, text, bold=False, italic=False, color=INK):
    for piece in re.split(r'(_\{[^}]*\})', text):
        if not piece: continue
        sub = piece.startswith('_{')
        r = par.add_run(); r.text = piece[2:-1] if sub else piece
        f = r.font; f.name = FONT; f.size = Pt(FS); f.bold = bold; f.italic = italic; f.color.rgb = color
        if sub: r._r.get_or_add_rPr().set('baseline', '-25000')

def box(x, y, w, h, lines, kind='blue', lw=1.0):
    fill, line = PAL[kind]
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Cm(x), Cm(y), Cm(w), Cm(h))
    sh.adjustments[0] = 0.08
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = line; sh.line.width = Pt(lw)
    sh.shadow.inherit = False
    tf = sh.text_frame; tf.word_wrap = True
    for m in ('margin_left', 'margin_right'): setattr(tf, m, Cm(0.08))
    tf.margin_top = tf.margin_bottom = Cm(0.03); tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER; p.space_after = Pt(0); p.space_before = Pt(0)
        add_runs(p, ln, bold=(i == 0))
    return sh

def label(x, y, w, text, bold=False, italic=False, align=PP_ALIGN.LEFT, color=INK):
    tb = s.shapes.add_textbox(Cm(x), Cm(y), Cm(w), Cm(0.5))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]; p.alignment = align; add_runs(p, text, bold=bold, italic=italic, color=color)
    return tb

def arrow(x1, y1, x2, y2, head=True, color=INK):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Cm(x1), Cm(y1), Cm(x2), Cm(y2))
    c.line.color.rgb = color; c.line.width = Pt(1.0)
    if head:
        ln = c.line._get_or_add_ln()
        te = etree.SubElement(ln, qn('a:tailEnd')); te.set('type', 'triangle'); te.set('w', 'med'); te.set('len', 'med')
    return c

def dot(x, y, r=0.07):
    d = s.shapes.add_shape(MSO_SHAPE.OVAL, Cm(x - r), Cm(y - r), Cm(2 * r), Cm(2 * r))
    d.fill.solid(); d.fill.fore_color.rgb = INK; d.line.fill.background()

# ── Row 1: feature extractor ───────────────────────────────────────────
label(0, 0.0, 6, 'Feature extractor', bold=True, color=RGBColor(0x4A, 0x5A, 0x7A))
Y1, H1, BW, GAP = 0.55, 1.75, 2.5, 0.4
row1 = [
    (['Input crop', 'from D_{1} or D_{2}'], 'blue'),
    (['ViT-B/16', 'IN-21k → 1k', 'CLS + GeM'], 'blue'),
    (['Fusion', 'concat, linear', '→ 768-D'], 'blue'),
    (['H-SIE', '+ α_{cam}E_{cam}', '+ α_{scene}E_{scene}'], 'yellow'),
    (['BNNeck', 'dropout 0.2'], 'blue'),
    (['Embedding', 'L2-normalized'], 'blue'),
]
xs = [i * (BW + GAP) for i in range(6)]
for (lines, kind), x in zip(row1, xs):
    box(x, Y1, BW, H1, lines, kind, lw=1.5 if kind == 'yellow' else 1.0)
ym = Y1 + H1 / 2
for i in range(5):
    arrow(xs[i] + BW, ym, xs[i + 1], ym)
# camera / scene inputs to H-SIE
hx = xs[3]
label(hx - 0.25, 2.85, 1.65, 'camera', align=PP_ALIGN.CENTER)
label(hx + 1.1, 2.85, 1.65, 'scene', align=PP_ALIGN.CENTER)
arrow(hx + 0.575, 2.8, hx + 0.575, Y1 + H1)
arrow(hx + 1.925, 2.8, hx + 1.925, Y1 + H1)

# ── Row 2 headers ─────────────────────────────────────────────────────
Y2 = 4.75
label(0, 4.15, 8, 'CDA loss (two source datasets)', bold=True, color=PAL['green'][1])
label(8.6, 4.15, 2.7, 'Training loss', bold=True, color=RGBColor(0x4A, 0x5A, 0x7A))
label(13.0, 4.15, 4, 'Inference', bold=True, color=PAL['red'][1])

# CDA group
box(0, 5.55, 2.2, 2.5, ['Joint batch', '½ D_{1} + ½ D_{2}', 'pre-BN f'], 'green')
lx, lw_ = 2.65, 2.75
lb = [(4.75, ['L_{cam}', 'cross-camera']), (5.95, ['L_{dataset}', 'mean alignment']), (7.15, ['L_{norm}', 'norm balance'])]
for y, lines in lb:
    box(lx, y, lw_, 0.95, lines, 'green')
    arrow(2.2, 6.8, lx, y + 0.475)
box(5.85, 5.55, 2.25, 2.5, ['L_{CDA}', 'γ_{1} = γ_{2} = 0.1', 'γ_{3} = 0.05'], 'green', lw=1.5)
for y, _ in lb:
    arrow(lx + lw_, y + 0.475, 5.85, 6.8)

# training objective
TX, TW = 8.6, 3.9
box(TX, 4.75, TW, 1.75, ['L_{std}', 'CosFace + 1.5 L_{tri}', '+ 0.5 L_{cir} + 0.5 L_{cdcl-fast}'], 'blue')
box(TX, 7.05, TW, 1.2, ['L = L_{std} + λ_{cda} L_{CDA}', 'λ_{cda} = 1.0 (joint runs)'], 'blue')
arrow(TX + TW / 2, 6.5, TX + TW / 2, 7.05)
arrow(8.1, 6.8, TX, 7.65)

# pre-BN branch: between H-SIE and BNNeck
px = xs[3] + BW + GAP / 2
dot(px, ym)
arrow(px, ym, px, 4.0, head=False)
arrow(px, 4.0, 1.1, 4.0, head=False)
arrow(1.1, 4.0, 1.1, 5.55)
arrow(px, 4.0, px, 4.75)
label(px - 1.35, 3.45, 1.25, 'pre-BN', italic=True, align=PP_ALIGN.RIGHT)
# post-BN from BNNeck
bx = xs[4] + BW / 2
arrow(bx, Y1 + H1, bx, 4.4, head=False)
arrow(bx, 4.4, TX + TW - 0.3, 4.4, head=False)
arrow(TX + TW - 0.3, 4.4, TX + TW - 0.3, 4.75)
label(bx + 0.12, 3.05, 2.75, 'post-BN (CosFace)', italic=True)

# inference
IX, IW = 13.0, 4.0
ex = xs[5] + BW / 2
arrow(ex, Y1 + H1, ex, 4.75)
box(IX, 4.75, IW, 1.35, ['Post-processing', 'AQE → re-ranking', 'test time only'], 'blue')
box(IX, 6.45, IW, 0.85, ['Evaluation', 'mAP, Rank-1'], 'blue')
box(IX, 7.65, IW, 1.0, ['Retention R', 'R = Δ_{cross} / Δ_{in}'], 'red', lw=1.5)
arrow(IX + IW / 2, 6.1, IX + IW / 2, 6.45)
arrow(IX + IW / 2, 7.3, IX + IW / 2, 7.65)

# legend
for i, (kind, text) in enumerate([('yellow', 'Hierarchical SIE'), ('green', 'CDA loss'), ('red', 'Retention metric')]):
    x0 = i * 4.2
    sw = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Cm(x0), Cm(9.15), Cm(0.5), Cm(0.4))
    sw.fill.solid(); sw.fill.fore_color.rgb = PAL[kind][0]; sw.line.color.rgb = PAL[kind][1]; sw.line.width = Pt(1.25)
    label(x0 + 0.65, 9.17, 3.4, text)

prs.save(sys.argv[1] if len(sys.argv) > 1 else 'Figure1_print.pptx')
print('saved')
