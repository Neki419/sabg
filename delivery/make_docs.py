"""Render Russian PDF guides with screenshots from the synthetic demo."""

from html import escape
from pathlib import Path
import re
from time import monotonic, sleep

from PySide6.QtWidgets import QApplication
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate

from launcher import release_config
from sabg.gui.app import Window


ROOT = Path(__file__).resolve().parent
KIT = ROOT / "kit"
TEAL = colors.HexColor("#006c68")
INK = colors.HexColor("#152e44")
MUTED = colors.HexColor("#506b7e")
MARGIN = 18 * mm


def screenshots():
    app = QApplication([])
    app.setStyle("Fusion")
    window = Window(release_config())
    window.resize(1280, 780)
    window.show()
    window.open_run(KIT / "demo" / "reference")
    deadline = monotonic() + 30
    while window.job is not None and monotonic() < deadline:
        app.processEvents()
        sleep(0.01)
    if window.work.result is None:
        raise RuntimeError("The teaching series did not open")
    window.status.setText("Учебная серия · 4 снимка")
    app.processEvents()
    views = {"workspace.png": window.grab()}
    window.show_report()
    window.report.tabs.setCurrentIndex(1)
    app.processEvents()
    views["report.png"] = window.grab()
    window.close()
    return views


def register_fonts():
    system = Path("/usr/share/fonts/truetype/dejavu")
    for name, file in (("Body", "DejaVuSans.ttf"), ("Strong", "DejaVuSans-Bold.ttf"),
                       ("Code", "DejaVuSansMono.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(system / file)))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="Strong")


TITLE = ParagraphStyle("title", fontName="Strong", fontSize=24, leading=29, textColor=INK, spaceAfter=12)
SECTION = ParagraphStyle("section", fontName="Strong", fontSize=12, leading=16, textColor=TEAL,
                         spaceBefore=9, spaceAfter=4)
BODY = ParagraphStyle("body", fontName="Body", fontSize=10.2, leading=14.1, textColor=INK,
                      alignment=TA_LEFT, spaceAfter=6)
BULLET = ParagraphStyle("bullet", parent=BODY, leftIndent=13, firstLineIndent=-13, spaceAfter=4)
CAPTION = ParagraphStyle("caption", fontName="Body", fontSize=8, leading=11, textColor=MUTED,
                         spaceBefore=3, spaceAfter=3)


def inline(text):
    text = escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    return re.sub(r"`([^`]+)`", r'<font name="Code">\1</font>', text)


def margin_layout(canvas, doc):
    w, h = A4
    canvas.setStrokeColor(colors.HexColor("#d7e5e9"))
    canvas.line(MARGIN, h - 15*mm, w - MARGIN, h - 15*mm)
    canvas.line(MARGIN, 14*mm, w - MARGIN, 14*mm)
    canvas.setFont("Strong", 10)
    canvas.setFillColor(TEAL)
    canvas.drawString(MARGIN, h - 12*mm, "SABG")
    canvas.setFillColor(MUTED)
    canvas.setFont("Body", 8)
    canvas.drawRightString(w - MARGIN, h - 12*mm, "РУКОВОДСТВО · WINDOWS X64")
    canvas.drawString(MARGIN, 9.5*mm, "SABG 0.2.0 · Учебная серия")
    canvas.drawRightString(w - MARGIN, 9.5*mm, str(doc.page))


def render(name, views, scratch):
    source = (ROOT / "docs" / f"{name}.md").read_text(encoding="utf-8")
    flow = []
    for block in source.split("\n\n"):
        text = block.strip()
        if not text:
            continue
        if text == "---":
            flow.append(PageBreak())
        elif text.startswith("# "):
            flow.append(Paragraph(inline(text[2:]), TITLE))
        elif text.startswith("## "):
            flow.append(Paragraph(inline(text[3:]), SECTION))
        elif text.startswith("!["):
            caption, image_name = re.fullmatch(r"!\[(.+)\]\((.+)\)", text).groups()
            file = scratch / image_name
            shot = views[image_name]
            shot.save(str(file))
            width = A4[0] - 2 * MARGIN - 12
            flow.append(Image(str(file), width=width, height=width * shot.height() / shot.width()))
            flow.append(Paragraph(inline(caption), CAPTION))
        elif text.startswith("- "):
            for line in text.splitlines():
                flow.append(Paragraph("• " + inline(line[2:]), BULLET))
        else:
            flow.append(Paragraph(inline(" ".join(text.splitlines())), BODY))

    target = KIT / f"{name}.pdf"
    title = source.splitlines()[0][2:]
    SimpleDocTemplate(
        str(target), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=20*mm, bottomMargin=18*mm, title=title, author="SABG",
    ).build(flow, onFirstPage=margin_layout, onLaterPages=margin_layout)


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    register_fonts()
    views = screenshots()
    with TemporaryDirectory() as folder:
        for name in ("START", "GUIDE"):
            render(name, views, Path(folder))
