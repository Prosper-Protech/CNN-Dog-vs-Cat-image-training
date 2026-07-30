"""
Multi-Format Exporters Module.
Exports OCR extracted and user-edited document text into DOCX, PDF, TXT, HTML, MD, and JSON formats.
Supports both HTML (from rich-text Quill editor) and Markdown input formats.
"""

import os
import json
import time
import markdown
from bs4 import BeautifulSoup
from docx import Document
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer


def _normalize_content_to_soup(input_content: str) -> BeautifulSoup:
    """
    Normalizes input text (HTML or Markdown) into a BeautifulSoup document.
    """
    if "<p>" in input_content or "<h1>" in input_content or "<h2>" in input_content or "<br>" in input_content:
        # Input is HTML
        return BeautifulSoup(input_content, "html.parser")
    else:
        # Input is Markdown, convert to HTML first
        html = markdown.markdown(input_content)
        return BeautifulSoup(html, "html.parser")


def export_to_docx(input_content: str, output_path: str):
    """
    Exports content (Markdown or HTML) to a styled Word Document (.docx).
    """
    doc = Document()
    soup = _normalize_content_to_soup(input_content)

    for element in soup.children:
        if not hasattr(element, "name") or element.name is None:
            text = str(element).strip()
            if text:
                doc.add_paragraph(text)
            continue

        name = element.name.lower()
        text = element.text.strip()
        if not text and name not in ["br", "hr"]:
            continue

        if name in ["h1", "h2", "h3"]:
            level = int(name[1])
            doc.add_heading(text, level=level)
        elif name in ["ul", "ol"]:
            for li in element.find_all("li", recursive=False):
                li_text = li.text.strip()
                if li_text:
                    doc.add_paragraph(li_text, style='List Bullet')
        elif name == "p":
            doc.add_paragraph(text)
        elif name == "blockquote":
            p = doc.add_paragraph(text)
            p.style = 'Quote' if 'Quote' in doc.styles else 'Normal'
        else:
            doc.add_paragraph(text)

    doc.save(output_path)


def export_to_pdf(input_content: str, output_path: str):
    """
    Exports content to a PDF document using ReportLab.
    """
    doc = SimpleDocTemplate(
        output_path,
        pagesize=letter,
        rightMargin=54,
        leftMargin=54,
        topMargin=54,
        bottomMargin=54
    )
    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontSize=18,
        leading=22,
        spaceAfter=12
    )
    h2_style = ParagraphStyle(
        'DocHeading2',
        parent=styles['Heading2'],
        fontSize=14,
        leading=18,
        spaceBefore=10,
        spaceAfter=6
    )
    normal_style = ParagraphStyle(
        'DocNormal',
        parent=styles['Normal'],
        fontSize=11,
        leading=15,
        spaceAfter=8
    )

    story = []
    soup = _normalize_content_to_soup(input_content)

    for element in soup.children:
        if not hasattr(element, "name") or element.name is None:
            text = str(element).strip()
            if text:
                story.append(Paragraph(text, normal_style))
            continue

        name = element.name.lower()
        text = element.text.strip()
        if not text:
            continue

        if name == "h1":
            story.append(Paragraph(text, title_style))
            story.append(Spacer(1, 6))
        elif name in ["h2", "h3"]:
            story.append(Paragraph(text, h2_style))
            story.append(Spacer(1, 4))
        elif name in ["ul", "ol"]:
            for li in element.find_all("li", recursive=False):
                li_text = li.text.strip()
                if li_text:
                    story.append(Paragraph(f"• {li_text}", normal_style))
        elif name == "p":
            story.append(Paragraph(text, normal_style))
        else:
            story.append(Paragraph(text, normal_style))

    if not story:
        story.append(Paragraph("(Empty document)", normal_style))

    doc.build(story)


def export_to_html(input_content: str, output_path: str):
    """
    Exports content to standalone styled HTML document.
    """
    soup = _normalize_content_to_soup(input_content)
    body_content = str(soup)

    styled_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>OCR Document Export</title>
    <style>
        body {{
            font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
            max-width: 800px;
            margin: 40px auto;
            padding: 20px;
            color: #1e293b;
            line-height: 1.6;
            background-color: #f8fafc;
        }}
        .document-container {{
            background: #ffffff;
            padding: 40px;
            border-radius: 8px;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        }}
        h1, h2, h3 {{ color: #0f172a; margin-top: 1.5em; }}
        p {{ margin-bottom: 1em; }}
        ul, ol {{ padding-left: 20px; margin-bottom: 1em; }}
        li {{ margin-bottom: 0.25em; }}
    </style>
</head>
<body>
    <div class="document-container">
        {body_content}
    </div>
</body>
</html>"""

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(styled_html)


def export_to_txt(input_content: str, output_path: str):
    """
    Exports content to clean plain text.
    """
    soup = _normalize_content_to_soup(input_content)
    plain_text = soup.get_text(separator="\n\n").strip()

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(plain_text)


def export_to_markdown(input_content: str, output_path: str):
    """
    Exports content to Markdown format.
    """
    soup = _normalize_content_to_soup(input_content)
    # If input was already plain markdown or HTML, produce clean text representation
    lines = []
    for elem in soup.children:
        if not hasattr(elem, "name") or elem.name is None:
            t = str(elem).strip()
            if t:
                lines.append(t)
            continue
        name = elem.name.lower()
        t = elem.text.strip()
        if not t:
            continue
        if name == "h1":
            lines.append(f"# {t}\n")
        elif name == "h2":
            lines.append(f"## {t}\n")
        elif name == "h3":
            lines.append(f"### {t}\n")
        elif name in ["ul", "ol"]:
            for li in elem.find_all("li"):
                lines.append(f"- {li.text.strip()}")
            lines.append("")
        else:
            lines.append(f"{t}\n")

    md_text = "\n".join(lines).strip()
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(md_text)


def export_to_json(input_content: str, output_path: str, raw_data: list = None, metadata: dict = None):
    """
    Exports OCR content and structured metadata to JSON.
    """
    soup = _normalize_content_to_soup(input_content)
    plain_text = soup.get_text(separator="\n").strip()

    paragraphs = [p.text.strip() for p in soup.find_all("p") if p.text.strip()]
    if not paragraphs:
        paragraphs = [line for line in plain_text.split("\n") if line.strip()]

    payload = {
        "export_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "full_text": plain_text,
        "paragraphs": paragraphs,
        "metrics": {
            "character_count": len(plain_text),
            "word_count": len(plain_text.split()),
            "paragraph_count": len(paragraphs),
        },
        "raw_elements": raw_data if raw_data is not None else [],
        "metadata": metadata or {}
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
