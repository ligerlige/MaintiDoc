"""Extract page-local evidence without calling models or the database."""
from dataclasses import dataclass
import re

import pymupdf as fitz


@dataclass
class Element:
    page: int
    kind: str
    text: str
    image: bytes | None = None


CAPTION = re.compile(
    r"^(figure|fig\.|schéma|table|tableau)\s+([\w.-]+)\s*[:.\-–—]",
    re.IGNORECASE,
)
HEADING = re.compile(r"^(?:\d+(?:\.\d+)*\s+[A-ZÀ-Ÿ]|References\b|Références\b)")


def table_text(table, caption):
    rows = [[re.sub(r"\s+", " ", value or "").strip() for value in row]
            for row in table.extract()]
    if not rows:
        return ""
    header = table.header
    if header.external and any(header.names):
        rows.insert(0, [name or "" for name in header.names])
    lines = [" | ".join(row) for row in rows if any(row)]
    return "\n".join(filter(None, [caption, *lines])) if len(lines) >= 2 else ""


def aligned_rows(page, clip):
    rows = []
    words = page.get_text("words", clip=clip)
    spans = [span for block in page.get_text("dict", clip=clip)["blocks"]
             for line in block.get("lines", []) for span in line["spans"]
             if span["flags"] & 1 and span["text"].strip().isdigit()]
    for x, y, right, _, word, *_ in sorted(words, key=lambda w: (w[1], w[0])):
        if not rows or y - rows[-1][0] > 3:
            rows.append((y, []))
        for span in spans:
            left, _, end, _ = span["bbox"]
            exponent = span["text"].strip()
            if x <= left + 1 and abs(right - end) < 1 and word.endswith(exponent):
                word = word[:-len(exponent)] + "^" + exponent
                break
        rows[-1][1].append((x, right, word))
    groups = []
    for _, row in rows:
        cells = []
        for x, right, word in sorted(row):
            if cells and x - cells[-1][1] < 8:
                left, _, previous = cells[-1]
                cells[-1] = (left, right, previous + " " + word)
            else:
                cells.append((x, right, word))
        groups.append(cells)
    if sum(len(row) >= 2 for row in groups) < 2:
        return ""
    # A complete row supplies horizontal anchors for sparse rows, so a
    # missing measurement does not shift the cells that follow it.
    complete = max(groups, key=len)
    centers = [(x + right) / 2 for x, right, _ in complete]
    result = []
    for row in groups:
        cells = [""] * len(centers)
        for x, right, word in row:
            mid = (x + right) / 2
            index = min(range(len(centers)), key=lambda i: abs(mid - centers[i]))
            for i, (left, right_center) in enumerate(zip(centers, centers[1:])):
                if (right_center - left >= 22 and abs(mid - (left + right_center) / 2) < 5
                        and abs(mid - centers[index]) > 9):
                    word += f" [colonnes {i + 1}?{i + 2}]"
                    index = i
                    break
            cells[index] = " ".join(filter(None, (cells[index], word)))
        result.append(" | ".join(cells))
    return "\n".join(result)


def extract_tables(page, blocks, warnings, number):
    detected = []
    try:
        detected = [(fitz.Rect(table.bbox), table_text(table, ""))
                    for table in page.find_tables().tables]
    except (ValueError, RuntimeError) as exc:
        warnings.append(f"Page {number} · détection des tableaux interrompue ({exc}).")

    elements = []
    for index, (caption_box, caption) in enumerate(blocks):
        match = CAPTION.match(caption)
        if not match or match[1].lower() not in {"table", "tableau"}:
            continue
        below = [(box.y0 - caption_box.y1, i) for i, (box, text) in enumerate(detected)
                 if text and -4 <= box.y0 - caption_box.y1 < 65]
        if below:
            _, candidate = min(below)
            box, text = detected[candidate]
            detected[candidate] = (box, "")
        else:
            # Borderless LaTeX tables start after the caption and end before
            # the next section or the first prose block following a gap.
            candidates = blocks[index + 1:]
            bottom = page.rect.y1
            previous = caption_box.y1
            for box, line in candidates:
                if HEADING.match(line) or CAPTION.match(line) or box.y0 - previous > 28:
                    bottom = box.y0 - 2
                    break
                previous = max(previous, box.y1)
            clip = fitz.Rect(page.rect.x0, caption_box.y1, page.rect.x1, bottom)
            text = ""
            if clip.height > 8:
                # Prefer the first and last matching horizontal rules to a
                # prose-based boundary when the table provides them.
                rules = [item["rect"] for item in page.get_drawings()
                         if item["rect"].height < 1 and item["rect"].width > 160
                         and clip.y0 <= item["rect"].y0 <= clip.y1]
                if len(rules) >= 2:
                    first, last = min(rules, key=lambda r: r.y0), max(rules, key=lambda r: r.y0)
                    clip = fitz.Rect(first.x0 - 1, first.y0, first.x1 + 1, last.y0)
                text = aligned_rows(page, clip)
        if text:
            elements.append(Element(number, "tableau", f"{caption}\n{text}"))
        else:
            warnings.append(f"Page {number} · tableau non structuré : {caption[:95]}")
    elements.extend(Element(number, "tableau", text) for _, text in detected if text)
    return elements, [box for box, _ in detected]


def extract_figures(page, blocks, number, warnings, table_boxes):
    paths = page.get_drawings()
    drawings = page.cluster_drawings(drawings=paths) if paths else []
    raster = [fitz.Rect(item["bbox"]) for item in page.get_image_info()]
    boxes = [box & page.rect for box in [*drawings, *raster]
             if not any((box & table).get_area() >= 0.8 * box.get_area()
                        for table in table_boxes if box.get_area() > 0)]
    figures = []
    used = []
    boundary = page.rect.y0
    for caption_box, caption in blocks:
        match = CAPTION.match(caption)
        if not match or match[1].lower() not in {"figure", "fig.", "schéma"}:
            continue
        nearby = [box for box in boxes if box.width > 8 and box.height > 8
                  and boundary <= box.y0 < box.y1 <= caption_box.y0 + 3
                  and box.y1 >= caption_box.y0 - 320]
        if nearby:
            crop = fitz.Rect(nearby[0])
            for box in nearby[1:]:
                crop |= box
            # Include labels immediately above/below the drawing.
            crop = fitz.Rect(crop.x0 - 8, crop.y0 - 16, crop.x1 + 8, caption_box.y0)
            figures.append((crop, caption))
            used.extend(nearby)
        else:
            warnings.append(f"Page {number} · figure non localisée : {caption[:95]}")
        boundary = caption_box.y1
    for box in boxes:
        if (box.width >= 50 and box.height >= 45 and box not in used
                and box.get_area() < 0.85 * page.rect.get_area()
                and all((box & other).get_area() < 0.8 * box.get_area()
                        for other, _ in figures)):
            figures.append((box, ""))
    return [Element(number, "figure", caption,
                    page.get_pixmap(matrix=fitz.Matrix(1.6, 1.6), clip=box & page.rect,
                                    alpha=False).tobytes("png"))
            for box, caption in figures]


def extract_pdf(data):
    elements, warnings = [], []
    with fitz.open(stream=data, filetype="pdf") as pdf:
        if pdf.needs_pass:
            raise ValueError("Le PDF est protégé par un mot de passe.")
        for page in pdf:
            number = page.number + 1
            blocks = [(fitz.Rect(*block[:4]), block[4].strip())
                      for block in page.get_text("blocks", sort=True)
                      if block[6] == 0 and block[4].strip()]
            text = "\n\n".join(value for _, value in blocks)
            if not text.strip() or (len(text.strip()) < 70 and page.get_image_info()):
                warnings.append(f"Page {number} · texte absent ou très court. Scan possible, OCR indisponible.")
            if text:
                elements.append(Element(number, "texte", text))
            tables, table_boxes = extract_tables(page, blocks, warnings, number)
            elements.extend(tables)
            try:
                elements.extend(extract_figures(page, blocks, number, warnings, table_boxes))
            except (ValueError, RuntimeError) as exc:
                warnings.append(f"Page {number} · extraction des figures interrompue ({exc}).")
    return elements, warnings
