"""Step 1 and 2: read the PDFs, keep tables intact, clean the text."""
import re
from pathlib import Path

import pymupdf


def clean(text: str) -> str:
    # The PDF font has no rupee glyph: it extracts as a black box or a capital I.
    text = re.sub(r"(?<![A-Za-z])I(?=\d)", "₹", text.replace("\u25a0", "₹"))
    text = text.replace("**", "")           # leftover markdown bold markers
    return re.sub(r"[ \t\u00a0]+", " ", text).strip()


def _table_rows(rows, header):
    """Turn each table row into 'Column: value; Column: value'."""
    out = []
    for row in rows:
        cells = [clean((c or "").replace("\n", " ")) for c in row]
        pairs = [f"{h}: {c}" if h else c for h, c in zip(header, cells) if c]
        out.append("; ".join(pairs))
    return out


def load_pdf(path: Path):
    """Return a list of (page_number, line) tuples in reading order."""
    lines, last_header = [], None
    with pymupdf.open(path) as doc:
        for page_no, page in enumerate(doc, start=1):
            items, boxes = [], []
            for table in page.find_tables().tables:
                rows = table.extract()
                if not rows:
                    continue
                first = [clean((c or "").replace("\n", " ")) for c in rows[0]]
                # A table continued from the previous page has data in its first row.
                continued = (last_header and len(first) == len(last_header)
                             and any(re.search(r"\d", c) for c in first))
                header = last_header if continued else first
                body = rows if continued else rows[1:]
                last_header = header
                box = pymupdf.Rect(table.bbox)
                boxes.append(box)
                for i, row in enumerate(_table_rows(body, header)):
                    items.append((box.y0 + i * 0.001, row))
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    rect = pymupdf.Rect(line["bbox"])
                    centre = (rect.tl + rect.br) / 2
                    if any(b.contains(centre) for b in boxes):
                        continue  # already captured as part of a table
                    text = clean("".join(s["text"] for s in line["spans"]))
                    if text:
                        items.append((rect.y0, text))
            lines += [(page_no, text) for _, text in sorted(items, key=lambda x: x[0])]
    return lines
