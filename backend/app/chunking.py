"""Step 3: section-aware and FAQ-aware chunking with duplicate removal."""
import re

from .config import CATEGORIES, DATA_DIR, MAX_CHUNK_CHARS
from .loader import load_pdf

SECTION = re.compile(r"^Section\s+((?:\d+(?:\.\d+)?)|(?:[A-Z]+-EXT-\d+))\s*:\s*(.*)")
FAQ = re.compile(r"^Q(\d{3})\s*:")
NEW_LINE = re.compile(r"^(•|Section\s|Q\d{3}|\d\.\s|Document Code|Effective Date)")


def _blocks(lines):
    """Group lines into sections and individual FAQ entries."""
    block = {"section": "Document overview", "page": 1, "kind": "policy", "lines": []}
    for page, line in lines:
        section, faq = SECTION.match(line), FAQ.match(line)
        if section or faq:
            yield block
            name = f"Section {section[1]}: {section[2]}" if section else f"FAQ Q{faq[1]}"
            block = {"section": name, "page": page,
                     "kind": "policy" if section else "faq", "lines": []}
            if section:
                continue
        block["lines"].append(line)
    yield block


def _unwrap(lines):
    """Re-join sentences that the PDF broke across two lines."""
    out = []
    for line in lines:
        if out and not NEW_LINE.match(line) and ";" not in line and not re.search(r"[.:?\]]$", out[-1]):
            out[-1] += " " + line
        else:
            out.append(line)
    return out


def _split(lines, limit):
    """Split a long block on line boundaries, repeating one line as overlap."""
    part, size = [], 0
    for line in lines:
        if part and size + len(line) > limit:
            yield "\n".join(part)
            part = part[-1:] if len(part[-1]) < 200 else []
            size = sum(map(len, part))
        part.append(line)
        size += len(line)
    if part:
        yield "\n".join(part)


def _fingerprint(text):
    """Ignore ONLY reference numbers, never amounts or rates, when comparing blocks."""
    text = re.sub(r"\b(Rule|Protocol|Guideline|Standard|Clause) \d+\.\d+", r"\1", text)
    text = re.sub(r"\b(?:[A-Z]{2,}-)+\d+\b", "CODE", text)
    return re.sub(r"\W+", " ", text).lower().strip()


def _parse_faq(lines):
    text = " ".join(lines)
    ref = re.search(r"Clause\s+([A-Z]+-[A-Z]+-\d+)", text)
    footnotes = [s.strip() for s in text.split("•")[1:]]
    body = text.split("•")[0].split("[Reference")[0]
    body = re.sub(r"^Q\d{3}:\s*", "", body)
    body = re.sub(r"\((?:[A-Za-z]+ )+(?:query|case|inquiry) \d+\)", "\nAnswer:", body)
    # Some FAQs quote the wrong section number, so remove it. Citations use real headings.
    body = re.sub(r"(?:Under|As per|According to)[^,]*?Section [\d.]+,\s*", "", body)
    body = re.sub(r",?\s*(?:as (?:outlined|detailed) in|under) Section [\d.]+", "", body)
    return body.strip(), (ref[1] if ref else ""), footnotes


def build_chunks():
    chunks, seen, repeated = [], {}, set()
    for path in sorted(DATA_DIR.glob("*.pdf")):
        lines = load_pdf(path)
        title = lines[0][1]
        footnotes = {}

        def add(text, section, page, kind, ref=""):
            key = (path.name, _fingerprint(text))
            if key in seen:
                seen[key]["duplicates"] += 1
                return
            chunk = {
                "id": f"{path.stem}-{len(chunks):04d}",
                "text": f"{title} | {section}\n{text}",
                "source": path.name, "category": CATEGORIES.get(path.name, "General"),
                "section": section, "page": page, "kind": kind, "ref": ref,
                "duplicates": 0,
            }
            seen[key] = chunk
            chunks.append(chunk)

        for block in _blocks(lines):
            # The table of contents is noise: it starts every line with "• [Section".
            body = [l for l in block["lines"] if not l.startswith("• [Section")
                    and l != "Table of Contents"]
            if not body:
                continue
            if block["kind"] == "faq":
                text, ref, notes = _parse_faq(body)
                for note in notes:
                    if re.search(r"\b(hours?|days?)\b", note):
                        footnotes.setdefault(note.split(":")[0], note)
                add(text, block["section"], block["page"], "faq", ref)
            else:
                # Some sections are copy-pasted 15+ times with only reference numbers changed.
                lines_ = _unwrap(body)
                title_ = re.sub(r"Section [\w.-]+:|\d+$", "", block["section"]).strip()
                words = frozenset(_fingerprint(" ".join(lines_)).split())
                if (path.name, title_, words) in repeated:
                    continue
                repeated.add((path.name, title_, words))
                for piece in _split(lines_, MAX_CHUNK_CHARS):
                    add(piece, block["section"], block["page"], "policy")
        if footnotes:
            add("\n".join(footnotes.values()), "FAQ footnotes", 1, "faq")
    return chunks
