"""Milestone 1: Documents. Pipeline step 1: parse.

Parsing means getting usable text out of a file. helpers/reading.py pulls
the plain text out of each page. The two functions here make that text
better.

`python build_index.py` calls them in this order:

    read_page_with_model   only for the pages you list in settings.toml
    clean_pages            once, with all the pages

Each one starts as a simple placeholder. Replace the body of each function
and keep its name, what it takes in and what it returns, so the rest of the
project keeps working. After each change, run `python build_index.py` and
then `python run_eval.py --label "what you changed"`.
"""

from pathlib import Path

from helpers import models
from helpers.shapes import Page


def read_page_with_model(pdf_path: Path, page_number: int) -> str:
    """Read one PDF page by showing it to an AI model, and return the text as Markdown.

    1. Draw the page as a PNG picture with pypdfium2 (it counts pages from 0).
    2. Send the picture, plus instructions, to the chat model in one message.
    3. Return the model's reply: the page's text, with tables as Markdown tables.
    """
    import base64
    import io

    import pypdfium2

    # Step 1: draw the page. scale=3 is about 216 dots per inch: sharp enough to read small print.
    pdf = pypdfium2.PdfDocument(str(pdf_path))
    try:
        picture = pdf[page_number - 1].render(scale=3).to_pil()
    finally:
        pdf.close()
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG")
    picture_data = base64.b64encode(buffer.getvalue()).decode("ascii")

    # Step 2: send the picture with the instructions in the same message.
    instructions = (
        "Write out all the text on this page as Markdown, in reading order. "
        "Write every table as a Markdown table: a header row, then one row per line, "
        "with | between the cells. Keep every number, code and percentage exactly as printed. "
        "Do not summarize, explain or add anything. Return only the page's content."
    )
    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": instructions},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{picture_data}"}},
        ],
    }]

    # Step 3: a full page is longer than a chat answer, so allow a longer reply.
    return models.chat(messages, max_tokens=6000).strip()


def clean_pages(pages: list[Page]) -> list[Page]:
    """Remove repeated headers/footers, page numbers and one-letter runs from every page.

    How it works:
    1. Group the pages by document.
    2. Look only at the top and bottom EDGE lines of each page. Swap every digit
       for "#", so "Page 2 of 6" and "Page 3 of 6" look like the same line.
    3. A line that shows up in the edge zone on MORE than half the pages of its
       document is a header or footer: remove it.
    4. Remove lines that are only a page number, like "12" or "Page 3 of 6".
    5. Remove runs of 3 or more one-letter lines (text printed around a seal).
    Everything else is content and is kept.
    """
    import re
    from collections import Counter, defaultdict

    EDGE = 3  # how many lines at the top and bottom of a page to treat as header/footer zone

    def shape(line: str) -> str:
        return re.sub(r"\d+", "#", line.strip().lower())

    def edge_lines(lines: list[str]) -> list[str]:
        return lines[:EDGE] + lines[-EDGE:]

    # Steps 1-3: find the lines that repeat on the edges of most pages of each document.
    by_doc = defaultdict(list)
    for page in pages:
        by_doc[page.source].append(page)

    repeated = {}
    for source, doc_pages in by_doc.items():
        counts = Counter()
        for page in doc_pages:
            lines = [l for l in page.text.splitlines() if l.strip()]
            counts.update({shape(l) for l in edge_lines(lines)})
        enough = len(doc_pages) / 2
        repeated[source] = {s for s, n in counts.items() if n > enough and len(doc_pages) > 1}

    page_number = re.compile(r"^(page\s*)?#(\s*of\s*#)?$")

    cleaned = []
    for page in pages:
        lines = [l for l in page.text.splitlines() if l.strip()]
        edges = set(range(min(EDGE, len(lines)))) | set(range(max(0, len(lines) - EDGE), len(lines)))
        kept = []
        for i, line in enumerate(lines):
            s = shape(line)
            if i in edges and s in repeated[page.source]:
                continue  # header or footer
            if page_number.match(s):
                continue  # page number
            kept.append(line)

        # Step 5: drop runs of 3+ one-letter lines.
        final, run = [], []
        for line in kept + [""]:
            if len(line.strip()) == 1:
                run.append(line)
                continue
            if len(run) < 3:
                final.extend(run)
            run = []
            if line:
                final.append(line)

        cleaned.append(Page(source=page.source, page=page.page, text="\n".join(final)))
    return cleaned