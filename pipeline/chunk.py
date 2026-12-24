"""Milestone 1: Documents. Pipeline step 2: chunk.

This file cuts the pages of your documents into chunks: pieces small
enough to search and to give to the model.

`python build_index.py` calls chunk_pages once, with all the pages, after
they have been cleaned in pipeline/parse.py.

chunk_pages starts as a simple placeholder. Replace its body and keep its
name, what it takes in and what it returns, so the rest of the project
keeps working. After each change, run `python build_index.py` and then
`python run_eval.py --label "what you changed"`.
"""

from pathlib import Path

from helpers import config
from helpers.shapes import Chunk, Page


def chunk_pages(pages: list[Page]) -> list[Chunk]:
    """Cut the pages into chunks that keep sentences, paragraphs and tables whole.

    How it works:
    1. Read each document's pages in order and break the text into units:
       a TABLE (lines that start with "|", kept together, even when the table
       runs onto the next page) or a SENTENCE.
    2. Add sentences to the current chunk until it reaches chunk_size
       characters, then start a new chunk. A chunk may run onto the next page;
       its first_page and last_page record that.
    3. A table always gets a chunk of its own, so every row stays next to the
       table's header row.
    4. A single sentence much longer than chunk_size is split at a word
       boundary, so no chunk grows huge.
    """
    import re
    from collections import defaultdict

    size = config.settings.chunk_size
    sentence_end = re.compile(r"(?<=[.!?;:])\s+")

    # Group pages by document, in page order.
    by_doc = defaultdict(list)
    for page in pages:
        by_doc[page.source].append(page)

    chunks = []
    for source, doc_pages in by_doc.items():
        doc_pages.sort(key=lambda p: p.page)
        name = Path(source).stem

        # Step 1: break the document into units of (kind, text, first_page, last_page).
        units = []
        last_was_table = False
        for page in doc_pages:
            text_lines = []

            def flush_text():
                text = " ".join(" ".join(text_lines).split())
                text_lines.clear()
                for sentence in sentence_end.split(text):
                    if sentence.strip():
                        units.append(["text", sentence.strip(), page.page, page.page])

            for line in page.text.splitlines():
                if line.strip().startswith("|"):
                    flush_text()
                    # Continue a table from the previous line or the previous page.
                    if units and units[-1][0] == "table" and (
                            units[-1][3] == page.page or units[-1][3] == page.page - 1) and last_was_table:
                        units[-1][1] += "\n" + line.strip()
                        units[-1][3] = page.page
                    else:
                        units.append(["table", line.strip(), page.page, page.page])
                    last_was_table = True
                elif not line.strip():
                    flush_text()  # a blank line ends a paragraph
                    last_was_table = last_was_table if units and units[-1][0] == "table" else False
                else:
                    text_lines.append(line)
                    last_was_table = False
            flush_text()
            # A table that ends a page may continue at the top of the next one.
            last_was_table = bool(units) and units[-1][0] == "table" and units[-1][3] == page.page

        # Split any sentence far longer than the target at word boundaries.
        split_units = []
        for kind, text, first, last in units:
            if kind == "text" and len(text) > size * 1.5:
                words, piece = text.split(), ""
                for word in words:
                    if piece and len(piece) + len(word) + 1 > size:
                        split_units.append(["text", piece, first, last])
                        piece = ""
                    piece = f"{piece} {word}".strip()
                if piece:
                    split_units.append(["text", piece, first, last])
            else:
                split_units.append([kind, text, first, last])

        # Steps 2-3: pack the units into chunks.
        current, first, last = [], None, None

        def close():
            if current:
                chunks.append(Chunk(id=f"{name}-p{first}-c{len(chunks)}", source=source,
                                    first_page=first, last_page=last, text=" ".join(current)))
            current.clear()

        for kind, text, unit_first, unit_last in split_units:
            if kind == "table":
                close()
                chunks.append(Chunk(id=f"{name}-p{unit_first}-c{len(chunks)}", source=source,
                                    first_page=unit_first, last_page=unit_last, text=text))
                continue
            if current and len(" ".join(current)) + len(text) + 1 > size:
                close()
            if not current:
                first = unit_first
            current.append(text)
            last = unit_last
        close()
    return chunks