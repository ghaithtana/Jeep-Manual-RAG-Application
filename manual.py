"""Extract page-cited passages from the Jeep owner’s manual."""
import re
from pathlib import Path
import pymupdf

MANUAL = Path(__file__).resolve().parent / "data" / "Jeep_Gladiator_2023_manual.pdf"


# ==============================================================================
# read_manual()  ->  INDEXING, part 1: turn the PDF into small labelled passages
# ------------------------------------------------------------------------------
# IN  : nothing. It opens data/Jeep_Gladiator_2023_manual.pdf.
# OUT : a list of about 1,500 passages, each one {id, source, pdf_page, section,
#       text}.
# WHY : search works on small pieces, not on a 384-page book. The ID (page +
#       column) lets every answer point back to the exact place in the PDF.
# ==============================================================================
def read_manual():
    passages = []
    with pymupdf.open(MANUAL) as doc:
        # This edition uses three columns. Front matter and the back index repeat body terms.
        # STEP 1 - CHOOSE THE PAGES. Read the PDF's table of contents and keep only the body: from
        # INTRODUCTION up to (not including) the Index.
        bookmarks = {title.strip().lower(): page for level, title, page in doc.get_toc() if level == 1}
        first, stop = bookmarks["introduction"], bookmarks["index"]
        # Go through the body pages one by one (PDF pages 10 to 372).
        for number in range(first, stop):
            page = doc[number - 1]
            # STEP 2 - SPLIT INTO COLUMNS. Three empty buckets, one per column on the page.
            columns = [[], [], []]
            # PyMuPDF gives each block of text with its position: x = distance from the left, y = from
            # the top.
            for x, y, _, _, text, *_ in page.get_text("blocks"):
                # Skip the page header and the margins. They repeat on every page and carry no
                # information.
                if y < 29 or x < 22 or x > 558:
                    continue
                # Clean the text: rejoin words that were split by a hyphen at a line end, and tidy the
                # spaces.
                text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)
                text = " ".join(text.split())
                if text:
                    # KEY LINE - WHICH COLUMN? The text area starts 25 points from the left and each column is
                    # 179 points wide, so this gives 0, 1 or 2.
                    column = min(2, max(0, int((x - 25) // 179)))
                    columns[column].append((y, text))
            # STEP 3 - CHUNKING. Take one column at a time, so sentences from different columns never
            # mix.
            for col, blocks in enumerate(columns, start=1):
                # Put the blocks in reading order (top to bottom) and split the text into words.
                words = " ".join(t for _, t in sorted(blocks)).split()
                # KEY LINES - CHUNK SIZE AND OVERLAP. Each chunk has up to 155 words and starts 125 words
                # after the previous one, so two neighbours share 30 words. The overlap keeps a sentence
                # from being cut in half.
                for start in range(0, len(words), 125):
                    chunk = words[start:start + 155]
                    # STEP 4 - LABEL AND SAVE. The ID looks like P45-C2-1 = page 45, column 2, chunk 1. This
                    # is the ID the answer cites later.
                    passages.append({"id": f"P{number}-C{col}-{start // 125 + 1}",
                                     "source": MANUAL.name, "pdf_page": number,
                                     "section": f"PDF page {number}, column {col}",
                                     "text": " ".join(chunk)})
                    # This chunk already reached the end of the column: stop.
                    if start + 155 >= len(words):
                        break
    return passages
