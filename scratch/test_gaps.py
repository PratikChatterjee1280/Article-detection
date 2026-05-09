import fitz
import pdfplumber

INPUT_PDF = "newspaper.pdf"

def merge_into_blocks(words, x_gap, y_gap):
    if not words: return []
    words = sorted(words, key=lambda w: (round(w['top'] / 10), w['x0']))
    blocks = []
    used = [False] * len(words)
    for i, word in enumerate(words):
        if used[i]: continue
        bx0, by0, bx1, by1 = word['x0'], word['top'], word['x1'], word['bottom']
        used[i] = True
        changed = True
        while changed:
            changed = False
            for j, other in enumerate(words):
                if used[j]: continue
                close_x = other['x0'] <= bx1 + x_gap and other['x1'] >= bx0 - x_gap
                close_y = other['top'] <= by1 + y_gap and other['bottom'] >= by0 - y_gap
                if close_x and close_y:
                    bx0 = min(bx0, other['x0'])
                    by0 = min(by0, other['top'])
                    bx1 = max(bx1, other['x1'])
                    by1 = max(by1, other['bottom'])
                    used[j] = True
                    changed = True
        blocks.append((bx0, by0, bx1, by1))
    return blocks

with pdfplumber.open(INPUT_PDF) as pdf:
    page = pdf.pages[0]
    words = page.extract_words(x_tolerance=3, y_tolerance=3, extra_attrs=["size"])
    
    for xg in [5, 10, 15, 20]:
        for yg in [5, 8, 12, 15]:
            blocks = merge_into_blocks(words, xg, yg)
            print(f"X_GAP={xg}, Y_GAP={yg} -> Blocks: {len(blocks)}")
