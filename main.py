import fitz
import cv2
import pdfplumber
import os
import numpy as np

INPUT_PDF  = "newspaper.pdf"
OUTPUT_PDF = "highlighted_output.pdf"
DPI        = 200

# How close words need to be to merge into one block (in PDF points)
X_GAP = 8    # horizontal gap tolerance (reduced)
Y_GAP = 4    # vertical gap tolerance (reduced)


def detect_article_gaps(image, threshold_white=180):
    """Detect major vertical and horizontal gaps that separate articles."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Find mostly white regions (gaps/white space)
    white_mask = gray > threshold_white
    
    # Detect vertical gaps (columns separator)
    vertical_gaps = []
    col_sums = white_mask.sum(axis=0)  # sum white pixels per column
    for col in range(1, len(col_sums)):
        if col_sums[col] > image.shape[0] * 0.6:  # mostly white column (lowered threshold)
            if col_sums[col-1] < image.shape[0] * 0.4:  # previous was not mostly white
                vertical_gaps.append(col)
    
    # Detect horizontal gaps (row separator)
    horizontal_gaps = []
    row_sums = white_mask.sum(axis=1)  # sum white pixels per row
    for row in range(1, len(row_sums)):
        if row_sums[row] > image.shape[1] * 0.6:  # mostly white row (lowered threshold)
            if row_sums[row-1] < image.shape[1] * 0.4:  # previous was not mostly white
                horizontal_gaps.append(row)
    
    return vertical_gaps, horizontal_gaps




def merge_into_blocks(words, x_gap=X_GAP, y_gap=Y_GAP, v_gaps=None, h_gaps=None):
    """Group nearby words into article blocks, respecting gap boundaries."""
    if not words:
        return []

    v_gaps = v_gaps or []
    h_gaps = h_gaps or []

    # Sort top-to-bottom, left-to-right
    words = sorted(words, key=lambda w: (round(w['top'] / 10), w['x0']))

    blocks = []
    used   = [False] * len(words)

    for i, word in enumerate(words):
        if used[i]:
            continue

        # Start a new block with this word
        bx0 = word['x0']
        by0 = word['top']
        bx1 = word['x1']
        by1 = word['bottom']
        used[i] = True
        block_words = [word]

        # Keep merging nearby words into this block
        changed = True
        while changed:
            changed = False
            for j, other in enumerate(words):
                if used[j]:
                    continue
                
                # Check if 'other' is close enough to current block
                close_x = other['x0'] <= bx1 + x_gap and other['x1'] >= bx0 - x_gap
                close_y = other['top'] <= by1 + y_gap and other['bottom'] >= by0 - y_gap
                
                if close_x and close_y:
                    # Check if merging would cross a gap barrier
                    new_bx0 = min(bx0, other['x0'])
                    new_bx1 = max(bx1, other['x1'])
                    new_by0 = min(by0, other['top'])
                    new_by1 = max(by1, other['bottom'])
                    
                    # Check vertical gaps
                    crosses_v_gap = False
                    for vg in v_gaps:
                        if (bx0 < vg < bx1 and new_bx0 < vg < new_bx1) or \
                           (bx0 < vg < new_bx1 and new_bx0 < vg < bx1):
                            crosses_v_gap = True
                            break
                    
                    # Check horizontal gaps
                    crosses_h_gap = False
                    for hg in h_gaps:
                        if (by0 < hg < by1 and new_by0 < hg < new_by1) or \
                           (by0 < hg < new_by1 and new_by0 < hg < by1):
                            crosses_h_gap = True
                            break
                    
                    if not crosses_v_gap and not crosses_h_gap:
                        bx0 = new_bx0
                        by0 = new_by0
                        bx1 = new_bx1
                        by1 = new_by1
                        used[j] = True
                        block_words.append(other)
                        changed = True

        # Only add blocks with reasonable size
        block_width = bx1 - bx0
        block_height = by1 - by0
        if block_width > 50 and block_height > 30:  # increased minimum thresholds
            blocks.append((bx0, by0, bx1, by1))

    return blocks


def process():
    print("Starting article block detection...")
    os.makedirs("temp_pages", exist_ok=True)

    doc     = fitz.open(INPUT_PDF)
    out_doc = fitz.open()

    with pdfplumber.open(INPUT_PDF) as pdf:
        for i, page in enumerate(pdf.pages):
            print(f"\nPage {i+1}:")

            # Convert to image
            fitz_page = doc[i]
            mat = fitz.Matrix(DPI / 72, DPI / 72)
            pix = fitz_page.get_pixmap(matrix=mat)
            img_path = f"temp_pages/page_{i}.png"
            pix.save(img_path)

            image = cv2.imread(img_path)
            pw, ph  = page.width, page.height
            ih, iw  = image.shape[:2]
            xs = iw / pw
            ys = ih / ph

            # Detect gaps in image
            v_gaps, h_gaps = detect_article_gaps(image)
            
            # Convert gaps to PDF coordinates
            v_gaps_pdf = [g / xs for g in v_gaps]
            h_gaps_pdf = [g / ys for g in h_gaps]
            print(f"  Detected {len(v_gaps)} vertical gaps, {len(h_gaps)} horizontal gaps")

            # Extract words
            words = page.extract_words(
                x_tolerance=3,
                y_tolerance=3,
                extra_attrs=["size"]
            )
            print(f"  Words found: {len(words)}")

            # Merge into article blocks
            blocks = merge_into_blocks(words, v_gaps=v_gaps_pdf, h_gaps=h_gaps_pdf)
            print(f"  Article blocks found: {len(blocks)}")

            # Draw one big border per block
            colors = [
                (0,   0,   255),   # red
                (255, 100, 0  ),   # blue
                (0,   180, 0  ),   # green
                (180, 0,   255),   # purple
                (0,   180, 180),   # cyan
                (255, 150, 0  ),   # amber
            ]

            for idx, (bx0, by0, bx1, by1) in enumerate(blocks):
                x0 = int(bx0 * xs)
                y0 = int(by0 * ys)
                x1 = int(bx1 * xs)
                y1 = int(by1 * ys)

                color = colors[idx % len(colors)]

                # Draw thick border around entire article block
                cv2.rectangle(image, (x0, y0), (x1, y1), color, 3)

                # Small label in corner
                label = f"Article {idx+1}"
                cv2.rectangle(image, (x0, y0-24), (x0+110, y0), color, -1)
                cv2.putText(image, label, (x0+4, y0-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

            cv2.imwrite(img_path, image)

            # Add to output PDF
            imgdoc   = fitz.open(img_path)
            pdfbytes = imgdoc.convert_to_pdf()
            imgpdf   = fitz.open("pdf", pdfbytes)
            out_doc.insert_pdf(imgpdf)

    out_doc.save(OUTPUT_PDF)
    out_doc.close()

    import shutil
    shutil.rmtree("temp_pages", ignore_errors=True)
    print(f"\n✅ Done! Open: {OUTPUT_PDF}")

process()