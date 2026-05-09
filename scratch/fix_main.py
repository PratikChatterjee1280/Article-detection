import re

with open('main.py', 'r') as f:
    content = f.read()

new_func = """# Morphological kernel sizes for grouping words into articles
X_GAP = 12   # Horizontal gap to connect words into lines (smaller to avoid crossing columns)
Y_GAP = 30   # Vertical gap to connect lines into paragraphs/articles (larger to group whole articles)

def merge_into_blocks(words, pw, ph, x_gap=X_GAP, y_gap=Y_GAP):
    \"\"\"Group nearby words into article blocks using morphological operations.\"\"\"
    import numpy as np
    import cv2
    
    if not words:
        return []

    pw, ph = int(pw), int(ph)
    # Create a blank mask for the page
    mask = np.zeros((ph, pw), dtype=np.uint8)

    # Draw each word's bounding box
    for w in words:
        x0 = max(0, int(w['x0']))
        y0 = max(0, int(w['top']))
        x1 = min(pw, int(w['x1']))
        y1 = min(ph, int(w['bottom']))
        if x0 < x1 and y0 < y1:
            cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)

    # Dilate horizontally to connect words in the same line
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (int(x_gap), 1))
    dilated = cv2.dilate(mask, kernel_h, iterations=1)

    # Dilate vertically to connect lines into paragraphs and paragraphs into articles
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(y_gap)))
    dilated = cv2.dilate(dilated, kernel_v, iterations=1)

    # Find the connected components (the blocks)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    blocks = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        # Filter out very small noise (e.g., stray punctuation)
        if w > 20 and h > 20:
            blocks.append((x, y, x + w, y + h))

    return blocks
"""

# Find the start of the function
start_idx = content.find("# How close words need to be")
if start_idx == -1:
    print("Could not find start marker")

# Find the end of the function. It ends just before `def process():`
end_idx = content.find("def process():")
if end_idx == -1:
    print("Could not find end marker")

if start_idx != -1 and end_idx != -1:
    # Replace the chunk
    content = content[:start_idx] + new_func + "\n\n" + content[end_idx:]
    
    # Also replace the call site
    content = content.replace("blocks = merge_into_blocks(words)", "blocks = merge_into_blocks(words, pw, ph)")

    with open('main.py', 'w') as f:
        f.write(content)
    print("Successfully replaced merge_into_blocks in main.py")
