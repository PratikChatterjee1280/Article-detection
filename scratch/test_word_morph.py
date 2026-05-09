import fitz
import pdfplumber
import cv2
import numpy as np

INPUT_PDF = "newspaper.pdf"
PAGE_NUM = 5 # Try page 5 which has many words

# Or let's just do page 0, maybe page 0 also has many words and my previous script just got the wrong page?
# No, my check_words.py output was: Page 0: 44 words, Page 1: 12 words, Page 2: 1980 words, Page 3: 3053 words, Page 4: 2346 words, Page 5: 5711 words, Page 6: 3798 words, Page 7: 2238 words

with pdfplumber.open(INPUT_PDF) as pdf:
    # Let's process page 5
    page = pdf.pages[PAGE_NUM]
    words = page.extract_words(x_tolerance=3, y_tolerance=3, extra_attrs=["size"])
    print(f"Page {PAGE_NUM}: {len(words)} words")
    
    pw, ph = int(page.width), int(page.height)
    
    # Create a blank image
    img = np.zeros((ph, pw), dtype=np.uint8)
    
    # Draw each word as a white rectangle
    for w in words:
        x0, y0, x1, y1 = int(w['x0']), int(w['top']), int(w['x1']), int(w['bottom'])
        cv2.rectangle(img, (x0, y0), (x1, y1), 255, -1)
        
    # Dilate horizontally to connect words in the same line
    # A typical word gap is small, maybe 3-5 points. Column gap is maybe 15-20 points.
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (10, 1))
    dilated = cv2.dilate(img, kernel_h, iterations=1)
    
    # Dilate vertically to connect lines in the same paragraph/article
    # Line spacing is small, maybe 5-10 points. 
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 10))
    dilated = cv2.dilate(dilated, kernel_v, iterations=1)
    
    # Find contours
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    blocks = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w > 20 and h > 20: # filter out very small noise
            blocks.append((x, y, w, h))
            
    print(f"Found {len(blocks)} blocks.")
    
    # Save the debug image
    out_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for x, y, w, h in blocks:
        cv2.rectangle(out_img, (x, y), (x+w, y+h), (0, 0, 255), 2)
        
    cv2.imwrite("scratch/word_blocks.png", out_img)
    print("Saved to scratch/word_blocks.png")
