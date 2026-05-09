import fitz
import pdfplumber
import cv2
import numpy as np

INPUT_PDF = "newspaper.pdf"

with pdfplumber.open(INPUT_PDF) as pdf:
    # Page 5 has 4000+ words, let's use it
    page = pdf.pages[5]
    words = page.extract_words(x_tolerance=3, y_tolerance=3, extra_attrs=["size"])
    
    pw, ph = int(page.width), int(page.height)
    img = np.zeros((ph, pw), dtype=np.uint8)
    
    for w in words:
        cv2.rectangle(img, (int(w['x0']), int(w['top'])), (int(w['x1']), int(w['bottom'])), 255, -1)
        
    # Dilate horizontally to connect words in a line, but NOT cross columns
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (12, 1))
    dilated = cv2.dilate(img, kernel_h, iterations=1)
    
    # Dilate vertically to connect lines in a column, AND connect columns to titles
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
    dilated = cv2.dilate(dilated, kernel_v, iterations=1)
    
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    blocks = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w > 20 and h > 20: 
            blocks.append((x, y, w, h))
            
    print(f"Found {len(blocks)} blocks.")
    
    # Save the debug image
    out_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for x, y, w, h in blocks:
        cv2.rectangle(out_img, (x, y), (x+w, y+h), (0, 0, 255), 2)
        
    cv2.imwrite("scratch/word_blocks_tuned.png", out_img)
    print("Saved to scratch/word_blocks_tuned.png")
