import cv2
import fitz
import numpy as np

DPI = 200
INPUT_PDF = "newspaper.pdf"

doc = fitz.open(INPUT_PDF)
page = doc[0]
mat = fitz.Matrix(DPI / 72, DPI / 72)
pix = page.get_pixmap(matrix=mat)
img_path = "scratch/temp_page.png"
pix.save(img_path)

img = cv2.imread(img_path)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Invert image
inv = cv2.bitwise_not(gray)
# Threshold
_, thresh = cv2.threshold(inv, 50, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

# Find vertical and horizontal lines
kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (100, 1))
morph_h = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_h)
kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 100))
morph_v = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_v)

lines = cv2.add(morph_h, morph_v)

# Dilate lines to make sure they act as a good barrier
lines = cv2.dilate(lines, np.ones((5, 5), np.uint8), iterations=1)

# Subtract lines from the thresholded image so text components don't merge across lines
text_only = cv2.subtract(thresh, lines)

# Dilate text to form blocks
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 10))
dilated = cv2.dilate(text_only, kernel, iterations=2)

# Find contours
contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

blocks = []
for c in contours:
    x, y, w, h = cv2.boundingRect(c)
    if w > 50 and h > 50: # filter out noise
        blocks.append((x, y, w, h))

print(f"Found {len(blocks)} blocks.")
# draw blocks
for idx, (x, y, w, h) in enumerate(blocks):
    cv2.rectangle(img, (x, y), (x+w, y+h), (0, 0, 255), 3)

cv2.imwrite("scratch/blocks.png", img)
print("Saved blocks to scratch/blocks.png")
