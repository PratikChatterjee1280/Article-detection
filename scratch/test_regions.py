import cv2
import numpy as np
import fitz

DPI = 200
INPUT_PDF = "newspaper.pdf"

# Let's process the first page (or whichever page the user meant)
# The image attached has "Article 5" and "Article 6" in the top corners, 
# which means the user probably ran main.py on the whole PDF.
# Let's just process page 0 as a test, or page 5
doc = fitz.open(INPUT_PDF)
page = doc[5] # Try page 5
mat = fitz.Matrix(DPI / 72, DPI / 72)
pix = page.get_pixmap(matrix=mat)
img_path = "scratch/temp_page5.png"
pix.save(img_path)

img = cv2.imread(img_path)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
inv = cv2.bitwise_not(gray)
_, thresh = cv2.threshold(inv, 50, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

# Detect lines
kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (100, 1))
morph_h = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_h)
kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 100))
morph_v = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_v)

lines = cv2.add(morph_h, morph_v)

# Dilate lines slightly
lines = cv2.dilate(lines, np.ones((5, 5), np.uint8), iterations=1)

# Now, we want to find the regions bounded by the lines.
# We can do this by finding contours on the lines image!
# Since lines might not form perfectly closed loops, we can use a watershed or 
# just dilate them enough to connect, then find contours of the inverted image.
inv_lines = cv2.bitwise_not(lines)

# Find contours of the white regions (cells)
contours, _ = cv2.findContours(inv_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

blocks = []
pw, ph = img.shape[1], img.shape[0]

for c in contours:
    x, y, w, h = cv2.boundingRect(c)
    # Ignore the page border itself (very large) or very small noise
    if w > 100 and h > 100 and w < pw * 0.95 and h < ph * 0.95:
        blocks.append((x, y, w, h))

print(f"Found {len(blocks)} regions bounded by lines.")

for x, y, w, h in blocks:
    cv2.rectangle(img, (x, y), (x+w, y+h), (0, 0, 255), 3)

cv2.imwrite("scratch/regions.png", img)
print("Saved to scratch/regions.png")
