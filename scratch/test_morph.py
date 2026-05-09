import cv2
import numpy as np
import os

img = cv2.imread("scratch/temp_page.png")
if img is None:
    print("Image not found!")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
# Apply adaptive thresholding to get binary image (text is white)
inv = cv2.bitwise_not(gray)
_, thresh = cv2.threshold(inv, 50, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

# First, connect words horizontally to form lines
# The gap between words is small, the gap between columns is larger.
# Let's use a horizontal kernel of width 20.
kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 1))
connected_h = cv2.dilate(thresh, kernel_h, iterations=1)

# Now connect lines vertically to form columns/paragraphs.
# The gap between paragraphs is small, the gap between articles might be larger or separated by lines.
kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 30))
connected_v = cv2.dilate(connected_h, kernel_v, iterations=1)

# Also dilate a bit horizontally again to smooth the blocks
kernel_smooth = cv2.getStructuringElement(cv2.MORPH_RECT, (10, 10))
final_mask = cv2.dilate(connected_v, kernel_smooth, iterations=1)

# Find contours
contours, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

blocks = []
for c in contours:
    x, y, w, h = cv2.boundingRect(c)
    if w > 100 and h > 50: # filter out small noise
        blocks.append((x, y, w, h))

print(f"Found {len(blocks)} blocks.")

img_out = img.copy()
for x, y, w, h in blocks:
    cv2.rectangle(img_out, (x, y), (x+w, y+h), (0, 0, 255), 3)

cv2.imwrite("scratch/morph_blocks.png", img_out)
print("Saved morph blocks to scratch/morph_blocks.png")
