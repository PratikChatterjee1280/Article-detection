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
# Invert the image
inv = cv2.bitwise_not(gray)
# Threshold
_, thresh = cv2.threshold(inv, 50, 255, cv2.THRESH_BINARY)

# Detect horizontal lines
kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (100, 1))
morph_h = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_h)

# Detect vertical lines
kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 100))
morph_v = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_v)

lines_img = cv2.add(morph_h, morph_v)
cv2.imwrite("scratch/lines.png", lines_img)

print("Saved lines to scratch/lines.png")
