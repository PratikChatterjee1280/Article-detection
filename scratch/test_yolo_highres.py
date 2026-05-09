from ultralytics import YOLO
import cv2
import fitz

DPI = 200
INPUT_PDF = "newspaper.pdf"

model = YOLO("yolov8n_doclaynet.pt")

doc = fitz.open(INPUT_PDF)
# The screenshot from user shows Article 5,6,7,8.
# Let's process page 1
page = doc[1] 
mat = fitz.Matrix(DPI / 72, DPI / 72)
pix = page.get_pixmap(matrix=mat)
img_path = "scratch/test_yolo_page.png"
pix.save(img_path)

# Run inference with higher resolution
results = model(img_path, imgsz=1280)

# Plot results
img = cv2.imread(img_path)
for r in results:
    boxes = r.boxes
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        label = f"{model.names[cls]} {conf:.2f}"
        
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, label, (x1, max(10, y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

cv2.imwrite("scratch/yolo_output.png", img)
print("Saved YOLO output to scratch/yolo_output.png")
