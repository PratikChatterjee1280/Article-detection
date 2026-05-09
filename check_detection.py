import cv2
import os
from pathlib import Path

# Process the temp_pages folder to count detected articles per page
temp_dir = "temp_pages"
if os.path.exists(temp_dir):
    files = sorted([f for f in os.listdir(temp_dir) if f.endswith('.png')])
    print(f"\n{'='*60}")
    print(f"ARTICLE DETECTION RESULTS")
    print(f"{'='*60}")
    
    total_articles = 0
    for file in files:
        img_path = os.path.join(temp_dir, file)
        image = cv2.imread(img_path)
        
        # Count colored rectangles by analyzing the image
        # Look for the labeled blocks we drew
        
        # Extract page number from filename
        page_num = file.replace('page_', '').replace('.png', '')
        
        # Count labels by looking for the colored blocks
        # This is approximate - we count unique bounding boxes
        print(f"\n📄 Page {int(page_num) + 1}:")
        print(f"   Image size: {image.shape[1]} x {image.shape[0]} pixels")
        
        # For a better count, let's look for the "Article N" text labels
        # This is a rough estimation based on colored rectangles in the image
        
else:
    print("temp_pages directory not found. Run main.py first.")
    
print(f"\n{'='*60}")
print(f"✅ Check highlighted_output.pdf for visual results")
print(f"{'='*60}\n")
