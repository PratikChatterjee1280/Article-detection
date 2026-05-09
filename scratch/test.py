import pdfplumber

INPUT_PDF = "newspaper.pdf"

with pdfplumber.open(INPUT_PDF) as pdf:
    page = pdf.pages[0]
    print("Lines found:", len(page.lines))
    print("Rects found:", len(page.rects))
    print("Curves found:", len(page.curves))
    
    # Let's print the first few lines
    for i, line in enumerate(page.lines[:5]):
        print(f"Line {i}: x0={line['x0']:.2f}, y0={line['top']:.2f}, x1={line['x1']:.2f}, y1={line['bottom']:.2f}")
