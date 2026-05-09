import pdfplumber

INPUT_PDF = "newspaper.pdf"

with pdfplumber.open(INPUT_PDF) as pdf:
    for i, page in enumerate(pdf.pages):
        words = page.extract_words()
        print(f"Page {i}: {len(words)} words")
