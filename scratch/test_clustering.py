import fitz
import pdfplumber

INPUT_PDF = "newspaper.pdf"

def merge_words_into_blocks(words, x_gap=15, y_gap=15):
    # Single-linkage clustering
    # Each word starts in its own cluster
    clusters = [[w] for w in words]
    
    while True:
        merged = False
        new_clusters = []
        used = [False] * len(clusters)
        
        for i in range(len(clusters)):
            if used[i]: continue
            
            c1 = clusters[i]
            # bounding box of cluster c1
            c1_x0 = min(w['x0'] for w in c1)
            c1_y0 = min(w['top'] for w in c1)
            c1_x1 = max(w['x1'] for w in c1)
            c1_y1 = max(w['bottom'] for w in c1)
            
            merged_this_round = False
            for j in range(i+1, len(clusters)):
                if used[j]: continue
                
                c2 = clusters[j]
                c2_x0 = min(w['x0'] for w in c2)
                c2_y0 = min(w['top'] for w in c2)
                c2_x1 = max(w['x1'] for w in c2)
                c2_y1 = max(w['bottom'] for w in c2)
                
                # Check if bounding boxes of the clusters overlap within gaps
                # Wait, this is still cluster bounding box!
                # We need to check if ANY word in c1 is close to ANY word in c2.
                # To speed this up, check if cluster bounding boxes are close. If not, skip.
                if (c2_x0 <= c1_x1 + x_gap and c2_x1 >= c1_x0 - x_gap and
                    c2_y0 <= c1_y1 + y_gap and c2_y1 >= c1_y0 - y_gap):
                    
                    # They might be close. Let's do a strict check: are any words close?
                    are_close = False
                    for w1 in c1:
                        for w2 in c2:
                            if (w2['x0'] <= w1['x1'] + x_gap and w2['x1'] >= w1['x0'] - x_gap and
                                w2['top'] <= w1['bottom'] + y_gap and w2['bottom'] >= w1['top'] - y_gap):
                                are_close = True
                                break
                        if are_close: break
                        
                    if are_close:
                        c1.extend(c2)
                        used[j] = True
                        merged_this_round = True
                        merged = True
            
            new_clusters.append(c1)
            
        clusters = new_clusters
        if not merged:
            break
            
    # Compute block bounding boxes
    blocks = []
    for c in clusters:
        bx0 = min(w['x0'] for w in c)
        by0 = min(w['top'] for w in c)
        bx1 = max(w['x1'] for w in c)
        by1 = max(w['bottom'] for w in c)
        blocks.append((bx0, by0, bx1, by1))
        
    return blocks

with pdfplumber.open(INPUT_PDF) as pdf:
    page = pdf.pages[0]
    words = page.extract_words(x_tolerance=3, y_tolerance=3, extra_attrs=["size"])
    print(f"Total words: {len(words)}")
    
    for xg in [10, 15, 20]:
        for yg in [10, 15, 20]:
            blocks = merge_words_into_blocks(words, x_gap=xg, y_gap=yg)
            print(f"X_GAP={xg}, Y_GAP={yg} -> Blocks: {len(blocks)}")
