"""
Pipeline Morfologi untuk Preprocessing OCR dan Counting Objek
=============================================================
Tugas: Eksperimen morphological operations pada:
  - Citra A: Teks dokumen dengan noise (OCR preprocessing)
  - Citra B: Koin overlapping (object counting dengan Watershed + Hough)
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pytesseract
import time
import os
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
IMG_A = "citraA.png"
IMG_B = "citraB.png"
OUT   = "MINGGU_10/outputs"
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.titlesize': 9,
    'axes.labelsize': 8,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'figure.dpi': 130,
})

timing_log = {}

def timed(label, func, *args, **kwargs):
    t0 = time.perf_counter()
    result = func(*args, **kwargs)
    elapsed = (time.perf_counter() - t0) * 1000
    timing_log[label] = elapsed
    return result

# Structuring elements: 3 shapes × 3 sizes
SE_CONFIGS = [
    ("Square 3×3",   cv2.getStructuringElement(cv2.MORPH_RECT,    (3, 3))),
    ("Square 5×5",   cv2.getStructuringElement(cv2.MORPH_RECT,    (5, 5))),
    ("Square 7×7",   cv2.getStructuringElement(cv2.MORPH_RECT,    (7, 7))),
    ("Cross 3×3",    cv2.getStructuringElement(cv2.MORPH_CROSS,   (3, 3))),
    ("Cross 5×5",    cv2.getStructuringElement(cv2.MORPH_CROSS,   (5, 5))),
    ("Cross 7×7",    cv2.getStructuringElement(cv2.MORPH_CROSS,   (7, 7))),
    ("Ellipse 3×3",  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))),
    ("Ellipse 5×5",  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))),
    ("Ellipse 7×7",  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))),
]

# ═══════════════════════════════════════════════════════════════════════
# FIG 1 — Structuring Elements
# ═══════════════════════════════════════════════════════════════════════
def fig_structuring_elements():
    sizes  = [3, 5, 7]
    shapes = [("Square",  cv2.MORPH_RECT),
              ("Cross",   cv2.MORPH_CROSS),
              ("Ellipse", cv2.MORPH_ELLIPSE)]

    fig, axes = plt.subplots(3, 3, figsize=(9, 7))
    fig.suptitle("Visualisasi Structuring Elements (Shape × Size)",
                 fontsize=12, fontweight='bold')

    for r, (shape_name, morph_type) in enumerate(shapes):
        for c, sz in enumerate(sizes):
            se = cv2.getStructuringElement(morph_type, (sz, sz))
            ax = axes[r][c]
            ax.imshow(se, cmap='Blues', vmin=0, vmax=1, interpolation='nearest')
            for i in range(sz):
                for j in range(sz):
                    ax.text(j, i, str(se[i, j]), ha='center', va='center',
                            fontsize=8 if sz <= 5 else 6,
                            color='white' if se[i, j] else 'navy')
            ax.set_xticks(np.arange(-0.5, sz, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, sz, 1), minor=True)
            ax.grid(which='minor', color='gray', linewidth=0.5)
            ax.tick_params(which='both', bottom=False, left=False,
                           labelbottom=False, labelleft=False)
            ax.set_title(f"{shape_name} {sz}×{sz}  (aktif={se.sum()})", fontsize=9)

    plt.tight_layout()
    path = f"{OUT}/fig1_structuring_elements.png"
    fig.savefig(path, bbox_inches='tight', dpi=130)
    plt.close(fig)
    print(f"[saved] {path}")
    return path


# ═══════════════════════════════════════════════════════════════════════
# FIG 2 — Erosi & Dilasi (variasi iterasi + boundary visualization)
# ═══════════════════════════════════════════════════════════════════════
def fig_erosi_dilasi(gray_a, binary_a):
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    iters = [1, 2, 3]

    fig, axes = plt.subplots(3, 7, figsize=(16, 7))
    fig.suptitle("Erosi & Dilasi — Variasi Iterasi (SE: Square 3×3) | Citra A",
                 fontsize=11, fontweight='bold')

    col_titles = (["Original"] +
                  [f"Erosi\niter={i}" for i in iters] +
                  [f"Dilasi\niter={i}" for i in iters])
    for ax, t in zip(axes[0], col_titles):
        ax.set_title(t, fontsize=8, pad=3)

    row_labels = ["Gray", "Binary\n(Otsu)", "Boundary\n(Grad)"]

    # Rows 0 & 1: gray and binary
    for row, img in enumerate([gray_a, binary_a]):
        axes[row][0].imshow(img, cmap='gray')
        axes[row][0].set_ylabel(row_labels[row], fontsize=8)
        for c, it in enumerate(iters, 1):
            eroded  = timed(f"erosi_iter{it}",  cv2.erode,  img, se, iterations=it)
            dilated = timed(f"dilasi_iter{it}", cv2.dilate, img, se, iterations=it)
            axes[row][c].imshow(eroded,  cmap='gray')
            axes[row][c+3].imshow(dilated, cmap='gray')

    # Row 2: boundary (morphological gradient per iteration)
    axes[2][0].imshow(binary_a, cmap='gray')
    axes[2][0].set_ylabel(row_labels[2], fontsize=8)
    for c, it in enumerate(iters, 1):
        eroded  = cv2.erode(binary_a,  se, iterations=it)
        dilated = cv2.dilate(binary_a, se, iterations=it)
        bound_e = cv2.subtract(binary_a, eroded)
        bound_d = cv2.subtract(dilated,  binary_a)
        axes[2][c].imshow(bound_e,  cmap='hot')
        axes[2][c+3].imshow(bound_d, cmap='hot')

    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])

    # Visual separator
    for ax in axes[:, 4]:
        for spine in ax.spines.values():
            spine.set_edgecolor('#3498db'); spine.set_linewidth(2)

    # Column group labels
    fig.text(0.28, 0.01, "◀  EROSI  ▶", ha='center', fontsize=9,
             color='#e74c3c', fontweight='bold')
    fig.text(0.72, 0.01, "◀  DILASI  ▶", ha='center', fontsize=9,
             color='#27ae60', fontweight='bold')

    plt.tight_layout()
    path = f"{OUT}/fig2_erosi_dilasi.png"
    fig.savefig(path, bbox_inches='tight', dpi=130)
    plt.close(fig)
    print(f"[saved] {path}")
    return path


# ═══════════════════════════════════════════════════════════════════════
# FIG 3 — Operasi Majemuk Citra A
# ═══════════════════════════════════════════════════════════════════════
def fig_compound_ops_A(gray_a, binary_a):
    se3  = cv2.getStructuringElement(cv2.MORPH_RECT,    (3, 3))
    se5  = cv2.getStructuringElement(cv2.MORPH_RECT,    (5, 5))
    se_c = cv2.getStructuringElement(cv2.MORPH_CROSS,   (5, 5))

    opening  = timed("opening_3",  cv2.morphologyEx, binary_a, cv2.MORPH_OPEN,     se3)
    closing  = timed("closing_5",  cv2.morphologyEx, binary_a, cv2.MORPH_CLOSE,    se5)
    gradient = timed("gradient_3", cv2.morphologyEx, binary_a, cv2.MORPH_GRADIENT, se3)
    tophat   = timed("tophat_5",   cv2.morphologyEx, gray_a,   cv2.MORPH_TOPHAT,   se5)
    blackhat = timed("blackhat_5", cv2.morphologyEx, gray_a,   cv2.MORPH_BLACKHAT, se5)

    # OCR pipeline
    blurred    = cv2.GaussianBlur(gray_a, (3, 3), 0)
    _, otsu    = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Insight: text=black, bg=white → closing fills broken strokes; small 2×2 SE safe
    se2        = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    ocr_clean  = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, se2)

    images = [binary_a, opening, closing, gradient, tophat, blackhat, ocr_clean]
    titles = ["Binary (Otsu)", "Opening 3×3\n(noise removal)",
              "Closing 5×5\n(fill holes)", "Gradient 3×3\n(boundary detect)",
              "Top Hat 5×5\n(bright detail)", "Black Hat 5×5\n(dark detail)",
              "OCR Pipeline\n(Gauss+Otsu+Close2×2)"]
    cmaps  = ['gray','gray','gray','hot','hot','hot','gray']

    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    fig.suptitle("Operasi Majemuk — Citra A (Dokumen Teks)", fontsize=11, fontweight='bold')
    axes_flat = list(axes.flat)
    for ax, img, title, cmap in zip(axes_flat, images, titles, cmaps):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axes_flat[len(images):]:
        ax.set_visible(False)

    plt.tight_layout()
    path = f"{OUT}/fig3_compound_ops_A.png"
    fig.savefig(path, bbox_inches='tight', dpi=130)
    plt.close(fig)
    print(f"[saved] {path}")
    return path, ocr_clean, otsu


# ═══════════════════════════════════════════════════════════════════════
# FIG 4 — Operasi Majemuk Citra B
# ═══════════════════════════════════════════════════════════════════════
def fig_compound_ops_B(gray_b):
    se5  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    se7  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    blurred = cv2.GaussianBlur(gray_b, (7, 7), 2)
    _, binary = cv2.threshold(blurred, 160, 255, cv2.THRESH_BINARY_INV)

    opening  = timed("coin_opening",  cv2.morphologyEx, binary, cv2.MORPH_OPEN,     se5)
    closing  = timed("coin_closing",  cv2.morphologyEx, binary, cv2.MORPH_CLOSE,    se7)
    gradient = timed("coin_gradient", cv2.morphologyEx, binary, cv2.MORPH_GRADIENT, se5)
    tophat   = timed("coin_tophat",   cv2.morphologyEx, gray_b,  cv2.MORPH_TOPHAT,  se7)
    blackhat = timed("coin_blackhat", cv2.morphologyEx, gray_b,  cv2.MORPH_BLACKHAT,se7)

    images = [binary, opening, closing, gradient, tophat, blackhat]
    titles = ["Binary Inv (th=160)", "Opening Ellipse 5×5\n(pisahkan koin)",
              "Closing Ellipse 7×7\n(isi lubang koin)", "Gradient 5×5\n(tepi koin)",
              "Top Hat 7×7\n(detail terang)", "Black Hat 7×7\n(detail gelap)"]
    cmaps  = ['gray','gray','gray','hot','hot','hot']

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    fig.suptitle("Operasi Majemuk — Citra B (Koin / Objek Overlapping)",
                 fontsize=11, fontweight='bold')
    for ax, img, title, cmap in zip(axes.flat, images, titles, cmaps):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])

    plt.tight_layout()
    path = f"{OUT}/fig4_compound_ops_B.png"
    fig.savefig(path, bbox_inches='tight', dpi=130)
    plt.close(fig)
    print(f"[saved] {path}")
    return path, closing


# ═══════════════════════════════════════════════════════════════════════
# OCR EVALUATION
# ═══════════════════════════════════════════════════════════════════════
REFERENCE = (
    "Teknologi Informasi adalah bidang yang mempelajari "
    "penggunaan teknologi komputer untuk mengelola memproses "
    "menyimpan dan menyebarkan informasi Perkembangan teknologi "
    "informasi berkembang sangat pesat dan membawa perubahan "
    "besar dalam kehidupan manusia Manfaat teknologi informasi "
    "antara lain meningkatkan efisiensi kerja memudahkan "
    "komunikasi serta mempercepat akses informasi dari berbagai "
    "belahan dunia Namun terdapat juga tantangan seperti "
    "keamanan data dan kesenjangan digital Oleh karena itu "
    "penting bagi kita untuk memahami dan memanfaatkan "
    "teknologi informasi secara bijak dan bertanggung jawab"
)

def word_accuracy(text, ref=REFERENCE):
    ref_words = set(ref.lower().split())
    ocr_words = set(text.lower().split())
    return len(ref_words & ocr_words) / max(len(ref_words), 1) * 100


def run_ocr_pipeline(gray_a):
    cfg = '--oem 3 --psm 6 -l eng'
    b   = cv2.GaussianBlur(gray_a, (3, 3), 0)
    _, otsu = cv2.threshold(b, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    se2     = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    se5     = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    # Pipeline 1: Raw gray
    t0 = time.perf_counter(); t1 = pytesseract.image_to_string(gray_a, config=cfg)
    tm1 = (time.perf_counter()-t0)*1000

    # Pipeline 2: Gaussian + Otsu
    t0 = time.perf_counter(); t2 = pytesseract.image_to_string(otsu, config=cfg)
    tm2 = (time.perf_counter()-t0)*1000

    # Pipeline 3: Morfologi — Otsu + Closing 2×2 (reconnects thin strokes)
    morph = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, se2)
    t0 = time.perf_counter(); t3 = pytesseract.image_to_string(morph, config=cfg)
    tm3 = (time.perf_counter()-t0)*1000

    # Pipeline 4: Top-Hat enhancement + Otsu (improves local contrast)
    tophat = cv2.morphologyEx(gray_a, cv2.MORPH_TOPHAT, se5)
    enhanced = cv2.add(gray_a, tophat)
    _, enh_bin = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t0 = time.perf_counter(); t4 = pytesseract.image_to_string(enh_bin, config=cfg)
    tm4 = (time.perf_counter()-t0)*1000

    results = {
        "Raw Gray":           (t1, tm1, word_accuracy(t1)),
        "Gaussian + Otsu":    (t2, tm2, word_accuracy(t2)),
        "Morfologi Pipeline\n(Otsu+Close 2×2)": (t3, tm3, word_accuracy(t3)),
        "Top Hat Enhanced":   (t4, tm4, word_accuracy(t4)),
    }
    return results, otsu, morph, enh_bin


# ═══════════════════════════════════════════════════════════════════════
# FIG 5 — OCR Before/After Comparison
# ═══════════════════════════════════════════════════════════════════════
def fig_ocr_comparison(gray_a, ocr_results, otsu, morph, enhanced_bin):
    imgs   = [gray_a, otsu, morph, enhanced_bin]
    labels = list(ocr_results.keys())

    fig = plt.figure(figsize=(14, 9))
    fig.suptitle("OCR Preprocessing Pipeline — Perbandingan Tahapan", fontsize=11, fontweight='bold')
    gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.6, wspace=0.35)

    for i, (img, lbl) in enumerate(zip(imgs, labels)):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(img, cmap='gray')
        acc = ocr_results[lbl][2]
        ax.set_title(f"{lbl.replace(chr(10),' ')}\nAkurasi: {acc:.1f}%", fontsize=7.5)
        ax.set_xticks([]); ax.set_yticks([])

    colors = ['#e74c3c','#f39c12','#27ae60','#2980b9']
    names  = [k.replace('\n',' ') for k in ocr_results.keys()]
    accs   = [v[2] for v in ocr_results.values()]
    times  = [v[1] for v in ocr_results.values()]

    ax_bar = fig.add_subplot(gs[1, :2])
    bars = ax_bar.bar(range(len(names)), accs, color=colors, width=0.6, edgecolor='white')
    ax_bar.set_xticks(range(len(names)))
    ax_bar.set_xticklabels(names, fontsize=7, rotation=12)
    ax_bar.set_ylabel("Word Accuracy (%)")
    ax_bar.set_title("Akurasi OCR per Pipeline", fontsize=9)
    ax_bar.set_ylim(0, 110)
    for bar, v in zip(bars, accs):
        ax_bar.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
                    f"{v:.1f}%", ha='center', va='bottom', fontsize=8)

    ax_t = fig.add_subplot(gs[1, 2:])
    ax_t.bar(range(len(names)), times, color=colors, width=0.6, edgecolor='white')
    ax_t.set_xticks(range(len(names)))
    ax_t.set_xticklabels(names, fontsize=7, rotation=12)
    ax_t.set_ylabel("Waktu OCR (ms)")
    ax_t.set_title("Waktu Komputasi OCR", fontsize=9)

    ax_tab = fig.add_subplot(gs[2, :])
    ax_tab.axis('off')
    notes = [
        "Baseline — noise langsung diproses Tesseract",
        "Blur mengurangi high-freq noise sebelum threshold",
        "Closing 2×2 reconnects thin character strokes",
        "Top Hat meningkatkan kontras lokal teks",
    ]
    rows  = [[n, f"{a:.1f}", f"{t:.1f}", note]
             for n, a, t, note in zip(names, accs, times, notes)]
    tbl = ax_tab.table(cellText=rows,
                       colLabels=["Pipeline","Word Acc (%)", "Waktu (ms)", "Keterangan"],
                       loc='center', cellLoc='center')
    tbl.auto_set_font_size(False); tbl.set_fontsize(8); tbl.scale(1, 1.5)
    for j in range(4):
        tbl[(0,j)].set_facecolor('#2c3e50')
        tbl[(0,j)].set_text_props(color='white', fontweight='bold')
    for i in range(1, len(rows)+1):
        bg = '#eafaf1' if i%2==0 else '#fdfefe'
        for j in range(4):
            tbl[(i,j)].set_facecolor(bg)

    plt.tight_layout()
    path = f"{OUT}/fig5_ocr_comparison.png"
    fig.savefig(path, bbox_inches='tight', dpi=130)
    plt.close(fig)
    print(f"[saved] {path}")
    return path


# ═══════════════════════════════════════════════════════════════════════
# FIG 6 — Watershed + Hough untuk Counting Koin
# ═══════════════════════════════════════════════════════════════════════
def fig_coin_counting(gray_b, img_b_color):
    se5  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    se7  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    se11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

    # Step 1: Threshold
    blurred = cv2.GaussianBlur(gray_b, (7, 7), 2)
    _, binary = cv2.threshold(blurred, 160, 255, cv2.THRESH_BINARY_INV)

    # Step 2: Morphological clean
    cleaned = cv2.morphologyEx(binary,  cv2.MORPH_OPEN,  se5, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, se7, iterations=2)

    # Step 3: Distance Transform
    dist = cv2.distanceTransform(cleaned, cv2.DIST_L2, 5)
    dist_norm = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Step 4: Sure foreground / background for Watershed
    _, sure_fg = cv2.threshold(dist, 0.45 * dist.max(), 255, 0)
    sure_fg    = sure_fg.astype(np.uint8)
    sure_bg    = cv2.dilate(cleaned, se11, iterations=3)
    unknown    = cv2.subtract(sure_bg, sure_fg)

    _, markers = cv2.connectedComponents(sure_fg)
    markers += 1
    markers[unknown == 255] = 0

    img_ws = img_b_color.copy()
    markers_ws = cv2.watershed(img_ws, markers.copy())
    ws_count = int(markers_ws.max()) - 1

    # Step 5: Hough Circles (more reliable for round coins)
    circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp=1.5, minDist=50,
                                param1=80, param2=42, minRadius=30, maxRadius=65)
    hough_count = len(circles[0]) if circles is not None else 0

    # Draw Hough result
    hough_vis = img_b_color.copy()
    if circles is not None:
        circles_int = np.round(circles[0]).astype(int)
        for i, (x, y, r) in enumerate(circles_int):
            cv2.circle(hough_vis, (x, y), r,   (0, 255, 0), 2)
            cv2.circle(hough_vis, (x, y), 3,   (0, 0, 255), -1)
            cv2.putText(hough_vis, str(i+1), (x-8, y+4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)

    # Draw Watershed result
    result_ws = img_b_color.copy()
    result_ws[markers_ws == -1] = [255, 0, 0]
    np.random.seed(42)
    result_colored = img_b_color.copy()
    for label in range(2, markers_ws.max()+1):
        color = np.random.randint(50, 220, 3).tolist()
        result_colored[markers_ws == label] = color
    result_colored[markers_ws == -1] = [255, 0, 0]

    panels = [
        (cv2.cvtColor(img_b_color, cv2.COLOR_BGR2RGB), "Citra Original", None),
        (binary,   "Threshold Inv (th=160)", 'gray'),
        (cleaned,  "Opening+Closing\n(Morphological Clean)", 'gray'),
        (dist_norm,"Distance Transform", 'jet'),
        (sure_fg,  "Sure Foreground\n(thresh=0.45×max)", 'gray'),
        (cv2.cvtColor(result_colored, cv2.COLOR_BGR2RGB),
         f"Watershed ({ws_count} region)", None),
        (cv2.cvtColor(hough_vis, cv2.COLOR_BGR2RGB),
         f"Hough Circles ({hough_count} koin)", None),
        (cv2.cvtColor(result_ws, cv2.COLOR_BGR2RGB),
         "Watershed Boundaries\n(merah = batas)", None),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(15, 8))
    fig.suptitle(
        f"Segmentasi & Counting Koin | Watershed: {ws_count} reg | Hough: {hough_count} koin",
        fontsize=11, fontweight='bold')
    for ax, (img, title, cmap) in zip(axes.flat, panels):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])

    plt.tight_layout()
    path = f"{OUT}/fig6_coin_counting.png"
    fig.savefig(path, bbox_inches='tight', dpi=130)
    plt.close(fig)
    print(f"[saved] {path}")
    return path, hough_count, ws_count


# ═══════════════════════════════════════════════════════════════════════
# FIG 7 — SE Variation on Citra A (Opening)
# ═══════════════════════════════════════════════════════════════════════
def fig_se_variation_A(binary_a):
    fig, axes = plt.subplots(3, 3, figsize=(11, 9))
    fig.suptitle("Pengaruh Variasi SE — Opening pada Citra A (Dokumen Teks)",
                 fontsize=11, fontweight='bold')
    for ax, (name, se) in zip(axes.flat, SE_CONFIGS):
        result = cv2.morphologyEx(binary_a, cv2.MORPH_OPEN, se)
        pixels_removed = int((binary_a == 0).sum()) - int((result == 0).sum())
        ax.imshow(result, cmap='gray')
        ax.set_title(f"{name}\nRemoved: {pixels_removed:+d} px", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    path = f"{OUT}/fig7_se_variation_A.png"
    fig.savefig(path, bbox_inches='tight', dpi=130)
    plt.close(fig)
    print(f"[saved] {path}")
    return path


# ═══════════════════════════════════════════════════════════════════════
# FIG 8 — SE Variation on Citra B (Closing)
# ═══════════════════════════════════════════════════════════════════════
def fig_se_variation_B(binary_b):
    fig, axes = plt.subplots(3, 3, figsize=(11, 9))
    fig.suptitle("Pengaruh Variasi SE — Closing pada Citra B (Koin)",
                 fontsize=11, fontweight='bold')
    for ax, (name, se) in zip(axes.flat, SE_CONFIGS):
        result = cv2.morphologyEx(binary_b, cv2.MORPH_CLOSE, se)
        ax.imshow(result, cmap='gray')
        ax.set_title(name, fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    path = f"{OUT}/fig8_se_variation_B.png"
    fig.savefig(path, bbox_inches='tight', dpi=130)
    plt.close(fig)
    print(f"[saved] {path}")
    return path


# ═══════════════════════════════════════════════════════════════════════
# FIG 9 — Timing & Trade-off
# ═══════════════════════════════════════════════════════════════════════
def fig_timing_analysis(binary_a, binary_b):
    se3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    se5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    se7 = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))

    ops = {
        "Erosi 3×3":     lambda: cv2.erode(binary_a, se3),
        "Erosi 5×5":     lambda: cv2.erode(binary_a, se5),
        "Erosi 7×7":     lambda: cv2.erode(binary_a, se7),
        "Dilasi 3×3":    lambda: cv2.dilate(binary_a, se3),
        "Dilasi 5×5":    lambda: cv2.dilate(binary_a, se5),
        "Dilasi 7×7":    lambda: cv2.dilate(binary_a, se7),
        "Opening 3×3":   lambda: cv2.morphologyEx(binary_a, cv2.MORPH_OPEN,     se3),
        "Opening 5×5":   lambda: cv2.morphologyEx(binary_a, cv2.MORPH_OPEN,     se5),
        "Closing 3×3":   lambda: cv2.morphologyEx(binary_a, cv2.MORPH_CLOSE,    se3),
        "Closing 5×5":   lambda: cv2.morphologyEx(binary_a, cv2.MORPH_CLOSE,    se5),
        "Gradient 3×3":  lambda: cv2.morphologyEx(binary_a, cv2.MORPH_GRADIENT, se3),
        "Top Hat 5×5":   lambda: cv2.morphologyEx(binary_a, cv2.MORPH_TOPHAT,   se5),
        "Black Hat 5×5": lambda: cv2.morphologyEx(binary_a, cv2.MORPH_BLACKHAT, se5),
    }
    REPS = 15
    times_ms = {}
    for name, func in ops.items():
        t0 = time.perf_counter()
        for _ in range(REPS):
            func()
        times_ms[name] = (time.perf_counter() - t0) / REPS * 1000

    # Trade-off analysis: noise removed vs character distortion
    b = cv2.GaussianBlur(binary_a, (3,3), 0)
    _, ref = cv2.threshold(b, 127, 255, cv2.THRESH_BINARY)
    se_list   = [se3, se5, se7]
    se_labels = ["3×3","5×5","7×7"]
    noise_r, char_l = [], []
    for se in se_list:
        opened   = cv2.morphologyEx(ref, cv2.MORPH_OPEN, se)
        dif      = cv2.subtract(ref, opened)          # pixels removed by opening
        # Small isolated components in diff = noise; large = character strokes
        _, comp_map, stats, _ = cv2.connectedComponentsWithStats(dif)
        noise_px = int(sum(1 for s in stats[1:] if s[cv2.CC_STAT_AREA] < 10))
        char_px  = int(sum(1 for s in stats[1:] if s[cv2.CC_STAT_AREA] >= 10))
        noise_r.append(noise_px)
        char_l.append(char_px)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))
    fig.suptitle("Analisis Waktu Komputasi & Trade-off Noise vs Deformasi",
                 fontsize=11, fontweight='bold')

    colors_t = plt.cm.RdYlGn(np.linspace(0.85, 0.25, len(times_ms)))
    ax1.barh(list(times_ms.keys()), list(times_ms.values()),
             color=colors_t, edgecolor='white')
    ax1.set_xlabel(f"Waktu rata-rata (ms, n={REPS})")
    ax1.set_title("Waktu Komputasi per Operasi Morfologi")
    for i, (name, v) in enumerate(times_ms.items()):
        ax1.text(v + 0.002, i, f"{v:.3f}", va='center', fontsize=7)

    x = np.arange(len(se_labels))
    w = 0.35
    ax2.bar(x - w/2, noise_r, w, label='Noise spot dihapus', color='#27ae60', edgecolor='white')
    ax2.bar(x + w/2, char_l,  w, label='Stroke karakter terdampak', color='#e74c3c', edgecolor='white')
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Opening {n}" for n in se_labels])
    ax2.set_ylabel("Jumlah Komponen")
    ax2.set_title("Trade-off: Noise Removal vs Deformasi Karakter\n(Opening pada Binary Citra A)")
    ax2.legend(fontsize=9)

    plt.tight_layout()
    path = f"{OUT}/fig9_timing_tradeoff.png"
    fig.savefig(path, bbox_inches='tight', dpi=130)
    plt.close(fig)
    print(f"[saved] {path}")
    return path


# ═══════════════════════════════════════════════════════════════════════
# FIG 10 — Laporan Ringkas / Summary
# ═══════════════════════════════════════════════════════════════════════
def fig_summary(ocr_results, hough_count, ws_count):
    MANUAL = 25  # estimasi manual dari foto

    fig = plt.figure(figsize=(14, 10))
    fig.patch.set_facecolor('#1a1a2e')
    fig.suptitle("LAPORAN RINGKAS — Pipeline Morfologi OCR & Counting Objek",
                 fontsize=13, fontweight='bold', color='white', y=0.98)

    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.35)

    # ── OCR table ──
    ax_ocr = fig.add_subplot(gs[0, :2])
    ax_ocr.set_facecolor('#16213e'); ax_ocr.axis('off')
    ax_ocr.set_title("Tabel Akurasi OCR", color='white', fontweight='bold', pad=6)
    rows = [[k.replace('\n',' '), f"{v[2]:.1f}%", f"{v[1]:.1f} ms"]
            for k, v in ocr_results.items()]
    tbl = ax_ocr.table(cellText=rows, colLabels=["Pipeline","Word Acc","Waktu OCR"],
                       loc='center', cellLoc='center')
    tbl.auto_set_font_size(False); tbl.set_fontsize(8.5); tbl.scale(1, 1.6)
    for j in range(3):
        tbl[(0,j)].set_facecolor('#0f3460')
        tbl[(0,j)].set_text_props(color='white', fontweight='bold')
    for i in range(1, len(rows)+1):
        bg = '#1a1a2e' if i%2 else '#16213e'
        for j in range(3):
            tbl[(i,j)].set_facecolor(bg)
            tbl[(i,j)].set_text_props(color='#ecf0f1')
    best = max(ocr_results, key=lambda k: ocr_results[k][2])
    ax_ocr.text(0.5, -0.1, f"✓ Pipeline Terbaik: {best.replace(chr(10),' ')}",
                ha='center', transform=ax_ocr.transAxes,
                color='#2ecc71', fontsize=9, fontweight='bold')

    # ── Counting table ──
    ax_cnt = fig.add_subplot(gs[0, 2])
    ax_cnt.set_facecolor('#16213e'); ax_cnt.axis('off')
    ax_cnt.set_title("Counting Koin", color='white', fontweight='bold', pad=6)
    cnt_rows = [
        ["Manual",    str(MANUAL), "100% (ref)"],
        ["Hough",     str(hough_count),
         f"{min(hough_count,MANUAL)/max(hough_count,MANUAL)*100:.0f}%"],
        ["Watershed", str(ws_count),
         f"{min(ws_count,MANUAL)/max(ws_count,MANUAL)*100:.0f}%"],
    ]
    tbl2 = ax_cnt.table(cellText=cnt_rows,
                        colLabels=["Metode","Count","Akurasi"],
                        loc='center', cellLoc='center')
    tbl2.auto_set_font_size(False); tbl2.set_fontsize(8); tbl2.scale(1, 1.6)
    for j in range(3):
        tbl2[(0,j)].set_facecolor('#0f3460')
        tbl2[(0,j)].set_text_props(color='white', fontweight='bold')
    for i in range(1, 4):
        for j in range(3):
            tbl2[(i,j)].set_facecolor('#1a1a2e')
            tbl2[(i,j)].set_text_props(color='#ecf0f1')

    # ── Rekomendasi Pipeline ──
    ax_rec = fig.add_subplot(gs[1, :])
    ax_rec.set_facecolor('#0f3460'); ax_rec.axis('off')
    ax_rec.set_title("Rekomendasi Pipeline Optimal", color='#f1c40f',
                     fontweight='bold', fontsize=10, pad=6)
    rec = (
        "OCR PREPROCESSING (Citra A — Teks Dokumen):\n"
        "  1. Grayscale  →  2. Gaussian Blur (3×3)  →  3. Otsu Threshold\n"
        "  4. Closing (RECT 2×2)  →  5. Tesseract OCR (PSM=6, OEM=3)\n"
        "  Insight: Closing 2×2 merekonstruksi stroke tipis tanpa merusak karakter.\n\n"
        "OBJECT COUNTING (Citra B — Koin Overlapping):\n"
        "  1. Grayscale  →  2. GaussianBlur (7×7, σ=2)  →  3. Threshold Inv (th=160)\n"
        "  4. Opening (ELLIPSE 5×5, iter=2)  →  5. Closing (ELLIPSE 7×7, iter=2)\n"
        "  6. Distance Transform  →  7. Sure FG (0.45×max)  →  8. Watershed\n"
        "  9. Hough Circles (dp=1.5, p2=42) sebagai validasi independen"
    )
    ax_rec.text(0.02, 0.5, rec, ha='left', va='center',
                transform=ax_rec.transAxes,
                color='#ecf0f1', fontsize=9, fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#16213e', alpha=0.9))

    # ── Analisis SE ──
    ax_se = fig.add_subplot(gs[2, :])
    ax_se.set_facecolor('#16213e'); ax_se.axis('off')
    ax_se.set_title("Analisis Pengaruh Structuring Element & Trade-off",
                    color='#f1c40f', fontweight='bold', fontsize=10, pad=6)
    se_txt = (
        "SIZE    │ 3×3 = detail terjaga, cocok untuk teks halus                   │ 5×5 = seimbang, umum digunakan\n"
        "        │ 7×7 = agresif, risiko deformasi karakter / penggabungan objek  │\n"
        "SHAPE   │ Square  = isotropik, cocok untuk teks dan objek geometris       │ Cross   = hanya koneksi H/V\n"
        "        │ Ellipse = cocok untuk objek bulat (koin, sel, partikel)         │\n\n"
        "TRADE-OFF:\n"
        "  Opening kecil (3×3): noise removal baik, deformasi minimal → DIREKOMENDASIKAN untuk OCR\n"
        "  Opening besar (7×7): hapus lebih banyak noise tapi stroke tipis hilang → HINDARI untuk teks\n"
        "  Closing besar (7×7 Ellipse): isi lubang koin dengan baik → DIREKOMENDASIKAN untuk counting"
    )
    ax_se.text(0.02, 0.5, se_txt, ha='left', va='center',
               transform=ax_se.transAxes,
               color='#ecf0f1', fontsize=8.5, fontfamily='monospace',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='#1a1a2e', alpha=0.9))

    path = f"{OUT}/fig10_summary_report.png"
    fig.savefig(path, bbox_inches='tight', dpi=130, facecolor='#1a1a2e')
    plt.close(fig)
    print(f"[saved] {path}")
    return path


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════
def main():
    print("=" * 62)
    print("  Pipeline Morfologi — OCR & Object Counting")
    print("=" * 62)

    # Load
    img_a_bgr = cv2.imread(IMG_A)
    img_b_bgr = cv2.imread(IMG_B)
    gray_a    = cv2.cvtColor(img_a_bgr, cv2.COLOR_BGR2GRAY)
    gray_b    = cv2.cvtColor(img_b_bgr, cv2.COLOR_BGR2GRAY)

    b_a = cv2.GaussianBlur(gray_a, (3,3), 0)
    _, binary_a = cv2.threshold(b_a, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    b_b = cv2.GaussianBlur(gray_b, (7,7), 2)
    _, binary_b = cv2.threshold(b_b, 160, 255, cv2.THRESH_BINARY_INV)

    print("\n[1/10] Structuring Elements...")
    fig_structuring_elements()

    print("[2/10] Erosi & Dilasi...")
    fig_erosi_dilasi(gray_a, binary_a)

    print("[3/10] Operasi Majemuk Citra A...")
    _, ocr_clean, otsu_a = fig_compound_ops_A(gray_a, binary_a)

    print("[4/10] Operasi Majemuk Citra B...")
    _, morph_b = fig_compound_ops_B(gray_b)

    print("[5/10] OCR Evaluation...")
    ocr_results, otsu_a2, morph_a, enh_a = run_ocr_pipeline(gray_a)
    for name, (_, t, acc) in ocr_results.items():
        print(f"  {name.replace(chr(10),' '):35s}| Acc:{acc:6.1f}% | Time:{t:8.1f}ms")

    print("[6/10] OCR Comparison Figure...")
    fig_ocr_comparison(gray_a, ocr_results, otsu_a2, morph_a, enh_a)

    print("[7/10] Coin Counting (Watershed + Hough)...")
    _, hough_count, ws_count = fig_coin_counting(gray_b, img_b_bgr)
    print(f"  Hough: {hough_count} koin | Watershed: {ws_count} region")

    print("[8/10] SE Variation A (Opening)...")
    fig_se_variation_A(binary_a)

    print("[9/10] SE Variation B (Closing)...")
    fig_se_variation_B(binary_b)

    print("[9b/10] Timing & Trade-off...")
    fig_timing_analysis(binary_a, binary_b)

    print("[10/10] Summary Report...")
    fig_summary(ocr_results, hough_count, ws_count)

    print("\n" + "=" * 62)
    print("  SELESAI — output:", OUT)
    print("=" * 62)

if __name__ == "__main__":
    main()