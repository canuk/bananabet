import os
from pathlib import Path

import cv2
import numpy as np
from fontTools.ttLib import TTFont, newTable
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib.tables._c_m_a_p import CmapSubtable
from fontTools.ttLib.tables.O_S_2f_2 import Panose

# -------------------------
# Config
# -------------------------
EM_SIZE = 1000          # Font em size
ASCENT = 800
DESCENT = -200
GLYPH_DIR = Path("glyphs")
OUTPUT_TTF = "bananabet.ttf"

LOWERCASE = [chr(c) for c in range(ord("a"), ord("z") + 1)]
UPPERCASE = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
LETTERS = LOWERCASE + UPPERCASE


def load_and_clean_mask(path: Path) -> np.ndarray:
    """
    Load a glyph PNG and produce a clean binary mask:
    255 = letter, 0 = background.
    Uses color-based thresholding to isolate the brown letter color.
    """
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not read {path}")

    # Target brown color in BGR format: #5B3A16 -> RGB(91,58,22) -> BGR(22,58,91)
    target_bgr = np.array([22, 58, 91], dtype=np.uint8)

    if img.ndim == 2:
        # Grayscale - fallback to simple threshold
        _, mask = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    else:
        if img.shape[2] == 4:
            # RGBA - extract RGB channels
            b, g, r, alpha = cv2.split(img)
            bgr = cv2.merge((b, g, r))
        else:
            # RGB
            bgr = img
            alpha = None

        # Create mask for letter pixels (brown or black)
        # Brown range for most letters
        lower_brown = np.array([10, 30, 60], dtype=np.uint8)
        upper_brown = np.array([60, 90, 120], dtype=np.uint8)
        mask_brown = cv2.inRange(bgr, lower_brown, upper_brown)

        # Black/dark range for some letters (v, z)
        lower_black = np.array([0, 0, 0], dtype=np.uint8)
        upper_black = np.array([50, 50, 50], dtype=np.uint8)
        mask_black = cv2.inRange(bgr, lower_black, upper_black)

        # Combine both masks
        mask = cv2.bitwise_or(mask_brown, mask_black)

        # If alpha channel exists, combine with it
        if alpha is not None:
            # Only keep pixels that have both color AND opacity
            mask = cv2.bitwise_and(mask, alpha)

    # Light morphological operations to clean up
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    return mask


def mask_to_glyph(mask: np.ndarray,
                  target_height: int = ASCENT - 100,
                  advance_width: int = 600):
    """
    Convert a binary glyph mask into a TrueType glyph.

    - Scales glyph to target_height.
    - Places it on the baseline.
    - Tightly crops to actual content for better spacing.
    """
    h, w = mask.shape

    # Find contours with hierarchy to capture holes (RETR_CCOMP for outer + holes)
    contours, hierarchy = cv2.findContours(
        mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
    )

    if not contours:
        # Empty glyph
        pen = TTGlyphPen(None)
        glyph = pen.glyph()
        return glyph, advance_width

    # Find the bounding box of all contours (tight crop)
    all_points = np.vstack([cnt.squeeze() for cnt in contours if cnt.squeeze().ndim == 2])
    x_min, y_min = all_points.min(axis=0)
    x_max, y_max = all_points.max(axis=0)

    # Dimensions of the actual glyph content
    content_w = x_max - x_min
    content_h = y_max - y_min

    # Compute scale to fit target height
    scale = float(target_height) / float(content_h)
    scaled_w = int(content_w * scale)

    # Add minimal padding for breathing room
    padding = 20
    width = scaled_w + (padding * 2)

    x_offset = padding
    y_offset = 0  # align bottom of original image with baseline

    pen = TTGlyphPen(None)

    # Process contours with hierarchy
    # hierarchy[0][i] = [next, previous, first_child, parent]
    # If parent == -1, it's an outer contour
    # If parent >= 0, it's a hole
    for i, cnt in enumerate(contours):
        cnt = cnt.squeeze()
        if cnt.ndim != 2 or len(cnt) < 3:
            continue

        # Move to first point (offset by crop bounds)
        x0 = int((cnt[0][0] - x_min) * scale) + x_offset
        y0 = int((content_h - (cnt[0][1] - y_min)) * scale) + y_offset  # flip y: image y↓, font y↑
        pen.moveTo((x0, y0))

        # Draw lines through remaining points
        for (x, y) in cnt[1:]:
            xx = int((x - x_min) * scale) + x_offset
            yy = int((content_h - (y - y_min)) * scale) + y_offset
            pen.lineTo((xx, yy))

        pen.closePath()

    glyph = pen.glyph()
    return glyph, width


def build_font():
    font = TTFont()
    font.sfntVersion = "\x00\x01\x00\x00"  # TrueType font version

    # -------------------------
    # Glyph order
    # -------------------------
    glyph_order = [".notdef"] + LETTERS
    font.setGlyphOrder(glyph_order)

    # -------------------------
    # glyf + loca + hmtx tables
    # -------------------------
    glyf = newTable("glyf")
    glyf.glyphs = {}
    font["glyf"] = glyf

    loca = newTable("loca")
    font["loca"] = loca

    hmtx = newTable("hmtx")
    hmtx.metrics = {}
    font["hmtx"] = hmtx

    # .notdef: simple rectangle
    notdef_pen = TTGlyphPen(None)
    notdef_pen.moveTo((100, 0))
    notdef_pen.lineTo((900, 0))
    notdef_pen.lineTo((900, 700))
    notdef_pen.lineTo((100, 700))
    notdef_pen.closePath()
    glyf.glyphs[".notdef"] = notdef_pen.glyph()
    hmtx.metrics[".notdef"] = (EM_SIZE, 0)

    # Build glyphs for lowercase
    for ch in LOWERCASE:
        png_path = GLYPH_DIR / f"{ch}.png"
        if not png_path.exists():
            print(f"WARNING: Missing {png_path}, creating empty glyph for '{ch}'.")
            pen = TTGlyphPen(None)
            glyph = pen.glyph()
            advance = 600
        else:
            mask = load_and_clean_mask(png_path)
            glyph, advance = mask_to_glyph(mask)

        glyf.glyphs[ch] = glyph
        hmtx.metrics[ch] = (advance, 0)

    # Map uppercase to use the same glyphs as lowercase
    for lowercase_ch, uppercase_ch in zip(LOWERCASE, UPPERCASE):
        glyf.glyphs[uppercase_ch] = glyf.glyphs[lowercase_ch]
        hmtx.metrics[uppercase_ch] = hmtx.metrics[lowercase_ch]

    # -------------------------
    # head
    # -------------------------
    head = newTable("head")
    head.tableVersion = 1.0
    head.fontRevision = 1.0
    head.checkSumAdjustment = 0
    head.magicNumber = 0x5F0F3CF5
    head.flags = 0b0000000000001011
    head.unitsPerEm = EM_SIZE
    head.created = 3786451200  # 2050-01-01 in Apple epoch (1904)
    head.modified = 3786451200
    head.xMin = 0
    head.yMin = DESCENT
    head.xMax = EM_SIZE
    head.yMax = ASCENT
    head.macStyle = 0
    head.lowestRecPPEM = 8
    head.fontDirectionHint = 2
    head.indexToLocFormat = 0
    head.glyphDataFormat = 0
    font["head"] = head

    # hhea
    hhea = newTable("hhea")
    hhea.tableVersion = 0x00010000
    hhea.ascent = ASCENT
    hhea.descent = DESCENT
    hhea.lineGap = 0
    hhea.advanceWidthMax = EM_SIZE
    hhea.minLeftSideBearing = 0
    hhea.minRightSideBearing = 0
    hhea.xMaxExtent = EM_SIZE
    hhea.caretSlopeRise = 1
    hhea.caretSlopeRun = 0
    hhea.caretOffset = 0
    hhea.reserved0 = 0
    hhea.reserved1 = 0
    hhea.reserved2 = 0
    hhea.reserved3 = 0
    hhea.metricDataFormat = 0
    hhea.numberOfHMetrics = len(glyph_order)
    font["hhea"] = hhea

    # maxp
    maxp = newTable("maxp")
    maxp.tableVersion = 0x00010000
    maxp.numGlyphs = len(glyph_order)
    maxp.maxPoints = 0
    maxp.maxContours = 0
    maxp.maxCompositePoints = 0
    maxp.maxCompositeContours = 0
    maxp.maxZones = 2
    maxp.maxTwilightPoints = 0
    maxp.maxStorage = 0
    maxp.maxFunctionDefs = 0
    maxp.maxInstructionDefs = 0
    maxp.maxStackElements = 0
    maxp.maxSizeOfInstructions = 0
    maxp.maxComponentElements = 0
    maxp.maxComponentDepth = 0
    font["maxp"] = maxp

    # OS/2
    os2 = newTable("OS/2")
    os2.version = 4
    os2.xAvgCharWidth = 600
    os2.usWeightClass = 400
    os2.usWidthClass = 5
    os2.fsType = 0
    os2.ySubscriptXSize = 650
    os2.ySubscriptYSize = 699
    os2.ySubscriptXOffset = 0
    os2.ySubscriptYOffset = 140
    os2.ySuperscriptXSize = 650
    os2.ySuperscriptYSize = 699
    os2.ySuperscriptXOffset = 0
    os2.ySuperscriptYOffset = 479
    os2.yStrikeoutSize = 49
    os2.yStrikeoutPosition = 258
    os2.sFamilyClass = 0
    panose = Panose()
    panose.bFamilyType = 0
    panose.bSerifStyle = 0
    panose.bWeight = 0
    panose.bProportion = 0
    panose.bContrast = 0
    panose.bStrokeVariation = 0
    panose.bArmStyle = 0
    panose.bLetterForm = 0
    panose.bMidline = 0
    panose.bXHeight = 0
    os2.panose = panose
    os2.ulUnicodeRange1 = 0
    os2.ulUnicodeRange2 = 0
    os2.ulUnicodeRange3 = 0
    os2.ulUnicodeRange4 = 0
    os2.achVendID = 'NONE'
    os2.fsSelection = 0b01000000
    os2.usFirstCharIndex = ord('a')
    os2.usLastCharIndex = ord('z')
    os2.sTypoAscender = ASCENT
    os2.sTypoDescender = DESCENT
    os2.sTypoLineGap = 0
    os2.usWinAscent = ASCENT
    os2.usWinDescent = -DESCENT
    os2.ulCodePageRange1 = 0x00000001
    os2.ulCodePageRange2 = 0x00000000
    os2.sxHeight = 500
    os2.sCapHeight = ASCENT
    os2.usDefaultChar = 0
    os2.usBreakChar = 32
    os2.usMaxContext = 0
    font["OS/2"] = os2

    # post
    post = newTable("post")
    post.formatType = 3.0
    post.italicAngle = 0
    post.underlinePosition = -75
    post.underlineThickness = 50
    post.isFixedPitch = 0
    post.minMemType42 = 0
    post.maxMemType42 = 0
    post.minMemType1 = 0
    post.maxMemType1 = 0
    font["post"] = post

    # cmap (unicode mapping)
    cmap_table = newTable("cmap")
    cmap_table.tableVersion = 0
    cmap_table.tables = []

    cmap = CmapSubtable.newSubtable(4)
    cmap.platformID = 3       # Windows
    cmap.platEncID = 1        # Unicode BMP
    cmap.language = 0
    cmap.cmap = {ord(ch): ch for ch in LETTERS}

    cmap_table.tables.append(cmap)
    font["cmap"] = cmap_table
    
    # name table
    name = newTable("name")
    name.names = []

    def add_name(name_id, string):
        for platformID, platEncID, langID in [(3, 1, 0x409), (1, 0, 0)]:
            name.setName(string, name_id, platformID, platEncID, langID)

    add_name(1, "Bananabet")                    # Font Family
    add_name(2, "Regular")                      # Subfamily
    add_name(4, "Bananabet Regular")            # Full Font Name
    add_name(5, "Version 1.0")                  # Version
    add_name(6, "Bananabet-Regular")            # PostScript Name
    add_name(9, "2Chrispy")                     # Designer
    add_name(10, "Banana-styled alphabet font. Original artwork from 2Chrispy's Donkey Kong video. Sources: https://www.reddit.com/r/donkeykong/comments/1lqd485/a_high_quality_version_of_the_bananabet/ and https://youtu.be/W8KuS1eLIQM") # Description
    add_name(11, "https://www.reddit.com/r/donkeykong/comments/1lqd485/a_high_quality_version_of_the_bananabet/")    # Vendor URL
    add_name(12, "https://youtu.be/W8KuS1eLIQM?si=Ikuz57CuLI9Vwoi2") # Designer URL
    add_name(13, "Based on original artwork by 2Chrispy. Font conversion for educational purposes.")  # License Description

    font["name"] = name

    # gasp table (grid-fitting and scan-conversion procedure)
    gasp = newTable("gasp")
    gasp.gaspRange = {65535: 15}  # All sizes: use gridfitting, symmetric smoothing
    font["gasp"] = gasp

    # Recalculate bounding boxes and timestamps
    font.recalcBBoxes = True
    font.recalcTimestamp = False  # Let fontTools handle this

    # Save
    font.save(OUTPUT_TTF)
    print(f"Saved font to {OUTPUT_TTF}")


if __name__ == "__main__":
    if not GLYPH_DIR.exists():
        raise SystemExit(
            f"Directory {GLYPH_DIR} does not exist. "
            f"Create it and put a.png..z.png inside."
        )
    build_font()

