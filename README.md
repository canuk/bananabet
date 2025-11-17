# Bananabet Font

A fun banana-styled alphabet font where each letter is drawn to look like bananas.

## Credits

Original artwork by **2Chrispy** from the Donkey Kong community.

**Sources:**
- [Reddit: High Quality Bananabet](https://www.reddit.com/r/donkeykong/comments/1lqd485/a_high_quality_version_of_the_bananabet/)
- [YouTube: 2Chrispy's Video](https://youtu.be/W8KuS1eLIQM?si=Ikuz57CuLI9Vwoi2)

## Installation

Simply download `bananabet.ttf` and install it on your system:
- **macOS**: Double-click the font file and click "Install Font"
- **Windows**: Right-click the font file and select "Install"
- **Linux**: Copy to `~/.fonts/` or use your system's font manager

## Building from Source

### Requirements

- Python 3.x
- OpenCV (`cv2`)
- NumPy
- fontTools
- Pillow (PIL)

Install dependencies:
```bash
pip install opencv-python numpy fonttools pillow
```

### Build the Font

```bash
python3 build_bananabet_font.py
```

This will generate `bananabet.ttf` from the PNG images in the `glyphs/` directory.

## License

Based on original artwork by 2Chrispy. Font conversion for educational purposes.
