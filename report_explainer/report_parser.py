"""
report_parser.py — Extract text from medical reports (PDF / images)

Supports:
  - PDF files via pdfplumber (no external tool needed)
  - Image files (JPG, PNG) via pytesseract + Pillow
    * Requires Tesseract OCR installed on the system
    * Falls back gracefully if Tesseract is missing
"""
import os
import re
import io

# ── Optional imports (fail gracefully) ───────────────────────────────────────
try:
    import pdfplumber
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False

try:
    from PIL import Image, ImageEnhance, ImageFilter
    import pytesseract
    OCR_SUPPORT = True
    
    # Auto-configure path on Windows standard installations
    import sys
    import os
    if sys.platform == 'win32':
        default_tesseract = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        if os.path.exists(default_tesseract):
            pytesseract.pytesseract.tesseract_cmd = default_tesseract
except ImportError:
    OCR_SUPPORT = False

ALLOWED_EXTENSIONS = {'.pdf', '.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}


def allowed_file(filename: str) -> bool:
    ext = os.path.splitext(filename.lower())[1]
    return ext in ALLOWED_EXTENSIONS


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text from PDF bytes using pdfplumber."""
    if not PDF_SUPPORT:
        raise RuntimeError("pdfplumber not installed. Run: pip install pdfplumber")
    
    text_parts = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                text_parts.append(text)
    return "\n".join(text_parts)


def preprocess_image(img: "Image.Image") -> "Image.Image":
    """Enhance image quality for better OCR accuracy."""
    img = img.convert("L")                                      # grayscale
    img = ImageEnhance.Contrast(img).enhance(2.0)              # boost contrast
    img = img.filter(ImageFilter.SHARPEN)                       # sharpen
    return img


def extract_text_from_image(file_bytes: bytes) -> str:
    """Extract text from image bytes using Tesseract OCR."""
    if not OCR_SUPPORT:
        raise RuntimeError(
            "pytesseract or Pillow not installed. Run: pip install pytesseract Pillow"
        )
        
    # Test if tesseract is mapped correctly
    try:
        import sys
        if sys.platform == 'win32' and 'tesseract.exe' not in pytesseract.pytesseract.tesseract_cmd:
             # Basic check to see if tesseract runs
             pytesseract.get_tesseract_version()
    except Exception:
        raise RuntimeError(
            "Tesseract Engine is not installed! "
            "Please download and install it from: https://github.com/UB-Mannheim/tesseract/wiki "
            "then restart the server."
        )
    
    img = Image.open(io.BytesIO(file_bytes))
    img = preprocess_image(img)
    
    config = r"--oem 3 --psm 6"  # LSTM engine, assume uniform block of text
    text = pytesseract.image_to_string(img, config=config)
    return text


def extract_text(file_bytes: bytes, filename: str) -> str:
    """
    Auto-detect file type and extract text.
    Returns plain text or raises RuntimeError with user-friendly message.
    """
    ext = os.path.splitext(filename.lower())[1]
    
    if ext == ".pdf":
        return extract_text_from_pdf(file_bytes)
    elif ext in {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}:
        return extract_text_from_image(file_bytes)
    else:
        raise ValueError(f"Unsupported file type: {ext}. Supported: PDF, JPG, PNG")


def clean_text(raw_text: str) -> str:
    """Normalize whitespace and remove noise from extracted text."""
    # Collapse multiple spaces/newlines
    text = re.sub(r'[ \t]+', ' ', raw_text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()
