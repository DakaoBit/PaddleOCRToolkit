# PaddleOCRToolkit
This Toolkit provides a command-line interface for running different OCR modes using PaddleOCR, including PP-OCRv6, PP-StructureV3, and PaddleOCR-VL-1.6.

> [!IMPORTANT]
> Make sure to activate the virtual environment before running any commands.

PaddleOCRToolkit provides an easy way to run OCR tasks using PaddleOCR from the command line.

PaddleOCRToolkit provides three OCR modes: PP-OCRv6, PP-StructureV3, and PaddleOCR-VL-1.6.

## Each mode is designed for specific OCR tasks:
### PP-OCRv6 :  Support img, json formats.
  ```bash
  python paddle_ocr.py --img a.jpg --mode 1 --format json
  ``` 
### PP-StructureV3:  Support img, json, html, xlsx, md formats.
  ```bash
  python paddle_ocr.py --img a.jpg --mode 2 --format json
  ```
### PaddleOCR-VL-1.6: Support img, json, html, xlsx, md, docx formats.
  ```bash
  python paddle_ocr.py --img a.jpg --mode 3 --format json
  ```

## Prerequisites

```bash
# 建立虛擬環境 Build Virtual Environmentq
python -m venv venv

# 啟動虛擬環境 (Windows) Activate Virtual Environment (Windows)
venv\Scripts\activate

# 啟動虛擬環境 (Linux/Mac) Activate Virtual Environment (Linux/Mac)
source venv/bin/activate
```

## Installation
```bash
pip install -r requirements.txt
```