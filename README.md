# PageToTeX - Handwritten Page to LaTeX Converter

PageToTeX is a modular FastAPI backend that converts a full handwritten page image into a structured LaTeX document.

## Pipeline

1. Image preprocessing with OpenCV
2. Layout detection using contour extraction (no deep learning)
3. Region classification (`text` vs `math`) with simple heuristics
4. Text recognition using pretrained TrOCR
5. Math recognition via placeholder stub
6. Reading order sorting (`y`, then `x`)
7. LaTeX document assembly
8. FastAPI API response

## Project Structure

```text
project/
│── app/
│   ├── main.py
│   ├── routes.py
│   ├── services/
│   │   ├── preprocessing.py
│   │   ├── layout.py
│   │   ├── ocr.py
│   │   ├── math_recognition.py
│   │   ├── latex_generator.py
│   │   ├── utils.py
│
│── models/
│   └── (placeholder for future model)
│
│── requirements.txt
│── README.md
```

## Setup

1. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the API

```bash
uvicorn app.main:app --reload
```

Server runs at `http://127.0.0.1:8000`.

## Example API Usage

Use `curl` to call the prediction endpoint:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@/absolute/path/to/handwritten_page.jpg"
```

Example JSON response:

```json
{
  "latex": "\\documentclass{article}\n\\usepackage{amsmath}\n\\begin{document}\n...\\end{document}",
  "regions": [
    {
      "box": [10, 20, 300, 80],
      "type": "text",
      "content": "recognized text"
    },
    {
      "box": [20, 120, 140, 60],
      "type": "math",
      "content": "\\frac{a}{b} + x^2"
    }
  ]
}
```

## Notes

- Layout detection is intentionally lightweight and contour-based.
- TrOCR model is downloaded on first OCR call.
- Math recognition currently returns a stub expression and can be replaced later.
