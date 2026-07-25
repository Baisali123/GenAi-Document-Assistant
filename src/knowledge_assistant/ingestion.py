import io
import re
from pathlib import Path
from typing import List

import pandas as pd
from pypdf import PdfReader


def extract_text_from_uploaded_file(uploaded_file) -> str:
    suffix = Path(uploaded_file.name).suffix.lower()

    if suffix == ".txt":
        return uploaded_file.getvalue().decode("utf-8", errors="ignore")

    if suffix == ".csv":
        df = pd.read_csv(io.BytesIO(uploaded_file.getvalue()))
        return df.to_string(index=False)

    if suffix in {".xls", ".xlsx"}:
        excel_data = pd.read_excel(io.BytesIO(uploaded_file.getvalue()), sheet_name=None)
        parts = []
        for sheet_name, df in excel_data.items():
            parts.append(f"Sheet: {sheet_name}\n{df.to_string(index=False)}")
        return "\n\n".join(parts)

    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages)

    raise ValueError(f"Unsupported file type: {suffix}")


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    if not text:
        return []

    normalized_text = re.sub(r"\s+", " ", text).strip()
    if not normalized_text:
        return []

    chunks = []
    start = 0
    while start < len(normalized_text):
        end = min(len(normalized_text), start + chunk_size)
        chunk = normalized_text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(normalized_text):
            break

        start = max(0, end - overlap)

    return chunks