"""文件内容提取 —— 支持 PDF / DOCX / TXT。

读取上传文件中的文字内容，供 Agent 分析。
"""

from __future__ import annotations

from pathlib import Path


def read_file(file_path: str) -> str:
    """根据文件扩展名自动选择读取方式。

    Args:
        file_path: 上传文件的路径

    Returns:
        文件中的文字内容；失败时返回错误提示
    """
    path = Path(file_path)
    suffix = path.suffix.lower()
    try:
        if suffix == ".txt":
            return _read_txt(path)
        elif suffix == ".pdf":
            return _read_pdf(path)
        elif suffix == ".docx":
            return _read_docx(path)
        else:
            return f"[文件读取] 不支持的文件格式: {suffix}"
    except Exception as e:
        return f"[文件读取] 错误: {e}"


def _read_txt(path: Path) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def _read_pdf(path: Path) -> str:
    from PyPDF2 import PdfReader

    reader = PdfReader(str(path))
    text_parts = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text_parts.append(page_text)
    return "\n".join(text_parts) if text_parts else "[文件读取] PDF 中未找到可提取的文字"


def _read_docx(path: Path) -> str:
    from docx import Document

    doc = Document(str(path))
    text_parts = [p.text for p in doc.paragraphs if p.text.strip()]
    return "\n".join(text_parts) if text_parts else "[文件读取] 文档中未找到文字内容"
