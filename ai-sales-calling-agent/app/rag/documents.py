"""Clean and split reviewed Markdown/plain-text documents."""

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

CHUNKER_VERSION = "sections-v1"
HEADING = re.compile(r"^#{1,6}\s+(.+)$")
SOURCE = re.compile(r"^Source:\s*(https://\S+)\s*$")


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n"))
    text = "".join(c for c in text if c in "\n\t" or unicodedata.category(c) not in {"Cc", "Cf"})
    text = re.sub(r"<!--.*?-->|```.*?```", "", text, flags=re.S)
    return "\n".join(line.strip() for line in text.splitlines()).strip()


@dataclass(frozen=True)
class Document:
    key: str
    source: str
    text: str


def load_documents(root: Path) -> list[Document]:
    if not root.is_dir():
        raise ValueError("Knowledge directory does not exist.")
    found = []
    for path in sorted(root.rglob("*")):
        if any(part.startswith(".") for part in path.relative_to(root).parts):
            continue
        if path.is_symlink() or not path.is_file() or path.suffix.lower() not in {".md", ".txt"}:
            continue
        if path.stat().st_size > 1_000_000:
            raise ValueError("Knowledge files must be under 1 MB.")
        text = clean(path.read_text(encoding="utf-8-sig"))
        if not text:
            continue
        first, _, body = text.partition("\n")
        match = SOURCE.fullmatch(first)
        source = match[1] if match else ""
        if source:
            url = urlsplit(source)
            if url.netloc != "codenstack.in" or url.query or url.fragment:
                raise ValueError("Reviewed source URLs must use https://codenstack.in without credentials or parameters.")
        found.append(Document(path.relative_to(root).as_posix(), source, body.strip() if match else text))
    return found


def chunks(doc: Document, size: int, overlap: int) -> list[tuple[str, str]]:
    if not 100 <= size <= 3000 or not 0 <= overlap < size // 2:
        raise ValueError("Use a chunk size of 100–3000 characters and overlap below half the size.")
    sections: list[tuple[str, list[str]]] = [(Path(doc.key).stem, [])]
    for line in doc.text.splitlines():
        heading = HEADING.fullmatch(line)
        if heading:
            sections.append((heading[1][:160], []))
        else:
            sections[-1][1].append(line)
    result = []
    for section, lines in sections:
        text = re.sub(r"\s+", " ", " ".join(lines)).strip()
        start = 0
        while start < len(text):
            end = min(start + size, len(text))
            if end < len(text):
                space = text.rfind(" ", start + size // 2, end)
                if space != -1:
                    end = space
            result.append((section, text[start:end].strip()))
            if end == len(text):
                break
            start = end - overlap
            if overlap:
                space = text.find(" ", start, end)
                if space != -1:
                    start = space + 1
    return list(dict.fromkeys(result))
