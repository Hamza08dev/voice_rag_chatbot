"""Local and approved web source ingestion for the Vaani knowledge base."""

import hashlib
import json
import re
import time
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import urljoin, urlparse
from urllib import robotparser

import requests

from rag_voice_chat.config import RV_DOCUMENTS_DIR, SOURCE_REGISTRY_PATH
from rag_voice_chat.ingestion.chunking import chunk_text


APPROVED_DOMAINS = {"rvu.edu.in", "socse.rvu.edu.in", "d2b6aloc836m7p.cloudfront.net"}
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".html", ".htm", ".csv"}


class _ReadableHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: List[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in {"script", "style", "nav", "footer", "header", "aside"}:
            self._skip += 1
        if tag == "title":
            self._in_title = True
        if tag in {"h1", "h2", "h3", "h4", "p", "li", "tr"} and self._skip == 0:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        if tag in {"script", "style", "nav", "footer", "header", "aside"}:
            self._skip = max(0, self._skip - 1)

    def handle_data(self, data: str) -> None:
        value = " ".join(data.split())
        if not value:
            return
        if self._in_title:
            self.title += value
        elif self._skip == 0:
            self.parts.append(value)


def _document_id(source: str, content_hash: str) -> str:
    return hashlib.sha256(f"{source}:{content_hash}".encode("utf-8")).hexdigest()[:20]


def _record_chunks(
    text: str,
    source_name: str,
    source_type: str,
    source_url: Optional[str] = None,
    page_number: Optional[int] = None,
    category: Optional[str] = None,
    title: Optional[str] = None,
) -> List[Dict[str, Any]]:
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    document_id = _document_id(source_url or source_name, content_hash)
    records = []
    for index, chunk in enumerate(chunk_text(text)):
        records.append(
            {
                "document_id": document_id,
                "chunk_id": f"{document_id}:{index}",
                "source_name": title or source_name,
                "source_type": source_type,
                "source_url": source_url,
                "category": category,
                "institution": "RV University",
                "school": "School of Computer Science and Engineering",
                "programme": None,
                "academic_year": None,
                "language": "en",
                "page_number": page_number,
                "section": None,
                "authority_level": "official",
                "document_date": None,
                "valid_from": None,
                "valid_until": None,
                "content_hash": content_hash,
                "text": chunk,
            }
        )
    return records


def _read_pdf(path: Path, **metadata: Any) -> List[Dict[str, Any]]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("PDF ingestion requires pypdf; install requirements.txt") from exc
    records: List[Dict[str, Any]] = []
    reader = PdfReader(str(path))
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if not text.strip():
            print(f"Warning: no extractable text on {path.name}, page {page_number}")
            continue
        records.extend(
            _record_chunks(
                text,
                path.name,
                "pdf",
                page_number=page_number,
                **metadata,
            )
        )
    return records


def ingest_local_documents(directory: Path = RV_DOCUMENTS_DIR) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        if path.suffix.lower() == ".pdf":
            records.extend(_read_pdf(path))
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if path.suffix.lower() in {".html", ".htm"}:
            parser = _ReadableHTMLParser()
            parser.feed(text)
            text = "\n".join(parser.parts)
        records.extend(_record_chunks(text, path.name, path.suffix[1:].lower()))
    return records


def load_source_registry(path: Path = SOURCE_REGISTRY_PATH) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, list) else data.get("sources", [])


def ingest_urls(
    sources: Iterable[Dict[str, Any]],
    output_dir: Path = RV_DOCUMENTS_DIR / "downloaded",
    delay_seconds: float = 1.0,
) -> List[Dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    session = requests.Session()
    for source in sources:
        url = source["url"]
        hostname = (urlparse(url).hostname or "").lower()
        if hostname not in APPROVED_DOMAINS:
            print(f"Skipping unapproved domain: {url}")
            continue
        robots = robotparser.RobotFileParser(f"{urlparse(url).scheme}://{hostname}/robots.txt")
        try:
            robots.read()
            if not robots.can_fetch("VaaniBot/1.0", url):
                print(f"Skipping URL disallowed by robots.txt: {url}")
                continue
        except OSError:
            print(f"Warning: unable to read robots.txt for {hostname}; continuing cautiously")
        try:
            response = session.get(url, timeout=30)
            response.raise_for_status()
            content_type = response.headers.get("content-type", "").lower()
            if "pdf" in content_type or url.lower().endswith(".pdf"):
                name = Path(urlparse(url).path).name or "downloaded.pdf"
                path = output_dir / name
                path.write_bytes(response.content)
                records.extend(
                    _read_pdf(
                        path,
                        source_url=url,
                        category=source.get("category"),
                        title=source.get("name"),
                    )
                )
            else:
                parser = _ReadableHTMLParser()
                parser.feed(response.text)
                text = "\n".join(parser.parts)
                records.extend(
                    _record_chunks(
                        text,
                        source.get("name", url),
                        "webpage",
                        source_url=url,
                        category=source.get("category"),
                        title=parser.title or source.get("name"),
                    )
                )
                for link in re.findall(r'href=["\']([^"\']+)["\']', response.text, re.I):
                    linked = urljoin(url, link)
                    if linked.lower().endswith((".pdf", ".docx")):
                        print(f"Discovered official document link: {linked}")
            print(f"Fetched {url}")
        except requests.RequestException as exc:
            print(f"Failed to fetch {url}: {exc}")
        time.sleep(delay_seconds)
    return records
