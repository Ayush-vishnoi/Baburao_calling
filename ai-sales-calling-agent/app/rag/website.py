"""Optional draft importer for explicitly selected codenstack.in pages."""

import argparse
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from app.rag.documents import clean


class MainText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.main = False
        self.skip: list[str] = []
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "main":
            self.main = True
        if tag in {"script", "style", "nav", "footer", "template", "form"}:
            self.skip.append(tag)
        if self.main and not self.skip and tag in {"h1", "h2", "h3", "p", "li", "br"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if self.skip and self.skip[-1] == tag:
            self.skip.pop()
        if tag == "main":
            self.main = False

    def handle_data(self, data):
        if self.main and not self.skip:
            self.parts.append(data)


def fetch(url: str) -> str:
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.netloc != "codenstack.in" or parsed.query or parsed.fragment:
        raise ValueError("Only explicit https://codenstack.in pages are supported.")
    with httpx.stream("GET", url, follow_redirects=False, timeout=8) as response:
        response.raise_for_status()
        if "text/html" not in response.headers.get("content-type", "").lower():
            raise ValueError("Expected HTML.")
        body = bytearray()
        for block in response.iter_bytes():
            body.extend(block)
            if len(body) > 1_000_000:
                raise ValueError("Page exceeds the draft fetch limit.")
    parser = MainText()
    parser.feed(body.decode(response.encoding or "utf-8", errors="replace"))
    content = clean("".join(parser.parts))
    if len(content) < 80:
        raise ValueError("No substantive server-rendered main content. Review the rendered site manually.")
    return f"Source: {url}\n\n{content}\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--output", type=Path, required=True, help="New draft file outside knowledge/public.")
    args = parser.parse_args()
    try:
        if args.output.resolve().is_relative_to((Path(__file__).resolve().parents[2] / "knowledge/public")):
            raise ValueError("Drafts must be reviewed before moving into knowledge/public.")
        draft = fetch(args.url)
        with args.output.open("x", encoding="utf-8") as file:
            file.write(draft)
    except (ValueError, OSError, httpx.HTTPError) as exc:
        raise SystemExit(f"Draft fetch failed ({type(exc).__name__}); use reviewed documents for client-rendered pages.") from None


if __name__ == "__main__":
    main()
