import hashlib
from datetime import datetime, timezone
from pathlib import Path

import requests
from bs4 import BeautifulSoup

import config


def _table_to_markdown(table) -> str:
    rows = []
    for tr in table.find_all("tr"):
        cells = [
            " ".join(td.get_text(" ", strip=True).split()).replace("|", "\\|")
            for td in tr.find_all(["th", "td"])
        ]
        if any(cells):
            rows.append(cells)

    if not rows:
        return ""

    col_count = max(len(r) for r in rows)
    padded = [r + [""] * (col_count - len(r)) for r in rows]

    header = "| " + " | ".join(padded[0]) + " |"
    divider = "| " + " | ".join(["---"] * col_count) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, divider, *body])


def fetch_html(url: str) -> str:
    if not config.is_safe_url(url):
        raise ValueError(f"Blocked unsafe or disallowed URL: {url}")

    headers = {"User-Agent": "Mozilla/5.0 (compatible; AgriRAGBot/1.0)"}
    resp = requests.get(url, headers=headers, timeout=config.REQUEST_TIMEOUT, stream=True)
    resp.raise_for_status()

    chunks = bytearray()
    try:
        for chunk in resp.iter_content(chunk_size=65536):
            if not chunk:
                continue
            chunks.extend(chunk)
            if len(chunks) > config.MAX_BYTES:
                raise ValueError(f"Response exceeded MAX_BYTES ({config.MAX_BYTES})")
    finally:
        resp.close()

    encoding = resp.encoding
    if not encoding or encoding.lower() == "iso-8859-1":
        encoding = "utf-8"
    return bytes(chunks).decode(encoding, errors="replace")


def html_to_markdown(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "noscript", "iframe", "svg"]):
        tag.decompose()

    root = soup.find("main") or soup.body or soup
    lines: list[str] = []

    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "table"], recursive=True):
        if el.find_parent("table") is not None:
            continue

        if el.name in {"h1", "h2", "h3", "h4"}:
            level = int(el.name[1])
            text = " ".join(el.get_text(" ", strip=True).split())
            if text:
                lines.append(f"{'#' * level} {text}")
        elif el.name == "li":
            text = " ".join(el.get_text(" ", strip=True).split())
            if text:
                lines.append(f"- {text}")
        elif el.name == "table":
            md_table = _table_to_markdown(el)
            if md_table:
                lines.append(md_table)
        elif el.name == "p":
            if el.find_parent(["li"]) is not None:
                continue
            text = " ".join(el.get_text(" ", strip=True).split())
            if text:
                lines.append(text)

    # Deduplicate consecutive identical blocks
    deduped: list[str] = []
    for block in lines:
        if not deduped or deduped[-1] != block:
            deduped.append(block)

    return "\n\n".join(deduped).strip()


def save_markdown(source_url: str, output_path: Path, markdown_body: str) -> dict:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checksum = hashlib.sha256(markdown_body.encode("utf-8")).hexdigest()
    fetched_at = datetime.now(timezone.utc).isoformat()

    frontmatter = (
        "---\n"
        f'source_url: "{source_url}"\n'
        f'fetched_at_utc: "{fetched_at}"\n'
        f'sha256: "{checksum}"\n'
        "---\n\n"
    )
    output_path.write_text(frontmatter + markdown_body + "\n", encoding="utf-8")

    return {
        "path": str(output_path),
        "bytes": output_path.stat().st_size,
        "sha256": checksum,
        "lines": len(markdown_body.splitlines()),
    }


def main() -> None:
    html = fetch_html(config.SOURCE_URL)
    markdown_body = html_to_markdown(html)
    if len(markdown_body) < 100:
        raise RuntimeError("Scraped Markdown looks unexpectedly short; check page selectors.")

    meta = save_markdown(config.SOURCE_URL, config.OUTPUT_MD, markdown_body)
    print("Step 1 OK:", meta)


if __name__ == "__main__":
    main()