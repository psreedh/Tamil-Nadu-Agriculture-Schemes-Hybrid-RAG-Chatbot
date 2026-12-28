import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

import config


def load_markdown_with_frontmatter(path: Path) -> tuple[str, dict]:
    raw = path.read_text(encoding="utf-8")
    metadata: dict = {"source": str(path)}

    match = re.match(r"^---\n(.*?)\n---\n\n?(.*)", raw, flags=re.DOTALL)
    if match:
        header_block, body = match.group(1), match.group(2)
        for line in header_block.splitlines():
            if ":" in line:
                key, val = line.split(":", 1)
                metadata[key.strip()] = val.strip().strip('"')
        return body, metadata

    return raw, metadata


def split_documents(
    body: str,
    base_metadata: dict,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Document]:
    headers_to_split_on = [
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
    ]
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False,
    )
    header_docs = md_splitter.split_text(body)

    char_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " | ", ". ", " ", ""],
    )
    chunks = char_splitter.split_documents(header_docs)

    for idx, chunk in enumerate(chunks):
        chunk.metadata = {
            **base_metadata,
            **chunk.metadata,
            "chunk_id": f"chunk_{idx:04d}",
        }

    return chunks


def main() -> None:
    if not config.OUTPUT_MD.exists():
        raise FileNotFoundError(f"Run step1_scrape_md.py first: {config.OUTPUT_MD}")

    body, base_meta = load_markdown_with_frontmatter(config.OUTPUT_MD)
    chunks = split_documents(body, base_meta)

    lengths = [len(c.page_content) for c in chunks]
    print(f"Step 2 OK | Total chunks: {len(chunks)}")
    print(f"Chunk chars -> min: {min(lengths)}, max: {max(lengths)}, avg: {sum(lengths) // len(lengths)}")
    print("\n--- Sample Chunk [0] ---")
    print("Metadata:", chunks[0].metadata)
    print(chunks[0].page_content[:300])

    if len(chunks) > 5:
        print("\n--- Sample Chunk [5] ---")
        print("Metadata:", chunks[5].metadata)
        print(chunks[5].page_content[:300])


if __name__ == "__main__":
    main()