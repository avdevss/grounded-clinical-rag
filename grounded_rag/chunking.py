import re
from dataclasses import dataclass

from . import config


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str


def split_sections(text):
    sections = []
    title = ""
    current = "Preamble"
    buffer = []
    for line in text.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            if buffer:
                sections.append((current, "\n".join(buffer).strip()))
            current = line[3:].strip()
            buffer = []
        else:
            buffer.append(line)
    if buffer:
        sections.append((current, "\n".join(buffer).strip()))
    return title, [(name, body) for name, body in sections if body]


def window(words, size, stride):
    pieces = []
    start = 0
    while True:
        pieces.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            return pieces
        start += stride


def chunk_document(doc_id, text):
    title, sections = split_sections(text)
    chunks = []
    for section, body in sections:
        words = body.split()
        pieces = [body] if len(words) <= config.CHUNK_MAX_WORDS else window(
            words, config.CHUNK_MAX_WORDS, config.CHUNK_STRIDE_WORDS
        )
        for piece in pieces:
            chunk_id = f"{doc_id}#{len(chunks) + 1}"
            chunks.append(Chunk(chunk_id, doc_id, title, section, re.sub(r"\s+", " ", piece).strip()))
    return chunks
