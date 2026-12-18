from __future__ import annotations


class RecursiveChunker:
    """Splits text recursively on progressively smaller separators."""

    _SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

    def __init__(self, chunk_size: int = 512, overlap: int = 64) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str, source: str = "") -> list[dict]:
        raw = self._split(text, self._SEPARATORS)
        return [
            {"content": c, "source": source, "chunk_index": i}
            for i, c in enumerate(raw)
            if c.strip()
        ]

    def _split(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]

        sep, rest = separators[0], separators[1:]

        parts = text.split(sep) if sep else list(text)
        chunks: list[str] = []
        current = ""

        for part in parts:
            joined = (current + sep + part) if current else part
            if len(joined) <= self.chunk_size:
                current = joined
            else:
                if current:
                    chunks.append(current)
                if len(part) > self.chunk_size and rest:
                    chunks.extend(self._split(part, rest))
                    current = ""
                else:
                    current = part

        if current:
            chunks.append(current)

        if self.overlap <= 0 or len(chunks) <= 1:
            return chunks

        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            tail = chunks[i - 1][-self.overlap :]
            overlapped.append(tail + chunks[i])
        return overlapped
