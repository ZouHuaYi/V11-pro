from __future__ import annotations


def text_to_bytes(text: str) -> list[int]:
    return list(text.encode("utf-8"))


def bytes_to_text(values: list[int]) -> str:
    return bytes(values).decode("utf-8", errors="ignore")
