from __future__ import annotations

from inference.generate import generate_bytes


def quick_generation_check(model, prompt: str, max_new_tokens: int = 32) -> str:
    return generate_bytes(model=model, prompt=prompt, max_new_tokens=max_new_tokens)
