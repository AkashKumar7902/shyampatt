"""Ask Patram 1.5 to read an image, and remember every answer on disk.

Two rules shape this file.

1. Patram does the reading. Nothing here writes, repairs or guesses text; the functions return
   exactly what the model said, with the prompt that produced it.
2. Every call is cached by content. The key is the hash of the image bytes, the prompt, the model
   name and the generation settings, so the evaluation can be re-run by anyone without a GPU and
   prints the same numbers, and a live re-run (`PATRAM_LIVE=1`) can be compared against the cache.

The server is any OpenAI-compatible endpoint serving Patram (see scripts/modal_patram.py, or the
model card's own launch_vllm.sh on a local GPU). Its address comes from PATRAM_URL.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
CACHE = Path(os.environ.get("SHYAMPATT_CACHE", ROOT / "cache" / "patram"))
# Reader name -> the weights it stands for. The name is what the server serves the model as, and the
# id is hashed into the cache key. Nothing from the shell goes into the key, so an answer recorded
# on one machine is found on any other. A second model sits here only as a comparison reader.
MODELS = {
    "patram": "bharatgenai/Patram1.5-7B",
    "qwen": "Qwen/Qwen2.5-VL-7B-Instruct",
}
# Lecture frames carry little text; a low ceiling halves the cost of the rare answer that loops.
MAX_TOKENS = 2048

# Prompts live in one place so the write-up can quote them and the cache keys stay stable.
PROMPTS = {
    # One of the phrasings the model was trained with for whole-page parsing (model card).
    "markdown": "Parse this document to Markdown.",
    # OCR 3.0: the prompt chooses the part, the format and what to leave out.
    "board": (
        "Only what is written or shown on the board, slide or paper, as Markdown. "
        "Write formulas in LaTeX. Leave out the lecturer, logos and watermarks. "
        "Where writing is hidden or cannot be read, write [unclear]."
    ),
    # Written after the first look: "board" dropped the labels inside drawings, and plain transcription
    # described the lecturer and filled in half-erased chalk.
    "strict": (
        "Write down everything written on the board, slide or paper, line by line, as Markdown: the words, "
        "the formulas in LaTeX, and the labels inside drawings. Do not describe people, pictures or the scene. "
        "Do not write anything that is not clearly visible; write [unclear] in its place."
    ),
    # Plain transcription, used for the reading benchmarks where the key is a bag of words.
    "ocr": "Extract all text from this page.",
}


class NotCached(RuntimeError):
    """Raised when an answer is not in the cache and no server is configured."""


def _key(images: list[bytes], prompt: str, max_tokens: int, model: str = "patram", sure: bool = False) -> str:
    return key_for_hashes([hashlib.sha256(b).hexdigest() for b in images], prompt, max_tokens, model, sure)


def key_for_hashes(image_sha256: list[str], prompt: str, max_tokens: int = MAX_TOKENS, model: str = "patram",
                   sure: bool = False) -> str:
    """The cache key from the images' sha256 (hex) alone, so an answer can be found without the images."""
    h = hashlib.sha256()
    for x in image_sha256:
        h.update(bytes.fromhex(x))
    # `sure` joins the key only when it is on, so every answer stored without it keeps its name.
    h.update(json.dumps([prompt, MODELS[model], max_tokens] + (["sure"] if sure else []), ensure_ascii=False).encode())
    return h.hexdigest()


def cached(image_sha256: list[str], prompt: str, max_tokens: int = MAX_TOKENS, model: str = "patram",
           sure: bool = False) -> dict | None:
    """The stored answer for images with these hashes, or None. Never calls a server."""
    path = _path(key_for_hashes(image_sha256, prompt, max_tokens, model, sure), model)
    return {**json.loads(path.read_text()), "cached": True} if path.exists() else None


def _path(key: str, model: str = "patram") -> Path:
    # Patram answers live in cache/patram; a comparison reader gets the folder beside it.
    root = CACHE if model == "patram" else CACHE.parent / model
    return root / key[:2] / f"{key}.json"


def _data_url(b: bytes) -> str:
    mime = "image/png" if b[:4] == b"\x89PNG" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(b).decode()}"


def ask(images: list[bytes | str | Path], prompt: str, max_tokens: int = MAX_TOKENS, live: bool | None = None,
        model: str = "patram", sure: bool = False) -> dict:
    """Return {"text", "finish", "seconds", "usage", "cached", ...} for one question about 0-5 images.

    `live=None` reads the cache and falls back to the server; `live=True` always calls the server
    (and overwrites the cache); `live=False` never calls it. `model` names the reader in MODELS.
    `sure=True` also stores how likely the model found each of its first tokens and their rivals.
    """
    blobs = [Path(i).read_bytes() if not isinstance(i, bytes) else i for i in images]
    key = _key(blobs, prompt, max_tokens, model, sure)
    path = _path(key, model)
    if live is None:
        live = os.environ.get("PATRAM_LIVE") == "1" or None
    if path.exists() and not live:
        return {**json.loads(path.read_text()), "cached": True}
    url = os.environ.get("PATRAM_URL")
    if live is False or not url:
        raise NotCached(f"no cached answer for {key[:12]} and PATRAM_URL is not set")

    content = [{"type": "image_url", "image_url": {"url": _data_url(b)}} for b in blobs]
    content.append({"type": "text", "text": prompt})
    body = {"model": model, "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens, "temperature": 0}
    if sure:
        body |= {"logprobs": True, "top_logprobs": 8}
    started = time.time()
    last = None
    for attempt in range(4):  # a cold start can outlast one request; retry with a pause
        try:
            # The key, when the server asks for one, comes from the environment and is never cached.
            api_key = os.environ.get("PATRAM_API_KEY")
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
            r = requests.post(f"{url.rstrip('/')}/v1/chat/completions", json=body, headers=headers, timeout=900)
            if r.status_code == 200:
                break
            last = f"{r.status_code} {r.text[:300]}"
            if 400 <= r.status_code < 500 and r.status_code not in (408, 429):
                # The request itself is wrong (too long for the context, say): waiting will not help.
                raise RuntimeError(f"{model} refused the request: {last}")
        except requests.RequestException as e:  # network or timeout
            last = repr(e)
        time.sleep(10 * (attempt + 1))
    else:
        # Fail loudly: a missing answer must never look like an empty board.
        raise RuntimeError(f"Patram server did not answer: {last}")
    choice = r.json()["choices"][0]
    out = {
        "text": choice["message"]["content"],
        "finish": choice.get("finish_reason"),
        "seconds": round(time.time() - started, 2),
        "usage": r.json().get("usage"),
        "prompt": prompt,
        "model": MODELS[model],
        # How the weights were served for this answer (copy, precision, GPU), told by whoever ran the server.
        "served": os.environ.get("PATRAM_SERVED"),
        "max_tokens": max_tokens,
        "image_sha256": [hashlib.sha256(b).hexdigest() for b in blobs],
        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if sure:  # the yes or no comes within the first few tokens; the rest would only fill the disk
        out["first_tokens"] = [{"token": t["token"], "logprob": round(t["logprob"], 4),
                                "top": [[x["token"], round(x["logprob"], 4)] for x in t["top_logprobs"]]}
                               for t in ((choice.get("logprobs") or {}).get("content") or [])[:12]]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return {**out, "cached": False}


def ask_many(jobs: list[tuple[list, str]], max_tokens: int = MAX_TOKENS, workers: int = 16, model: str = "patram") -> list[dict]:
    """Run many questions at once; vLLM batches them on the GPU. Order is kept."""
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(lambda j: ask(j[0], j[1], max_tokens, model=model), jobs))
