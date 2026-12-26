"""Download the public benchmarks, draw the seeded samples and unpack what the loaders need.

    python scripts/prepare_bench.py all                 # or: lecturevideodb | accessmath | vidore_v3_pharma

Everything downloaded lands in data/bench/raw/ (git-ignored). The only files written outside it are
the committed id lists data/bench/<name>_sample_ids.json. A file that is already there and has the
right SHA-256 is not fetched again, and a resample that disagrees with a committed id list stops
the script instead of overwriting it.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shyampatt import bench  # noqa: E402
from shyampatt.bench import SEED  # noqa: E402

N_LVDB_TEST = 300     # frames scored
N_LVDB_DEV = 100      # frames used only to choose baseline settings
N_QUERIES = 300       # retrieval questions
N_PAGES = 1500        # retrieval corpus size

# ---------------------------------------------------------------------------- what to fetch
# Every URL points at a fixed revision or a fixed file, and every file has its checksum, so a
# silent change at the source is noticed rather than scored.

LVDB_REVISION = "8159222f11460bff70bec7990ade19c468755fe4"
LVDB_FILES = {
    "IIIT-CVid.zip": (
        # A third-party mirror: the authors' own link answered 404 on 2026-12-25 (see README).
        f"https://huggingface.co/datasets/staghado/IIIT-CVid/resolve/{LVDB_REVISION}/IIIT-CVid.zip",
        "b5b562580e250ee3336462b7699bc79d0d1149d3b8cc82f1b221a0d0ce4fb489",
    ),
}
ACCESSMATH_FILES = {
    "AccessMath_ICDAR_2017_data.zip": (
        "https://www.cs.rit.edu/~rlaz/files/tangent-v/AccessMath_ICDAR_2017_data.zip",
        "7bffabf04ecf5ee5c03fb36089dba81bbef8c6a0f310002207df6ed51bfd9fee",
    ),
}
PHARMA_REVISION = "3abd4aa8a9445fb5538a78a19ba50bd57bd22b5c"
_PHARMA = f"https://huggingface.co/datasets/vidore/vidore_v3_pharmaceuticals/resolve/{PHARMA_REVISION}"
PHARMA_META = {
    "documents_metadata.parquet": (
        f"{_PHARMA}/documents_metadata/test-00000-of-00001.parquet",
        "9023805acea8dafe0efb02615107b4902cf4f111f7706b6844395c9338c15a8e"),
    "qrels.parquet": (
        f"{_PHARMA}/qrels/test-00000-of-00001.parquet",
        "d2812c5b425d520fb4f466d2c0aa0ce811e493bf85cf9a576c87cd48929882bf"),
    "queries.parquet": (
        f"{_PHARMA}/queries/test-00000-of-00001.parquet",
        "6088a4d297ccddb980bb8af1aaeef51e4d8243959add4cbdaa8a65c2ef42f6a0"),
}
PHARMA_CORPUS = {
    "corpus-0.parquet": (
        f"{_PHARMA}/corpus/test-00000-of-00002.parquet",
        "0f51d221a1def60c6d1436a31507e69be42a6a1da4a9ae45ff6e231751466ac5"),
    "corpus-1.parquet": (
        f"{_PHARMA}/corpus/test-00001-of-00002.parquet",
        "827305c58164c9e69581953560b1e76349dbc86a5a06df91d16c92023175e468"),
}


def sha256_of(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(folder: Path, files: dict[str, tuple[str, str]]) -> None:
    """Download each file unless a copy with the right checksum is already there."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in files.items():
        dest = folder / name
        if dest.exists() and sha256_of(dest) == digest:
            print(f"  have {name}")
            continue
        print(f"  downloading {name} ...", flush=True)
        part = folder / (name + ".part")
        request = urllib.request.Request(url, headers={"User-Agent": "bench-fetch/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response, part.open("wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
        got = sha256_of(part)
        if got != digest:
            raise SystemExit(f"checksum mismatch for {name}: expected {digest}, got {got} ({part})")
        part.rename(dest)


def extract(z: zipfile.ZipFile, member: str, dest: Path) -> None:
    """Write one zip member to `dest`. We choose the destination, so the archive cannot."""
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(z.read(member))


def safe_relative(member: str, prefix: str) -> PurePosixPath:
    """The part of `member` after `prefix`, refusing anything that could climb out of a folder."""
    rel = PurePosixPath(member.removeprefix(prefix))
    if rel.is_absolute() or ".." in rel.parts or "\\" in member:
        raise SystemExit(f"refusing suspicious path in archive: {member!r}")
    return rel


def save_sample_ids(name: str, payload: dict) -> None:
    """Commit the sample. If one is already committed it must be identical."""
    path = bench.sample_ids_path(name)
    if path.exists():
        if json.loads(path.read_text()) != payload:
            raise SystemExit(f"{path} differs from what the rule now draws; refusing to overwrite it")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1) + "\n")


# --------------------------------------------------------------------------- LectureVideoDB

def proportional_allocation(sizes: dict[str, int], n: int) -> dict[str, int]:
    """Split n across strata in proportion to their size (largest remainder method)."""
    total = sum(sizes.values())
    share = {k: n * v / total for k, v in sizes.items()}
    out = {k: int(v) for k, v in share.items()}
    for k in sorted(share, key=lambda k: (out[k] - share[k], k))[: n - sum(out.values())]:
        out[k] += 1
    return out


def prepare_lecturevideodb() -> None:
    print("LectureVideoDB")
    fetch(bench.LVDB_ZIP.parent, LVDB_FILES)
    with zipfile.ZipFile(bench.LVDB_ZIP) as z:
        names = set(z.namelist())
        # All annotations and lists are small; images are unpacked only for the sampled frames.
        for member in names:
            top_level_text = member.count("/") == 1 and member.endswith(".txt")
            annotation = member.startswith("IIIT-CVid/Frames/") and member.endswith(".xml")
            if top_level_text or annotation:
                extract(z, member, bench.LVDB_ROOT / safe_relative(member, "IIIT-CVid/"))

        # Test sample: stratified by medium, in proportion to the test split.
        strata = {kind: sorted(bench.lvdb_list(f"test-{sfx}")) for sfx, kind in bench.LVDB_KINDS.items()}
        take = proportional_allocation({k: len(v) for k, v in strata.items()}, N_LVDB_TEST)
        test = sorted(rel for kind, rels in strata.items()
                      for rel in random.Random(f"{SEED}-{kind}").sample(rels, take[kind]))
        # Dev sample: a plain random draw from the validation split (no category lists there, and
        # the split holds different courses from test).
        val = sorted(
            str(safe_relative(m, "IIIT-CVid/Frames/").with_suffix("")) for m in names
            if m.startswith("IIIT-CVid/Frames/val/") and m.endswith(".xml"))
        dev = sorted(random.Random(SEED).sample(val, N_LVDB_DEV))

        for rel in test + dev:
            extract(z, f"IIIT-CVid/Frames/{rel}.png", bench.LVDB_ROOT / "Frames" / f"{rel}.png")

    save_sample_ids("lecturevideodb", {
        "seed": SEED,
        "source_sha256": LVDB_FILES["IIIT-CVid.zip"][1],
        "rule": f"{N_LVDB_TEST} test-split frames, stratified by medium in proportion to the split "
                f"(largest remainder); within a medium, random.Random('<seed>-<medium>').sample of the sorted list",
        "per_kind": take,
        "ids": [f"lvdb/{r}" for r in test],
    })
    save_sample_ids("lecturevideodb_dev", {
        "seed": SEED,
        "source_sha256": LVDB_FILES["IIIT-CVid.zip"][1],
        "rule": f"random.Random(<seed>).sample of {N_LVDB_DEV} from the sorted validation-split frames; "
                f"used only to choose baseline settings",
        "ids": [f"lvdb/{r}" for r in dev],
    })
    print(f"  test sample {len(test)} {take}; dev sample {len(dev)} of {len(val)}")


# ------------------------------------------------------------------------------- AccessMath

def prepare_accessmath() -> None:
    print("AccessMath")
    fetch(bench.ACCESSMATH_ZIP.parent, ACCESSMATH_FILES)
    ids = []
    with zipfile.ZipFile(bench.ACCESSMATH_ZIP) as z:
        for member in sorted(z.namelist()):
            parts = PurePosixPath(member).parts
            # .../data/annotations/AccessMath2015_<lecture>/keyframes/<frame>.png
            if len(parts) >= 3 and parts[-2] == "keyframes" and member.endswith(".png"):
                lecture, frame = parts[-3].removeprefix("AccessMath2015_"), PurePosixPath(parts[-1]).stem
                if not (lecture.replace("_", "").isalnum() and frame.isdigit()):
                    raise SystemExit(f"unexpected keyframe name in archive: {member!r}")
                extract(z, member, bench.ACCESSMATH_DIR / lecture / f"{frame}.png")
                ids.append(f"accessmath/{lecture}/{frame}")
    save_sample_ids("accessmath", {
        "seed": None,
        "source_sha256": ACCESSMATH_FILES["AccessMath_ICDAR_2017_data.zip"][1],
        "rule": "every annotated keyframe in the release (there are fewer than 300); no text ground truth",
        "ids": ids,
    })
    print(f"  {len(ids)} keyframes, unlabelled")


# -------------------------------------------------------------- ViDoRe v3 pharmaceuticals

def prepare_vidore_v3_pharma(keep_parquet: bool = False) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    pa.set_cpu_count(4)

    print("ViDoRe v3 pharmaceuticals")
    download = bench.PHARMA / "download"
    pages_dir = bench.PHARMA_SUBSET / "pages"
    fetch(download, PHARMA_META)

    def table(name, columns=None):
        return pq.read_table(download / name, columns=columns, use_threads=False).to_pylist()

    queries = {q["query_id"]: q for q in table("queries.parquet") if q["language"] == "english"}
    qrels: dict[int, dict[int, int]] = {}
    for row in table("qrels.parquet"):
        if row["query_id"] in queries:
            qrels.setdefault(row["query_id"], {})[row["corpus_id"]] = row["score"]
    # 2,313 pages, ids 0..2312 (checked against the parquet below).
    n_corpus = 2313

    sampled = sorted(random.Random(f"{SEED}-pharma-queries").sample(sorted(qrels), N_QUERIES))
    relevant = {page for q in sampled for page in qrels[q]}
    if len(relevant) > N_PAGES:
        raise SystemExit(f"{len(relevant)} relevant pages do not fit in {N_PAGES}")
    others = sorted(set(range(n_corpus)) - relevant)
    pages = sorted(relevant | set(random.Random(f"{SEED}-pharma-pages").sample(others, N_PAGES - len(relevant))))

    def page_id(corpus_id: int) -> str:
        return f"pharma_{corpus_id:04d}"

    def qid(query_id: int) -> str:
        return f"pharma_q{query_id:05d}"

    save_sample_ids("vidore_v3_pharma", {
        "seed": SEED,
        "revision": PHARMA_REVISION,
        "rule": f"{N_QUERIES} of the English queries: random.Random('<seed>-pharma-queries').sample of the "
                f"sorted query ids. Pages: every page relevant to a sampled query, plus distractors drawn with "
                f"random.Random('<seed>-pharma-pages').sample from all other pages, up to {N_PAGES}",
        "n_english_queries": len(qrels),
        "n_relevant_pages": len(relevant),
        "query_ids": [qid(q) for q in sampled],
        "page_ids": [page_id(p) for p in pages],
    })

    if not (bench.PHARMA_SUBSET / "corpus.jsonl").exists():
        fetch(download, PHARMA_CORPUS)
        pages_dir.mkdir(parents=True, exist_ok=True)
        wanted, corpus, markdown, seen = set(pages), {}, {}, []
        for name in PHARMA_CORPUS:
            for batch in pq.ParquetFile(download / name).iter_batches(batch_size=32, use_threads=False):
                for row in batch.to_pylist():
                    cid = row["corpus_id"]
                    seen.append(cid)
                    if cid not in wanted:
                        continue
                    data = row["image"]["bytes"]
                    suffix = "png" if data.startswith(b"\x89PNG") else "jpg"
                    (pages_dir / f"{page_id(cid)}.{suffix}").write_bytes(data)
                    corpus[cid] = {"page_id": page_id(cid), "image_path": f"pages/{page_id(cid)}.{suffix}",
                                   "doc_id": row["doc_id"], "page_number": row["page_number_in_doc"]}
                    markdown[page_id(cid)] = row["markdown"]
        if sorted(seen) != list(range(n_corpus)):
            raise SystemExit("corpus ids are not 0..2312; the page sample is wrong")
        (bench.PHARMA_SUBSET / "markdown.json").write_text(json.dumps(markdown, ensure_ascii=False))
        with (bench.PHARMA_SUBSET / "corpus.jsonl").open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(corpus[c], ensure_ascii=False) + "\n" for c in pages)

    with (bench.PHARMA_SUBSET / "queries.jsonl").open("w", encoding="utf-8") as f:
        for q in sampled:
            row, rel = queries[q], qrels[q]
            f.write(json.dumps({
                "qid": qid(q),
                "question": row["query"],
                "relevant_page_ids": [page_id(p) for p in sorted(rel)],
                "relevance": {page_id(p): s for p, s in sorted(rel.items())},
                "answer": row["answer"],
                "query_generator": row["query_generator"],
                "query_format": row["query_format"],
                "content_type": row["content_type"],
            }, ensure_ascii=False) + "\n")

    if not keep_parquet:  # 750 MB that the pages above were copied out of, byte for byte
        for name in PHARMA_CORPUS:
            (download / name).unlink(missing_ok=True)
    print(f"  {len(sampled)} of {len(qrels)} English queries; {len(pages)} of {n_corpus} pages "
          f"({len(relevant)} relevant, {len(pages) - len(relevant)} distractors)")


PREPARE = {"lecturevideodb": prepare_lecturevideodb, "accessmath": prepare_accessmath,
           "vidore_v3_pharma": prepare_vidore_v3_pharma}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bench", choices=[*PREPARE, "all"])
    parser.add_argument("--keep-parquet", action="store_true", help="keep the 750 MB ViDoRe corpus files")
    args = parser.parse_args()
    for name in PREPARE if args.bench == "all" else [args.bench]:
        if name == "vidore_v3_pharma":
            prepare_vidore_v3_pharma(args.keep_parquet)
        else:
            PREPARE[name]()


if __name__ == "__main__":
    main()
