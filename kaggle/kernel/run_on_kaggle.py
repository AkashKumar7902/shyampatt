"""Shyampatt on a free Kaggle GPU session (GPU T4 x2, internet on).

Serves Patram 1.5 with vLLM, reads every frame listed in the work bundle's jobs.jsonl, and leaves the
answers in out.zip in exactly the form shyampatt/reader.py keeps them, so they drop into cache/ and
the evaluation replays them with no GPU. A second, comparison model can read the same frames after.

The bundle (scripts/kaggle_pack.py makes it) is a private Kaggle dataset holding:
    work/reader.py      the project's own client, so the cache format cannot drift
    work/run.json       {"hours": 1.5, "workers": 8, "stages": ["patram", "qwen"]}
    work/jobs.jsonl     one job per line: {"model", "images": [...], "prompt", "max_tokens", "tag"}
    work/img/...        the frames

Honest notes for whoever reads the numbers:
  * The weights come from an open copy of the model. The three weight files are checked here against
    the sha256 of the official release before anything loads.
  * A T4 has no bfloat16, so the model runs in float16 across both cards. The model card serves it in
    bfloat16. Every answer records this in its "served" field.

The vLLM flags follow the model's own vllm_patch/launch_vllm.sh; the two-T4 settings (float16, tensor
parallel, NCCL without peer-to-peer) follow keshav-kr-agrawal/Dihadi kaggle/serve.sh (MIT).
"""
import hashlib
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

T0 = time.time()
TMP = Path("/kaggle/tmp")          # scratch space outside the 20 GB output folder
OUT = TMP / "out"                  # everything worth keeping; zipped into /kaggle/working at the end
ENV = TMP / "vllm"                 # vLLM in its own Python environment
WORKING = Path("/kaggle/working")
URL = "http://127.0.0.1:8000"

# name -> where the weights come from. sha256 values are those of bharatgenai/Patram1.5-7B at
# 02bef1fe7f87ee19288aacca852a7314567e3d96 (the files' Git LFS ids).
MODELS = {
    "patram": dict(
        repo="militresearch/Patram1.5-7B", rev="f2a0fab6b61f0287dff59ce60b3ece0f7ea6ec3a",
        sha256={
            "model-00001-of-00003.safetensors": "d9845d118eb2975699d9c0327d91e610e9b69f5b41a0849bf309806d334b81cf",
            "model-00002-of-00003.safetensors": "67f66d932e7ce6ce76216c9645222f28b4a8ab21ffbe9b662254cd0831d07678",
            "model-00003-of-00003.safetensors": "1b34294b38bc6f7e16f45a5f044162785aff17323857cd64df77b5a88f6055b3",
        }),
    "qwen": dict(repo="Qwen/Qwen2.5-VL-7B-Instruct", rev="cc594898137f460bfe9f0759e9844b3ce807cfb5", sha256={}),
}
status = {"stages": {}, "notes": []}   # written to out/status.json whatever happens


def say(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)


def text_of(cmd) -> str:
    return subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True).stdout.strip()


def find_work() -> Path:
    """The bundle, whether Kaggle left work.tar as a file or unpacked it."""
    for p in Path("/kaggle/input").rglob("work.tar"):
        dest = TMP / "bundle"
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(p) as t:
            t.extractall(dest)
        return dest / "work"
    for p in Path("/kaggle/input").rglob("jobs.jsonl"):
        return p.parent
    listing = text_of("find /kaggle/input -maxdepth 4 | head -50")
    raise SystemExit(f"no work bundle under /kaggle/input:\n{listing}")


def install():
    """vLLM 0.30.0 in its own environment (the version the model's patch is written for)."""
    run([sys.executable, "-m", "pip", "install", "-q", "uv"])
    if not (ENV / "bin" / "vllm").exists():
        run([sys.executable, "-m", "uv", "venv", "-q", "--python", "3.12", str(ENV)])
        run([sys.executable, "-m", "uv", "pip", "install", "-q", "--python", str(ENV / "bin" / "python"),
             "vllm==0.30.0", "einops"])
    status["versions"] = text_of([str(ENV / "bin" / "python"), "-c",
                                  "import vllm, torch, transformers; print('vllm', vllm.__version__, '| torch', "
                                  "torch.__version__, '| transformers', transformers.__version__)"])
    say(status["versions"])


def download(name: str) -> Path:
    m, dest = MODELS[name], TMP / name
    code = ("from huggingface_hub import snapshot_download; "
            f"snapshot_download({m['repo']!r}, revision={m['rev']!r}, local_dir={str(dest)!r})")
    run([str(ENV / "bin" / "python"), "-c", code], stdout=subprocess.DEVNULL)

    def sha(f):
        h = hashlib.sha256()
        with open(dest / f, "rb") as fh:
            while chunk := fh.read(1 << 24):
                h.update(chunk)
        return f, h.hexdigest()

    with ThreadPoolExecutor(3) as pool:  # hashlib lets the three files hash side by side
        for f, got in pool.map(sha, m["sha256"]):
            if got != m["sha256"][f]:
                raise SystemExit(f"{f}: sha256 {got} is not the official {m['sha256'][f]}")
    if m["sha256"]:
        say(name, "weight files match the official sha256")
    return dest


def patch_patram(model_dir: Path) -> list:
    """Teach vLLM the Patram architecture, the way the model's own launch_vllm.sh does."""
    py = str(ENV / "bin" / "python")
    site = text_of([py, "-c", "import importlib.util as u; print(u.find_spec('vllm').submodule_search_locations[0])"])
    shutil.copy(model_dir / "vllm_patch" / "patram15_vllm0.30.0_patched.py",
                Path(site) / "model_executor" / "models" / "patram15.py")
    run([py, str(model_dir / "vllm_patch" / "register_arch.py")], env={**os.environ, "VLLM_SITE": site})
    return ["--chat-template", str(model_dir / "vllm_patch" / "chat_template_trained.jinja"), "--trust-remote-code"]


def healthy() -> bool:
    try:
        urllib.request.urlopen(URL + "/health", timeout=5)
        return True
    except OSError:
        return False


def stop(p):
    """Only ever the server started here."""
    if p and p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait(60)
    time.sleep(15)  # until the cards are empty


def serve(name: str, model_dir: Path, extra: list):
    """Start vLLM and wait until it answers. Returns the process, or None with the log tail printed."""
    gpus = max(1, len(text_of("nvidia-smi -L").splitlines()))
    # Kaggle sets an allocator option that vLLM's workers reject; the two T4s cannot talk peer to peer.
    env = {k: v for k, v in os.environ.items() if k not in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")}
    env["NCCL_P2P_DISABLE"] = "1"
    cmd = [str(ENV / "bin" / "vllm"), "serve", str(model_dir), "--served-model-name", name, "--port", "8000",
           "--dtype", "half", "--tensor-parallel-size", str(gpus), "--disable-custom-all-reduce", "--enforce-eager",
           "--max-model-len", "11264", "--max-num-batched-tokens", "4096", "--max-num-seqs", "8",
           "--gpu-memory-utilization", "0.94", "--limit-mm-per-prompt", '{"image": 1, "video": 0}', *extra]
    log_path = OUT / f"server_{name}.log"
    with open(log_path, "w") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    say("starting", name, "on", gpus, "GPU(s)")
    for i in range(240):  # up to 40 minutes
        if p.poll() is not None:
            break
        if healthy():
            say(name, "is answering")
            return p
        time.sleep(10)
        if i % 6 == 5:
            say("  still loading:", (log_path.read_text(errors="replace").strip().splitlines() or ["(no output yet)"])[-1][:160])
    say(name, "did not start. Last lines of its log:")
    print("\n".join(log_path.read_text(errors="replace").splitlines()[-60:]), flush=True)
    stop(p)
    return None


def run_jobs(reader, work: Path, jobs: list, model: str, deadline: float, workers: int) -> dict:
    """Send the jobs through the project's own client. A failed job is listed, never written as empty."""
    index = open(OUT / "index.jsonl", "a")
    tally = {"jobs": len(jobs), "answered": 0, "from_cache": 0, "failed": 0, "cut_off": 0, "not_started": 0,
             "seconds": 0.0, "tokens_out": 0}
    started = time.time()

    def one(job):
        try:
            r = reader.ask([work / i for i in job["images"]], job["prompt"],
                           job.get("max_tokens", reader.MAX_TOKENS), model=model, sure=bool(job.get("sure")))
            return job, r, None
        except Exception as e:  # noqa: BLE001  (keep going; the failure is recorded below)
            return job, None, repr(e)[:400]

    with ThreadPoolExecutor(workers) as pool:
        for at in range(0, len(jobs), 4 * workers):
            if time.time() > deadline:
                tally["not_started"] = len(jobs) - at
                say(f"time limit reached: {tally['not_started']} {model} jobs not started")
                break
            for job, r, err in pool.map(one, jobs[at:at + 4 * workers]):
                line = {"tag": job.get("tag"), "model": model, "images": job["images"], "error": err}
                if r is None:
                    tally["failed"] += 1
                else:
                    usage = r.get("usage") or {}
                    tally["answered"] += 1
                    tally["from_cache"] += bool(r.get("cached"))
                    tally["cut_off"] += r.get("finish") == "length"
                    tally["tokens_out"] += usage.get("completion_tokens") or 0
                    line.update(finish=r.get("finish"), seconds=r.get("seconds"), usage=usage, cached=r.get("cached"))
                index.write(json.dumps(line) + "\n")
            index.flush()
            tally["seconds"] = round(time.time() - started, 1)
            n = tally["answered"] + tally["failed"]
            say(f"{model}: {n} of {len(jobs)} | failed {tally['failed']} | cut off {tally['cut_off']} | "
                f"{tally['seconds'] / max(n, 1):.1f} s per job overall | {tally['tokens_out'] / max(tally['seconds'], 1):.0f} tokens/s")
    index.close()
    return tally


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gpu_names = text_of("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
    say("GPUs:", gpu_names or "none")
    status["gpus"] = gpu_names
    if not gpu_names:
        status["notes"].append("no GPU in this session; nothing was read")
        return
    work = find_work()
    conf = json.loads((work / "run.json").read_text())
    jobs = [json.loads(ln) for ln in (work / "jobs.jsonl").read_text().splitlines() if ln.strip()]
    deadline = T0 + conf.get("hours", 1.5) * 3600
    stages = [s for s in conf.get("stages", ["patram"]) if any(j["model"] == s for j in jobs)]
    say(f"{len(jobs)} jobs, stages {stages}, limit {conf.get('hours', 1.5)} h")

    install()
    # The project's client, loaded by path, with its cache pointed at the output folder.
    os.environ["SHYAMPATT_CACHE"] = str(OUT / "cache" / "patram")
    os.environ["PATRAM_URL"] = URL
    spec = importlib.util.spec_from_file_location("shyampatt_reader", work / "reader.py")
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)

    # Fetch the later stages' weights while the first model works; the network is otherwise idle.
    fetched = {}
    def fetch_later():
        for s in stages[1:]:
            try:
                fetched[s] = download(s)
            except BaseException as e:  # noqa: BLE001
                fetched[s] = e
    later = threading.Thread(target=fetch_later, daemon=True)

    for n, stage in enumerate(stages):
        if time.time() > deadline:
            status["stages"][stage] = {"skipped": "time limit"}
            continue
        try:
            if n == 0:
                model_dir = download(stage)
                later.start()
            else:
                later.join()
                model_dir = fetched.get(stage)
                if not isinstance(model_dir, Path):
                    raise RuntimeError(f"download failed: {model_dir!r}")
            extra = patch_patram(model_dir) if stage == "patram" else []
            server = serve(stage, model_dir, extra)
            if server is None:
                status["stages"][stage] = {"failed": "server did not start; see server log"}
                continue
            m = MODELS[stage]
            os.environ["PATRAM_SERVED"] = (f"{m['repo']}@{m['rev'][:12]}"
                                           + (" (weight files sha256-checked against the official release)" if m["sha256"] else "")
                                           + f"; {status.get('versions', 'vllm 0.30.0')}; float16; {gpu_names.replace(chr(10), ' + ')}")
            try:
                status["stages"][stage] = run_jobs(reader, work, [j for j in jobs if j["model"] == stage], stage,
                                                   deadline, conf.get("workers", 8))
            finally:
                stop(server)
        except BaseException as e:  # noqa: BLE001  (one stage failing must not lose the other's answers)
            status["stages"][stage] = {"failed": repr(e)[:400]}
            say(stage, "stage failed:", repr(e)[:400])


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:  # noqa: BLE001
        status["notes"].append(f"stopped early: {e!r}"[:600])
        say("stopped early:", repr(e)[:600])
    finally:
        status["minutes"] = round((time.time() - T0) / 60, 1)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "status.json").write_text(json.dumps(status, indent=1))
        shutil.make_archive(str(WORKING / "out"), "zip", OUT)
        say("saved out.zip:", json.dumps(status)[:1500])
