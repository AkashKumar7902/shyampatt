"""Serve Patram 1.5 on Modal behind vLLM's OpenAI-compatible API.

Why this file exists: Patram 1.5 needs a GPU with 20 GB or more, and vLLM does not know the
`patram15` architecture until two of its files are patched. The model repository ships that patch
(`vllm_patch/`), written for `docker run` with bind mounts. Modal has no bind mounts, so the same
patch is applied in place when the container starts, from the copy that sits with the weights.

Usage (from the repository root, after `modal setup`):

    modal run scripts/modal_patram.py::download      # once: weights into a Modal volume (~16 GB)
    modal deploy scripts/modal_patram.py             # prints the https URL of the server
    export PATRAM_URL=https://<workspace>--shyampatt-patram-serve.modal.run

The server scales to zero when idle, so it costs nothing between runs; the first request after
a pause waits a few minutes for a cold start.

Read from the local environment when you run `modal run` / `modal deploy`:
    PATRAM_MODEL    Hub id of the weights. Default: the official bharatgenai/Patram1.5-7B, which is
                    gated and needs HF_TOKEN. The open copy militresearch/Patram1.5-7B holds the
                    same files (kaggle/kernel/run_on_kaggle.py holds the official sha256) and needs none.
    HF_TOKEN        Hugging Face token, only for the gated repository.
    PATRAM_GPU      Modal GPU type. L4 and A10G have 24 GB; L40S (48 GB) is about three times
                    faster per dollar on batches. Default L40S.
    PATRAM_API_KEY  If set, the server refuses requests without `Authorization: Bearer <key>`.
                    Set it: the URL is public and every request spends GPU time.

The shape of this file (vLLM's own image, entrypoint cleared, one container, concurrent inputs)
follows the model card's launch script; ToukoUrsin/kul (MIT) publishes a working Modal recipe for
the same model, which was read to check the flags.
"""
import os
import subprocess

import modal

MODEL_ID = os.environ.get("PATRAM_MODEL", "bharatgenai/Patram1.5-7B")
GPU = os.environ.get("PATRAM_GPU", "L40S")
MODEL_DIR = "/models/patram15"          # inside the volume
VLLM_SITE = "/usr/local/lib/python3.12/dist-packages/vllm"
PORT = 8000

app = modal.App("shyampatt-patram")
weights = modal.Volume.from_name("patram15-weights", create_if_missing=True)

# The image the model card was tested with. Its entrypoint is cleared because Modal starts its own
# process, and `python` is linked because the image only has `python3` on the path.
image = (
    modal.Image.from_registry("vllm/vllm-openai:v0.30.0", add_python=None)
    .entrypoint([])
    .run_commands("ln -sf $(which python3) /usr/local/bin/python")
    .run_commands("python3 -m pip install 'huggingface_hub[hf_transfer]'")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)


def _local_secret():
    """Carry a few local variables into the container without writing them to any file.

    At deploy time (on the laptop) the values are read from the environment; inside the container
    Modal has already attached the secret, so an empty one is enough to keep the names resolvable.
    """
    names = ("HF_TOKEN", "PATRAM_API_KEY", "PATRAM_MODEL")
    if modal.is_local():
        return [modal.Secret.from_dict({n: os.environ[n] for n in names if os.environ.get(n)})]
    return [modal.Secret.from_dict({})]


@app.function(image=image, volumes={"/models": weights}, secrets=_local_secret(), timeout=60 * 60)
def download():
    """Copy the model repository into the volume. Safe to run again: finished files are skipped."""
    from huggingface_hub import snapshot_download

    model_id = os.environ.get("PATRAM_MODEL", "bharatgenai/Patram1.5-7B")
    snapshot_download(model_id, local_dir=MODEL_DIR, token=os.environ.get("HF_TOKEN"))
    weights.commit()
    print("downloaded", model_id, "to", MODEL_DIR)
    print(sorted(os.listdir(MODEL_DIR)))


def _patch_vllm():
    """Apply the model card's vLLM patch in place. Runs at container start, before the server.

    Done here and not at image build because the patch files live with the weights in the volume,
    and a volume is not mounted while an image is being built. Both steps are idempotent.
    """
    import shutil

    patch = f"{MODEL_DIR}/vllm_patch"
    shutil.copy(f"{patch}/patram15_vllm0.30.0_patched.py", f"{VLLM_SITE}/model_executor/models/patram15.py")
    subprocess.run(["python3", f"{patch}/register_arch.py"], check=True, env={**os.environ, "VLLM_SITE": VLLM_SITE})


@app.function(
    image=image,
    gpu=GPU,
    volumes={"/models": weights},
    secrets=_local_secret(),
    scaledown_window=4 * 60,   # stop paying four minutes after the last request
    timeout=60 * 60,
    max_containers=1,          # one GPU is the spend cap; requests queue inside vLLM
)
@modal.concurrent(max_inputs=32)   # vLLM batches concurrent requests on the one GPU
@modal.web_server(port=PORT, startup_timeout=20 * 60)
def serve():
    _patch_vllm()
    cmd = [
        "vllm", "serve", MODEL_DIR,
        "--served-model-name", "patram",
        "--host", "0.0.0.0", "--port", str(PORT),
        "--dtype", "bfloat16",
        # A keyframe is about 3,700 image tokens and a board reading rarely passes 3,000, so half
        # the full 32,768 context is plenty and leaves room to batch.
        "--max-model-len", os.environ.get("PATRAM_MAX_LEN", "16384"),
        # vLLM's default batch budget (2,048 tokens) is smaller than one image; without this
        # the server accepts a request and never schedules it.
        "--max-num-batched-tokens", "8192",
        "--gpu-memory-utilization", "0.92",
        # The answer step sends up to four frames with a question; video is read by us as still
        # keyframes, so the server's own video input stays off.
        "--limit-mm-per-prompt", '{"image": 5, "video": 0}',
        "--chat-template", f"{MODEL_DIR}/vllm_patch/chat_template_trained.jinja",
        "--trust-remote-code",
    ]
    if os.environ.get("PATRAM_API_KEY"):
        cmd += ["--api-key", os.environ["PATRAM_API_KEY"]]
    subprocess.Popen(cmd)
