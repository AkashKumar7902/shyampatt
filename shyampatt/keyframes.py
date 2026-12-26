"""Pick the few still frames that together show everything written in a lecture.

Pipeline
--------
1. ``analyse``   decode one frame per second and reduce each to a few features,
                 the main one being an *ink map* (thin strokes on the page/board).
2. ``classify``  mark frames that are only the lecturer (talking head) or
                 title/credit cards.
3. ``segment``   cut time into *states*: a state ends when ink we had already
                 seen disappears (slide change, new page, erasure, camera move).
4. ``select``    inside each state, keep milestone frames as writing accumulates
                 plus whatever frames are needed so that no ink is missed.
5. ``dedupe``    drop frames whose content another kept frame fully shows, after
                 aligning the two (the camera pans and zooms on boards).

Why ink and not raw pixel differences: the lecturer moving changes far more
pixels than a line of writing does, so pixel differences measure the wrong thing.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

# Lecture features are cached; bump this whenever analyse() changes meaning.
FEATURE_VERSION = 4

FACE_MODEL = Path(__file__).parent / "models" / "face_detection_yunet_2023mar.onnx"


@dataclass
class Config:
    """Tuning knobs. Pixel counts refer to the ``width``-pixel working image."""

    style: str                     # "slides" | "paper" | "board" (from the catalogue)
    width: int = 640
    ink_threshold: int = 22        # stroke contrast against its surroundings
    polarity: str = "both"         # "dark" strokes, "bright" (chalk) or "both"
    lost_threshold: float = 0.5    # share of old ink gone => new state
    static_share: float = 0.5      # ink present this often is page furniture
    min_state_ink: int = 250       # less than this is a blank page
    min_gain: int = 220            # a frame must reveal this much ink to be added
    min_gain_frac: float = 0.04
    step_px: int = 900             # milestone: this much new writing since the last one
    step_frac: float = 0.20
    max_gap: float = 150.0         # ...or this long with any new writing at all
    persist: int = 3               # seconds ink must stay to count as writing
    presence_px: int = 2           # jitter allowed when looking for old ink
    presence_need: float = 0.6     # share of a tile's ink that must be found
    span: list | None = None       # [start_s, end_s] of the lecture proper, set by
                                   # hand where the title-card rule is not enough

    @classmethod
    def for_style(cls, style: str, **overrides) -> "Config":
        base = {
            # Slide text is crisp and high contrast; builds add a line at a time.
            # A screen capture is pixel stable, so matching can be strict, and
            # pop-up menus shown for a few seconds should not count as content.
            "slides": dict(ink_threshold=28, persist=5, presence_px=1, presence_need=0.75),
            # Pen on paper. A hand covers part of the page most of the time.
            "paper": dict(ink_threshold=24, step_px=1100),
            # Chalk is faint and brighter than the board. The camera moves, the
            # lecturer is big, and writing can stay up for most of the lecture.
            "board": dict(ink_threshold=16, polarity="bright", static_share=0.85,
                          lost_threshold=0.55, step_px=1100),
        }[style]
        base.update(overrides)
        return cls(style=style, **base)


# --------------------------------------------------------------------------
# Decoding
# --------------------------------------------------------------------------

def probe(video: Path) -> tuple[int, int, float]:
    """(width, height, duration_s) of the first video stream."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height:format=duration", "-of", "csv=p=0:s=,", str(video)],
        check=True, capture_output=True, text=True).stdout.split()
    width, height = (int(x) for x in out[0].split(",")[:2])
    return width, height, float(out[1])


def iter_frames(video: Path, width: int, threads: int = 4):
    """Yield one BGR frame per second, scaled to ``width``.

    ffmpeg does the decode and scaling in its own process, which is much faster
    than seeking with OpenCV and lets us cap its threads.
    """
    src_w, src_h, _ = probe(video)
    height = int(round(src_h * width / src_w / 2) * 2)
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-threads", str(threads), "-i", str(video),
           "-an", "-vf", f"fps=1,scale={width}:{height}:flags=area",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=width * height * 3)
    size = width * height * 3
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(height, width, 3)
    finally:
        proc.stdout.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed on {video}")


def grab_frame(video: Path, t: float) -> np.ndarray:
    """Full-resolution frame matching 1 fps sample number ``t``."""
    # The fps filter's sample n comes from just under n + 0.5 s.
    for offset in (0.45, 0.0, -1.0):   # the last sample can fall past the end
        res = subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-threads", "4", "-ss", f"{max(0.0, t + offset):.3f}",
             "-i", str(video), "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-"],
            check=True, capture_output=True)
        if res.stdout:
            return cv2.imdecode(np.frombuffer(res.stdout, np.uint8), cv2.IMREAD_COLOR)
    raise RuntimeError(f"no frame at {t}s in {video}")


# --------------------------------------------------------------------------
# Per-frame features
# --------------------------------------------------------------------------

def ink_mask(gray: np.ndarray, threshold: int, polarity: str) -> np.ndarray:
    """Thin strokes: what a small morphological opening/closing removes.

    Large smooth objects (a shirt, a wall, a hand) only contribute their
    outlines, which the surface mask then mostly removes.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = np.zeros(gray.shape, bool)
    if polarity in ("bright", "both"):
        mask |= cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel) > threshold
    if polarity in ("dark", "both"):
        mask |= cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel) > threshold
    return mask


def dominant_colour(small_lab: np.ndarray) -> tuple[np.ndarray, float]:
    """Most common colour (Lab) and the share of pixels close to it."""
    px = small_lab.reshape(-1, 3).astype(np.int32)
    keys = (px[:, 0] // 20) * 4096 + (px[:, 1] // 8) * 64 + (px[:, 2] // 8)
    values, counts = np.unique(keys, return_counts=True)
    centre = px[keys == values[counts.argmax()]].mean(axis=0)
    return centre, float(near_colour(small_lab, centre).mean())


def near_colour(small_lab: np.ndarray, colour: np.ndarray) -> np.ndarray:
    """Pixels of the same material: chroma must match, lightness may drift."""
    lab = small_lab.astype(np.float32)
    dl = np.abs(lab[..., 0] - colour[0])
    dc = np.hypot(lab[..., 1] - colour[1], lab[..., 2] - colour[2])
    return (dl < 55) & (dc < 13)


def small_lab(bgr: np.ndarray) -> np.ndarray:
    """160-px-wide Lab image with strokes blurred away (they are not surface)."""
    h = int(bgr.shape[0] * 160 / bgr.shape[1])
    small = cv2.resize(bgr, (160, h), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(cv2.medianBlur(small, 5), cv2.COLOR_BGR2LAB)


def board_colour(video: Path, samples: int = 60) -> np.ndarray:
    """The board's colour, estimated over the whole lecture.

    A single frame's commonest colour can be the lecturer's shirt when the
    camera zooms in; across the lecture the board wins easily.
    """
    _, _, duration = probe(video)
    found = []
    for t in np.linspace(duration * 0.05, duration * 0.92, samples):
        lab = small_lab(grab_frame(video, float(t)))
        colour, share = dominant_colour(lab)
        # Boards are neither paper-white nor black.
        if share > 0.25 and 40 < colour[0] < 215:
            found.append(colour)
    if not found:
        raise RuntimeError("could not find a board colour")
    found = np.array(found)
    # Medoid: the sample closest to all others, so outliers cannot drag it.
    dist = np.linalg.norm(found[:, None] - found[None], axis=2).sum(axis=1)
    return found[dist.argmin()]


class FaceFinder:
    """Largest face in a frame, using the small YuNet model."""

    def __init__(self, width: int, height: int):
        self.size = (320, int(height * 320 / width))
        self.net = cv2.FaceDetectorYN.create(str(FACE_MODEL), "", self.size, 0.75)

    def __call__(self, bgr: np.ndarray) -> tuple[float, float, float]:
        """(height, centre x, centre y) as fractions of the frame; zeros if none."""
        _, faces = self.net.detect(cv2.resize(bgr, self.size, interpolation=cv2.INTER_AREA))
        if faces is None:
            return 0.0, 0.0, 0.0
        x, y, w, h = max(faces, key=lambda f: f[3])[:4]
        return h / self.size[1], (x + w / 2) / self.size[0], (y + h / 2) / self.size[1]


@dataclass
class Features:
    """One entry per sampled second. Masks are bit-packed to save memory."""

    shape: tuple[int, int]
    ink: np.ndarray      # (n, bytes) strokes lying on the surface
    surf: np.ndarray     # (n, bytes) where the page/board is visible
    motion: np.ndarray   # share of pixels that changed since the previous second
    sharp: np.ndarray    # Laplacian variance
    face: np.ndarray     # (n, 3) largest face: height, x, y
    flat: np.ndarray     # share of the frame in its dominant colour
    colour: np.ndarray   # (n, 3) dominant Lab colour
    noise: np.ndarray    # grain on the surface; near zero for screen capture

    @property
    def n(self) -> int:
        return len(self.motion)

    def mask(self, packed: np.ndarray) -> np.ndarray:
        h, w = self.shape
        return np.unpackbits(packed, count=h * w).reshape(h, w).astype(bool)

    def save(self, path: Path) -> None:
        data = {k: getattr(self, k) for k in self.__dataclass_fields__}
        np.savez_compressed(path, version=FEATURE_VERSION, **data)

    @classmethod
    def load(cls, path: Path) -> "Features | None":
        with np.load(path) as data:
            if int(data["version"]) != FEATURE_VERSION:
                return None
            values = {k: data[k] for k in cls.__dataclass_fields__}
        values["shape"] = tuple(int(x) for x in values["shape"])
        return cls(**values)


def analyse(video: Path, cfg: Config, progress=None) -> Features:
    """Run the one pass over the video."""
    board = board_colour(video) if cfg.style == "board" else None
    cols: dict[str, list] = {k: [] for k in Features.__dataclass_fields__ if k != "shape"}
    finder = previous = None
    erode = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    for i, bgr in enumerate(iter_frames(video, cfg.width)):
        h, w = bgr.shape[:2]
        finder = finder or FaceFinder(w, h)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        lab = small_lab(bgr)
        colour, flat = dominant_colour(lab)

        if cfg.style == "slides":
            # Slides are full frame, and their figures must count as content.
            surface = np.ones((h, w), bool)
        else:
            target = board if board is not None else colour
            small = near_colour(lab, target).astype(np.uint8)
            # Close pin holes left by thick writing, then grow back to full size.
            small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            full = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
            # Pull the mask away from the lecturer's outline.
            surface = cv2.erode(full, erode).astype(bool)

        ink = ink_mask(gray, cfg.ink_threshold, cfg.polarity) & surface

        tiny = cv2.resize(gray, (160, lab.shape[0]), interpolation=cv2.INTER_AREA).astype(np.int16)
        motion = 0.0 if previous is None else float((np.abs(tiny - previous) > 18).mean())
        previous = tiny

        lap = cv2.Laplacian(gray, cv2.CV_16S)
        quiet = np.abs(lap[surface & ~cv2.dilate(ink.astype(np.uint8), erode).astype(bool)])

        cols["ink"].append(np.packbits(ink))
        cols["surf"].append(np.packbits(surface))
        cols["motion"].append(motion)
        cols["sharp"].append(float(lap.var()))
        cols["face"].append(finder(bgr))
        cols["flat"].append(flat)
        cols["colour"].append(colour)
        cols["noise"].append(float(quiet.mean()) if quiet.size else 0.0)
        if progress and i % 300 == 0:
            progress(f"   analysed {i // 60} min")

    arrays = {k: np.asarray(v) for k, v in cols.items()}
    return Features(shape=(h, w), **arrays)


# --------------------------------------------------------------------------
# Frame classes
# --------------------------------------------------------------------------

def classify(f: Features, cfg: Config) -> np.ndarray:
    """Array of "content", "talking-head" or "title" for every second."""
    face_h, face_x = f.face[:, 0], f.face[:, 1]
    if cfg.style == "board":
        # The lecturer often stands large in front of the board; that is still a
        # board frame as long as a good part of the board shows.
        surface_share = np.bitwise_count(f.surf).sum(axis=1) / (f.shape[0] * f.shape[1])
        head = (face_h > 0.17) & (surface_share < 0.35)
    else:
        # Picture-in-picture faces are small. A big face means the camera is on
        # the lecturer, unless the frame is still mostly one flat page colour and
        # the face sits off to the side (large corner inset).
        inset = (f.flat > 0.55) & ((face_x > 0.72) | (face_x < 0.28))
        head = (face_h > 0.19) & ~inset
        if cfg.style == "paper":
            # An audience or studio shot: no page filling the frame.
            head |= f.flat < 0.4

    # Faces are lost for a second when the lecturer looks down; smooth that out.
    head = _majority(head, 2)
    kinds = np.where(head, "talking-head", "content").astype("<U12")
    if cfg.span:
        t = np.arange(f.n)
        cards = ((t < cfg.span[0]) | (t >= cfg.span[1])) & ~head
    else:
        cards = _title_cards(f, head)
    kinds[cards] = "title"
    return kinds


def _title_cards(f: Features, head: np.ndarray) -> np.ndarray:
    """Opening animations and closing credits.

    They sit at either end of the video and do not look like the lecture's own
    pages: a different dominant colour, or else they come before the lecturer
    first appears / after the lecturer signs off.
    """
    t = np.arange(f.n)
    middle = np.flatnonzero(~head & (t > 0.1 * f.n) & (t < 0.9 * f.n))
    unlike = np.ones(f.n, bool)
    if len(middle):
        mid = f.colour[middle]
        for i in np.flatnonzero((t < 60) | (t > f.n - 75)):
            same = (np.abs(mid[:, 0] - f.colour[i, 0]) < 90) & \
                   (np.hypot(*(mid[:, 1:] - f.colour[i, 1:]).T) < 8)
            unlike[i] = same.mean() < 0.02

    cards = unlike & ((t < 60) | (t > f.n - 75))
    faces = np.flatnonzero(head)
    if len(faces):
        if faces[0] < 45:                  # intro animation, then the lecturer
            cards |= t < faces[0]
        if faces[-1] > f.n - 60:           # sign-off, then the credits
            cards |= t > faces[-1]
    return cards & ~head


def _majority(flags: np.ndarray, radius: int) -> np.ndarray:
    window = np.ones(2 * radius + 1)
    votes = np.convolve(flags.astype(float), window, mode="same")
    return votes > radius


# --------------------------------------------------------------------------
# States and keyframe selection
# --------------------------------------------------------------------------

def _count(packed: np.ndarray) -> int:
    """Number of set pixels in a bit-packed mask."""
    return int(np.bitwise_count(packed).sum())


def _dilate(mask: np.ndarray, px: int) -> np.ndarray:
    kernel = np.ones((2 * px + 1, 2 * px + 1), np.uint8)
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def present(old: np.ndarray, new: np.ndarray, cfg: Config, tile: int = 16) -> np.ndarray:
    """The pixels of ``old`` that are still on screen in ``new``.

    Plain overlap is not enough: two pages of dense text overlap by half just by
    chance. So the decision is made per small tile (about one short word), which
    counts as present only if most of its old ink is found again.
    """
    hit = old & _dilate(new, cfg.presence_px)
    h, w = old.shape
    rows, cols = -(-h // tile), -(-w // tile)

    def per_tile(mask):
        padded = np.zeros((rows * tile, cols * tile), bool)
        padded[:h, :w] = mask
        return padded.reshape(rows, tile, cols, tile).sum(axis=(1, 3))

    ok = per_tile(hit) >= cfg.presence_need * per_tile(old)
    return old & np.repeat(np.repeat(ok, tile, 0), tile, 1)[:h, :w]


def blank_insets(f: Features) -> None:
    """Erase ink around a small face: a picture-in-picture window on a slide.

    Its contents change constantly and would look like new writing. Only the ink
    maps used for selection are affected; saved frames stay whole.
    """
    h, w = f.shape
    for i in np.flatnonzero((f.face[:, 0] > 0.03) & (f.face[:, 0] < 0.19)):
        size, x, y = f.face[i]
        half = 1.8 * size * h
        ink = f.mask(f.ink[i])
        ink[max(0, int((y - 1.4 * size) * h)):int((y + 2.4 * size) * h),
            max(0, int(x * w - half)):int(x * w + half)] = False
        f.ink[i] = np.packbits(ink)


def stable_ink(f: Features, content: np.ndarray) -> np.ndarray:
    """Ink that stays put for a few seconds, i.e. writing rather than movement."""
    dil = [np.packbits(_dilate(f.mask(row), 1)) for row in f.ink]
    out = np.zeros_like(f.ink)
    for i in np.flatnonzero(content):
        votes = np.zeros(f.shape, np.uint8)
        neighbours = [j for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < f.n]
        for j in neighbours:
            votes += f.mask(dil[j])
        out[i] = np.packbits(f.mask(f.ink[i]) & (votes >= max(1, len(neighbours) - 1)))
    return out


def static_ink(f: Features, content: np.ndarray, cfg: Config) -> np.ndarray:
    """Logos, header bars, board frames: ink that is there most of the time."""
    idx = np.flatnonzero(content)
    count = np.zeros(f.shape, np.int32)
    for i in idx:
        count += f.mask(f.ink[i])
    return _dilate(count > cfg.static_share * max(1, len(idx)), 2)


def segment(f: Features, stable: np.ndarray, static: np.ndarray,
            content: np.ndarray, cfg: Config) -> list[list[int]]:
    """Group content seconds into states (lists of sample indices)."""
    states: list[list[int]] = []
    current: list[int] = []
    pending: list[int] = []          # seconds that no longer look like the state
    recent: list[np.ndarray] = []    # stable ink of the last few seconds kept

    for i in np.flatnonzero(content):
        i = int(i)
        if not current:
            current, recent = [i], [f.mask(stable[i])]
            continue
        reference = np.logical_or.reduce(recent) & ~static
        # Only judge where the surface can be seen now: a lecturer walking in
        # front of writing hides it but does not erase it.
        seen = reference & f.mask(f.surf[i])
        lost = 0.0
        if seen.sum() >= 120:
            lost = 1.0 - present(seen, f.mask(f.ink[i]), cfg).sum() / seen.sum()

        if lost > cfg.lost_threshold:
            pending.append(i)
            if len(pending) >= 3:    # sustained, so not a passing occlusion
                states.append(current)
                current = pending
                recent = [f.mask(stable[j]) for j in pending]
                pending = []
        else:
            current.extend(pending + [i])
            pending = []
            recent = (recent + [f.mask(stable[i])])[-12:]
    current.extend(pending)
    if current:
        states.append(current)
    return states


@dataclass
class Keyframe:
    i: int                          # sample index, equal to the time in seconds
    ink: np.ndarray                 # full mask of the universe ink it shows
    state: int
    kind: str = "content"
    visible: list = field(default_factory=list)   # [[t0, t1], ...]
    new_fraction: float = 0.0


def select(f: Features, stable: np.ndarray, static: np.ndarray, states: list[list[int]],
           cfg: Config) -> list[Keyframe]:
    """Choose keyframes state by state."""
    chosen: list[Keyframe] = []
    for number, frames in enumerate(states):
        # Universe: ink that was stably there for at least three seconds.
        count = np.zeros(f.shape, np.int32)
        first_seen = np.full(f.shape, 1 << 30, np.int32)
        for order, i in enumerate(frames):
            s = f.mask(stable[i])
            count += s
            first_seen[s & (first_seen > order)] = order
        universe = (count >= min(cfg.persist, len(frames))) & ~static
        total = int(universe.sum())
        if total < cfg.min_state_ink or len(frames) < 3:
            continue
        gain_floor = max(cfg.min_gain, cfg.min_gain_frac * total)
        cover = [np.packbits(_dilate(f.mask(f.ink[i]), cfg.presence_px) & universe) for i in frames]
        sizes = np.array([_count(c) for c in cover], float)
        # Calm frames are sharper and have less of an arm across the writing.
        calm = 1.0 - 0.25 * np.clip(f.motion[frames] / 0.08, 0, 1)

        def best_in(lo: int, hi: int, covered: np.ndarray, want: np.ndarray) -> int:
            """Frame in [lo, hi) showing most of ``want`` not yet covered."""
            gains = np.array([_count(cover[k] & want & ~covered) for k in range(lo, hi)])
            score = gains * calm[lo:hi]
            near = np.flatnonzero(score >= 0.97 * score.max())
            # Among equals: calmest, then latest (most complete).
            return lo + max(near, key=lambda k: (-round(float(f.motion[frames[lo + k]]), 3), k))

        everything = np.packbits(universe)
        picks: list[int] = []

        # Milestones: whenever enough new writing has piled up (or a long time
        # passed with some), keep a frame. This is what preserves writing that
        # is later wiped or hidden, and gives each piece a usable time range.
        step = max(cfg.step_px, cfg.step_frac * total)
        done = np.zeros(f.shape, bool)      # ink already accounted for
        accumulated = np.zeros(f.shape, bool)
        last = 0
        for order in range(len(frames)):
            accumulated |= (first_seen == order) & universe
            fresh = int((accumulated & ~done).sum())
            waited = order - last
            if fresh >= step or (waited >= cfg.max_gap and fresh >= gain_floor):
                if len(frames) - order < 20:
                    break                   # the final frame below will do
                hi = min(len(frames), order + 15)
                k = best_in(max(0, order - 3), hi, np.packbits(np.zeros(f.shape, bool)),
                            np.packbits(accumulated))
                picks.append(k)
                done = accumulated.copy()
                last = order

        # Then cover whatever is still missing, biggest contribution first; the
        # first of these is normally the last and most complete board state.
        covered = np.zeros_like(everything)
        for k in picks:
            covered |= cover[k]
        for _ in range(8):
            k = best_in(0, len(frames), covered, everything)
            gain = _count(cover[k] & ~covered)
            if picks and gain < gain_floor:
                break
            picks.append(k)
            covered |= cover[k]

        # Drop picks that add nothing over the others (checked smallest first).
        picks = sorted(set(picks))
        for k in sorted(picks, key=lambda k: sizes[k]):
            if len(picks) == 1:
                break
            others = np.zeros_like(everything)
            for j in picks:
                if j != k:
                    others |= cover[j]
            unique = _count(cover[k] & ~others)
            similar = [j for j in picks if j != k
                       and _count(cover[k] & ~cover[j]) < gain_floor
                       and _count(cover[j] & ~cover[k]) < gain_floor]
            if similar and unique < gain_floor:
                picks.remove(k)

        # A later pick that shows nothing the one before it did not is a repeat.
        kept = picks[:1]
        for k in picks[1:]:
            ink = f.mask(cover[k])
            if present(ink, f.mask(cover[kept[-1]]), cfg).sum() < 0.97 * ink.sum():
                kept.append(k)
        picks = kept

        # Times: a frame's content runs from when its new ink appeared until
        # most of it is gone.
        previous = None
        for k in picks:
            ink = f.mask(cover[k])
            new = ink if previous is None else ink & ~present(ink, previous, cfg)
            previous = ink
            # A frame that adds almost nothing new is timed by all its ink.
            fresh = new if new.sum() >= 0.1 * ink.sum() else ink
            start = _walk(k, -1, len(frames), lambda j: _share(f, frames[j], fresh, cfg) >= 0.4)
            end = _walk(k, +1, len(frames), lambda j: _share(f, frames[j], ink, cfg) >= 0.5)
            chosen.append(Keyframe(i=frames[k], ink=ink, state=number,
                                   visible=_runs(frames[start:end + 1]),
                                   new_fraction=float(new.sum()) / max(1, int(ink.sum()))))
    return chosen


def _share(f: Features, i: int, ink: np.ndarray, cfg: Config) -> float:
    """How much of ``ink`` can be seen at second ``i``."""
    return present(ink, f.mask(f.ink[i]), cfg).sum() / max(1, int(ink.sum()))


def _walk(k: int, step: int, n: int, shows, patience: int = 8) -> int:
    """Furthest position from ``k`` still showing the content.

    Gaps up to ``patience`` seconds are skipped: the lecturer walking past does
    not end the time the writing was up.
    """
    last, j = k, k + step
    while 0 <= j < n and abs(j - last) <= patience:
        if shows(j):
            last = j
        j += step
    return last


def _runs(samples: list[int]) -> list[list[float]]:
    """Contiguous stretches of seconds; talking-head breaks split them."""
    runs: list[list[float]] = []
    for s in samples:
        if runs and s - runs[-1][1] <= 3:
            runs[-1][1] = s + 1
        else:
            runs.append([s, s + 1])
    return runs


def union_intervals(a: list, b: list) -> list:
    out: list[list[float]] = []
    for lo, hi in sorted(a + b):
        if out and lo <= out[-1][1] + 3:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return out


# --------------------------------------------------------------------------
# Cross-state de-duplication
# --------------------------------------------------------------------------

class Aligner:
    """Homography between two frames from ORB features, cached per frame."""

    def __init__(self, images: dict[int, np.ndarray], shape: tuple[int, int]):
        self.orb = cv2.ORB_create(nfeatures=2500, fastThreshold=10)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.h, self.w = shape
        self.images, self.cache = images, {}

    def _features(self, i):
        if i not in self.cache:
            gray = cv2.cvtColor(cv2.resize(self.images[i], (self.w, self.h)), cv2.COLOR_BGR2GRAY)
            self.cache[i] = self.orb.detectAndCompute(gray, None)
        return self.cache[i]

    def homography(self, a: int, b: int) -> np.ndarray | None:
        ka, da = self._features(a)
        kb, db = self._features(b)
        if da is None or db is None or len(ka) < 30 or len(kb) < 30:
            return None
        good = [m[0] for m in self.matcher.knnMatch(da, db, k=2)
                if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
        if len(good) < 25:
            return None
        src = np.float32([ka[m.queryIdx].pt for m in good])
        dst = np.float32([kb[m.trainIdx].pt for m in good])
        H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        if H is None or inliers.sum() < max(25, 0.4 * len(good)):
            return None
        return H


def shows(a: Keyframe, b: Keyframe, aligner: Aligner, cfg: Config) -> np.ndarray:
    """The part of ``a``'s writing that can also be read in ``b``."""
    direct = present(a.ink, b.ink, cfg)
    # A screen capture never pans or zooms.
    if cfg.style == "slides" or direct.sum() >= 0.93 * a.ink.sum():
        return direct
    H = aligner.homography(a.i, b.i)
    if H is None:
        return direct
    scale = float(np.sqrt(abs(np.linalg.det(H[:2, :2]))))
    if not 0.65 <= scale <= 1.6:       # a much smaller copy is harder to read
        return direct
    h, w = a.ink.shape
    # ``b``'s ink drawn in ``a``'s coordinates; what ``b`` cannot see stays empty.
    b_in_a = cv2.warpPerspective(b.ink.astype(np.uint8), H, (w, h),
                                 flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) > 0
    return direct | present(a.ink, b_in_a, replace(cfg, presence_px=4, presence_need=0.55))


def largest_gap(missing: np.ndarray, ink: np.ndarray, tile: int = 16) -> int:
    """Size, in tiles, of the biggest patch of writing that is mostly missing.

    Scattered noise gives single tiles; a word nobody else shows gives a cluster.
    """
    h, w = ink.shape
    rows, cols = -(-h // tile), -(-w // tile)

    def per_tile(mask):
        padded = np.zeros((rows * tile, cols * tile), bool)
        padded[:h, :w] = mask
        return padded.reshape(rows, tile, cols, tile).sum(axis=(1, 3))

    total = per_tile(ink)
    bad = ((total >= 12) & (per_tile(missing) > 0.6 * total)).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(bad, connectivity=8)
    return int(stats[1:, cv2.CC_STAT_AREA].max()) if count > 1 else 0


def dedupe(keyframes: list[Keyframe], images: dict[int, np.ndarray], cfg: Config,
           shape: tuple[int, int]) -> list[Keyframe]:
    """Drop frames whose writing is shown by frames from other states.

    On paper and boards the page slides and the camera pans and zooms, so one
    frame is often covered by two or three others *together*, never by one.
    Frames of the same state are left alone: there the earlier one being a
    subset of the later one is the point of a milestone.
    """
    aligner = Aligner(images, shape)
    alive = list(keyframes)
    need = {"slides": 0.93, "paper": 0.92, "board": 0.88}[cfg.style]
    # Smallest first, so fragments go and the fullest views survive.
    for a in sorted(keyframes, key=lambda k: (int(k.ink.sum()), k.i)):
        total = int(a.ink.sum())
        others = [b for b in alive if b is not a and b.state != a.state]
        # Slides come back much later, so any distance is fine for them. On
        # boards and paper only nearby frames are compared loosely (with
        # alignment); far apart they must be identical both ways, as when the
        # same typed slide is shown again.
        near = [b for b in others if cfg.style == "slides" or abs(a.i - b.i) <= 420]
        twin = next((b for b in others if b not in near
                     and present(a.ink, b.ink, cfg).sum() >= 0.95 * total
                     and present(b.ink, a.ink, cfg).sum() >= 0.95 * b.ink.sum()), None)
        keeper = twin
        if keeper is None and total:
            covered = np.zeros(a.ink.shape, bool)
            best = 0
            for b in sorted(near, key=lambda k: (-int(k.ink.sum()), -k.i)):
                part = shows(a, b, aligner, cfg)
                if cfg.style == "slides":
                    covered = part                 # one slide, never a mix of two
                else:
                    covered |= part
                if part.sum() > best:
                    best, keeper = int(part.sum()), b
                if covered.sum() >= need * total and largest_gap(a.ink & ~covered, a.ink) < 6:
                    break
            else:
                keeper = None
        if keeper is not None or not total:
            if keeper is not None:
                keeper.visible = union_intervals(keeper.visible, a.visible)
            alive = [k for k in alive if k is not a]
    return sorted(alive, key=lambda k: k.i)
