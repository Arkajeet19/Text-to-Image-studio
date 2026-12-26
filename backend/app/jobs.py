"""In-process job queue. One worker thread owns the GPU, so jobs run strictly one at a time."""
import json
import logging
import queue
import random
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from .engine import Cancelled, Engine
from .schemas import GenParams

log = logging.getLogger("t2i.jobs")

ACTIVE = ("queued", "running")
IMAGE_ID_RE = re.compile(r"^[0-9a-f]{32}_\d+$")


@dataclass
class Job:
    id: str
    kind: str  # "txt2img" | "img2img"
    params: GenParams
    init_image: Optional[Image.Image] = None
    status: str = "queued"  # queued | running | done | failed | cancelled
    step: int = 0
    total_steps: int = 0
    seed: Optional[int] = None
    images: List[dict] = field(default_factory=list)
    error: Optional[str] = None
    cancel_requested: bool = False
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None


class JobManager:
    def __init__(self, engine: Engine, out_dir: Path, max_history: int = 200) -> None:
        self.engine = engine
        self.out_dir = out_dir
        self.max_history = max_history
        self.jobs: Dict[str, Job] = {}
        self.order: List[str] = []
        self.lock = threading.Lock()
        self.pending: "queue.Queue[str]" = queue.Queue()
        self._thread = threading.Thread(target=self._worker, name="gpu-worker", daemon=True)

    def start(self) -> None:
        self._thread.start()

    # ------------------------------------------------------------------ public API
    def submit(self, kind: str, params: GenParams, init_image: Optional[Image.Image] = None) -> Job:
        job = Job(id=uuid.uuid4().hex, kind=kind, params=params, init_image=init_image)
        with self.lock:
            self.jobs[job.id] = job
            self.order.append(job.id)
            self._trim()
        self.pending.put(job.id)
        return job

    def get(self, job_id: str) -> Optional[Job]:
        with self.lock:
            return self.jobs.get(job_id)

    def cancel(self, job_id: str) -> Optional[Job]:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                return None
            if job.status == "queued":
                job.status = "cancelled"
                job.finished_at = time.time()
                job.init_image = None
            elif job.status == "running":
                job.cancel_requested = True  # picked up between diffusion steps
            return job

    def queue_length(self) -> int:
        with self.lock:
            return sum(1 for j in self.jobs.values() if j.status in ACTIVE)

    def public(self, job: Job) -> dict:
        with self.lock:
            ahead = None
            if job.status == "queued":
                ahead = 0
                for jid in self.order:
                    if jid == job.id:
                        break
                    if self.jobs[jid].status in ACTIVE:
                        ahead += 1
        duration = None
        if job.started_at and job.finished_at:
            duration = round(job.finished_at - job.started_at, 2)
        return {
            "id": job.id,
            "kind": job.kind,
            "status": job.status,
            "cancel_requested": job.cancel_requested,
            "step": job.step,
            "total_steps": job.total_steps,
            "queue_position": ahead,
            "seed": job.seed,
            "images": job.images,
            "error": job.error,
            "duration": duration,
            "params": job.params.model_dump(),
        }

    def gallery(self, limit: int = 60) -> List[dict]:
        files = sorted(self.out_dir.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)
        items: List[dict] = []
        for f in files[:limit]:
            try:
                meta = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            meta["id"] = f.stem
            if not (self.out_dir / f"{f.stem}.png").exists():
                continue
            meta["url"] = f"/outputs/{f.stem}.png"
            items.append(meta)
        items.sort(key=lambda m: (-m.get("created_at", 0), m.get("index", 0)))
        return items

    def delete_image(self, image_id: str) -> bool:
        if not IMAGE_ID_RE.match(image_id):  # also blocks path traversal
            return False
        existed = False
        for ext in ("png", "json"):
            path = self.out_dir / f"{image_id}.{ext}"
            if path.exists():
                path.unlink()
                existed = True
        return existed

    # ---------------------------------------------------------------------- worker
    def _trim(self) -> None:
        while len(self.order) > self.max_history:
            victim = next((j for j in self.order if self.jobs[j].status not in ACTIVE), None)
            if victim is None:
                break
            self.order.remove(victim)
            del self.jobs[victim]

    def _worker(self) -> None:
        while True:
            job_id = self.pending.get()
            with self.lock:
                job = self.jobs.get(job_id)
                if job is None or job.status != "queued":
                    continue  # cancelled while waiting
                job.status = "running"
                job.started_at = time.time()
            self._run(job)

    def _run(self, job: Job) -> None:
        p = job.params
        try:
            self.engine.wait_ready()
            seed = p.seed if p.seed is not None else random.randint(0, 2**32 - 1 - p.num_images)
            job.seed = seed
            job.total_steps = self.engine.total_steps(job.kind, p)

            def on_progress(step: int) -> None:
                job.step = step

            results = self.engine.generate(
                job.kind, p, seed, job.init_image, on_progress, lambda: job.cancel_requested
            )
            job.images = self._save(job, results)
            job.status = "done"
        except Cancelled:
            job.status = "cancelled"
        except Exception as exc:  # noqa: BLE001
            log.exception("Job %s failed", job.id)
            job.status = "failed"
            job.error = str(exc)
        finally:
            job.finished_at = time.time()
            job.init_image = None

    def _save(self, job: Job, results) -> List[dict]:
        p = job.params
        created = time.time()
        saved = []
        for index, (img, flagged, seed) in enumerate(results):
            image_id = f"{job.id}_{index}"
            info = PngInfo()
            info.add_text("parameters", self._parameters_text(job, img, seed))
            img.save(self.out_dir / f"{image_id}.png", pnginfo=info)
            meta = {
                "id": image_id,
                "job_id": job.id,
                "index": index,
                "kind": job.kind,
                "prompt": p.prompt,
                "negative_prompt": p.negative_prompt,
                "width": img.width,
                "height": img.height,
                "steps": p.steps,
                "guidance": p.guidance,
                "seed": seed,
                "strength": p.strength if job.kind == "img2img" else None,
                "model": self.engine.model_id,
                "nsfw_flagged": flagged,
                "created_at": created,
            }
            (self.out_dir / f"{image_id}.json").write_text(json.dumps(meta), encoding="utf-8")
            saved.append(
                {
                    "id": image_id,
                    "url": f"/outputs/{image_id}.png",
                    "seed": seed,
                    "width": img.width,
                    "height": img.height,
                    "nsfw_flagged": flagged,
                }
            )
        return saved

    def _parameters_text(self, job: Job, img: Image.Image, seed: int) -> str:
        """Embedded in the PNG in the same layout other SD tools use, so it stays reproducible."""
        p = job.params
        text = p.prompt
        if p.negative_prompt:
            text += f"\nNegative prompt: {p.negative_prompt}"
        text += (
            f"\nSteps: {p.steps}, Sampler: DPM++ 2M Karras, CFG scale: {p.guidance}, Seed: {seed}, "
            f"Size: {img.width}x{img.height}, Model: {self.engine.model_id}"
        )
        if job.kind == "img2img":
            text += f", Denoising strength: {p.strength}"
        return text
