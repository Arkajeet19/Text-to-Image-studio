"""Model loading and image generation.

torch / diffusers are imported lazily so the whole app (API, queue, UI) can run in
mock mode (T2I_MOCK=1) on machines without a GPU, which is handy for development and tests.
"""
import logging
import os
import random
import textwrap
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageOps

from .schemas import GenParams

log = logging.getLogger("t2i.engine")


class Cancelled(Exception):
    """Raised inside the diffusion loop when a job is cancelled."""


def _flag(name: str, default: bool) -> bool:
    return os.getenv(name, "1" if default else "0").strip().lower() in {"1", "true", "yes", "on"}


# (image, nsfw_flagged, seed_used)
Result = Tuple[Image.Image, bool, int]


class Engine:
    def __init__(self) -> None:
        self.mock = _flag("T2I_MOCK", False)
        self.model_id = os.getenv("T2I_MODEL_ID", "stable-diffusion-v1-5/stable-diffusion-v1-5")
        self.safety_checker = _flag("T2I_SAFETY_CHECKER", True)
        self.cpu_offload = _flag("T2I_CPU_OFFLOAD", False)
        self.attention_slicing = _flag("T2I_ATTENTION_SLICING", True)

        self.state = "idle"  # idle | loading | ready | error
        self.error: Optional[str] = None
        self.device = "mock" if self.mock else "cpu"
        self.gpu_name: Optional[str] = None
        self.vram_gb: Optional[float] = None

        self._ready = threading.Event()
        self._torch = None
        self._t2i = None
        self._i2i = None

    # ------------------------------------------------------------------ loading
    def start_loading(self) -> None:
        threading.Thread(target=self._load, name="model-loader", daemon=True).start()

    def _load(self) -> None:
        self.state = "loading"
        try:
            if self.mock:
                self.gpu_name = "Mock backend (no GPU)"
                time.sleep(0.5)
            else:
                self._load_diffusers()
            self.state = "ready"
            log.info("Engine ready (device=%s)", self.device)
        except Exception as exc:  # noqa: BLE001 - surface any load failure in /api/health
            log.exception("Model failed to load")
            self.state = "error"
            self.error = str(exc)
        finally:
            self._ready.set()

    def _load_diffusers(self) -> None:
        import torch
        from diffusers import (
            DPMSolverMultistepScheduler,
            StableDiffusionImg2ImgPipeline,
            StableDiffusionPipeline,
        )

        self._torch = torch
        cuda = torch.cuda.is_available()
        self.device = "cuda" if cuda else "cpu"
        dtype = torch.float16 if cuda else torch.float32
        if cuda:
            props = torch.cuda.get_device_properties(0)
            self.gpu_name = props.name
            self.vram_gb = round(props.total_memory / 1024**3, 1)
        else:
            log.warning("CUDA not available - running on CPU will be very slow.")

        kwargs: Dict = {"torch_dtype": dtype, "use_safetensors": True}
        if not self.safety_checker:
            kwargs.update(safety_checker=None, requires_safety_checker=False)

        log.info("Loading %s (%s) ...", self.model_id, dtype)
        pipe = StableDiffusionPipeline.from_pretrained(self.model_id, **kwargs)
        # DPM++ 2M Karras gives good images in ~20-25 steps.
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config, use_karras_sigmas=True
        )
        if cuda and self.cpu_offload:
            pipe.enable_model_cpu_offload()  # slowest, lowest VRAM
        else:
            pipe.to(self.device)
        if self.attention_slicing:
            pipe.enable_attention_slicing()
        pipe.vae.enable_slicing()
        pipe.set_progress_bar_config(disable=True)

        self._t2i = pipe
        # Share the already-loaded weights with an img2img pipeline - no extra VRAM.
        self._i2i = StableDiffusionImg2ImgPipeline(
            **pipe.components, requires_safety_checker=self.safety_checker
        )
        self._i2i.set_progress_bar_config(disable=True)

    def wait_ready(self) -> None:
        self._ready.wait()
        if self.state != "ready":
            raise RuntimeError(f"Model failed to load: {self.error}")

    def info(self) -> Dict:
        return {
            "status": self.state,
            "error": self.error,
            "device": self.device,
            "gpu": self.gpu_name,
            "vram_gb": self.vram_gb,
            "model": self.model_id,
            "mock": self.mock,
        }

    # --------------------------------------------------------------- generation
    @staticmethod
    def total_steps(kind: str, p: GenParams) -> int:
        if kind == "img2img":
            return max(1, min(p.steps, int(p.steps * p.strength)))
        return p.steps

    def generate(
        self,
        kind: str,
        p: GenParams,
        seed: int,
        init_image: Optional[Image.Image],
        on_progress: Callable[[int], None],
        is_cancelled: Callable[[], bool],
    ) -> List[Result]:
        total = self.total_steps(kind, p)
        seeds = [seed + i for i in range(p.num_images)]

        if self.mock:
            return self._mock(kind, p, seeds, init_image, total, on_progress, is_cancelled)

        torch = self._torch
        # One generator per image so every image's seed is reproducible on its own.
        generators = [torch.Generator(device="cpu").manual_seed(s) for s in seeds]

        def on_step_end(_pipe, step, _timestep, callback_kwargs):
            if is_cancelled():
                raise Cancelled()
            on_progress(min(step + 1, total))
            return callback_kwargs

        common = dict(
            prompt=p.prompt,
            negative_prompt=p.negative_prompt or None,
            num_inference_steps=p.steps,
            guidance_scale=p.guidance,
            num_images_per_prompt=p.num_images,
            generator=generators,
            callback_on_step_end=on_step_end,
        )
        try:
            with torch.inference_mode():
                if kind == "img2img":
                    out = self._i2i(image=init_image, strength=p.strength, **common)
                else:
                    out = self._t2i(width=p.width, height=p.height, **common)
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise RuntimeError(
                "GPU ran out of memory. Try a smaller size, fewer images, or start the server "
                "with T2I_CPU_OFFLOAD=1."
            ) from exc

        flags = getattr(out, "nsfw_content_detected", None) or [False] * len(out.images)
        return [(img, bool(f), s) for img, f, s in zip(out.images, flags, seeds)]

    # --------------------------------------------------------------------- mock
    def _mock(self, kind, p, seeds, init_image, total, on_progress, is_cancelled) -> List[Result]:
        for step in range(total):
            if is_cancelled():
                raise Cancelled()
            time.sleep(0.06)
            on_progress(step + 1)
        size = init_image.size if init_image is not None else (p.width, p.height)
        return [(self._mock_image(p, s, size, init_image), False, s) for s in seeds]

    @staticmethod
    def _mock_image(p: GenParams, seed: int, size: Tuple[int, int], init_image) -> Image.Image:
        rng = random.Random(seed)
        w, h = size
        c1 = tuple(rng.randint(15, 110) for _ in range(3))
        c2 = tuple(rng.randint(130, 255) for _ in range(3))
        grad = Image.linear_gradient("L").rotate(rng.choice([0, 90, 180, 270])).resize((w, h))
        img = ImageOps.colorize(grad, black=c1, white=c2).convert("RGB")
        draw = ImageDraw.Draw(img)
        for _ in range(8):
            r = rng.randint(min(w, h) // 10, min(w, h) // 3)
            x, y = rng.randint(0, w), rng.randint(0, h)
            col = tuple(rng.randint(0, 255) for _ in range(3))
            draw.ellipse((x - r, y - r, x + r, y + r), outline=col, width=3)
        if init_image is not None:
            img = Image.blend(init_image.resize((w, h)), img, 0.5)
            draw = ImageDraw.Draw(img)
        header = f"MOCK PREVIEW  seed {seed}  {w}x{h}"
        lines = [header] + textwrap.wrap(p.prompt, width=max(12, w // 7))[:8]
        for i, line in enumerate(lines):
            y = 12 + i * 14
            draw.text((13, y + 1), line, fill=(0, 0, 0))
            draw.text((12, y), line, fill=(255, 255, 255))
        return img
