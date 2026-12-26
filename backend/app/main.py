import io
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import ValidationError

from .engine import Engine
from .jobs import JobManager
from .schemas import MAX_SIDE, MIN_SIDE, PIXEL_BUDGET, GenParams

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

BACKEND_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = Path(os.getenv("T2I_OUTPUT_DIR", BACKEND_DIR / "outputs"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
FRONTEND_DIST = BACKEND_DIR.parent / "frontend" / "dist"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

engine = Engine()
jobs = JobManager(engine, OUT_DIR)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.start_loading()  # model loads in the background; the API is up immediately
    jobs.start()
    yield


app = FastAPI(title="Text-to-Image API", version="1.0.0", lifespan=lifespan)

origins = os.getenv("T2I_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in origins if o.strip()],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------ error helpers
def format_errors(errors) -> str:
    parts = []
    for err in errors:
        loc = [str(x) for x in err.get("loc", ()) if x not in ("body", "form")]
        msg = str(err.get("msg", "invalid value")).removeprefix("Value error, ")
        parts.append(f"{loc[-1]}: {msg}" if loc else msg)
    return "; ".join(parts)


@app.exception_handler(RequestValidationError)
async def validation_handler(_request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"detail": format_errors(exc.errors())})


def fit_init_image(img: Image.Image) -> Image.Image:
    """Scale the input image into the supported size range, keeping its aspect ratio."""
    w, h = img.size
    scale = min(1.0, MAX_SIDE / max(w, h))
    if min(w, h) * scale < MIN_SIDE:
        scale = MIN_SIDE / min(w, h)
    nw = max(8, round(w * scale / 8) * 8)
    nh = max(8, round(h * scale / 8) * 8)
    if max(nw, nh) > MAX_SIDE or min(nw, nh) < MIN_SIDE:
        raise HTTPException(422, "That image's aspect ratio is too extreme; crop it closer to square.")
    return img.resize((nw, nh), Image.LANCZOS)


# ------------------------------------------------------------------------- routes
@app.get("/api/health")
def health():
    return {
        **engine.info(),
        "queue_length": jobs.queue_length(),
        "limits": {
            "min_side": MIN_SIDE,
            "max_side": MAX_SIDE,
            "pixel_budget": PIXEL_BUDGET,
            "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
        },
    }


@app.post("/api/generate")
def generate(params: GenParams):
    """Text-to-image. Returns a job; poll GET /api/jobs/{id} for progress."""
    return jobs.public(jobs.submit("txt2img", params))


@app.post("/api/img2img")
async def img2img(
    image: UploadFile = File(...),
    prompt: str = Form(...),
    negative_prompt: str = Form(""),
    steps: int = Form(25),
    guidance: float = Form(7.5),
    strength: float = Form(0.7),
    seed: Optional[int] = Form(None),
    num_images: int = Form(1),
):
    """Image-to-image: transform an uploaded picture guided by the prompt."""
    data = await image.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Image is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:  # noqa: BLE001
        raise HTTPException(400, "Could not read that file as an image.")
    img = fit_init_image(ImageOps.exif_transpose(img).convert("RGB"))
    try:
        params = GenParams(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=img.width,
            height=img.height,
            steps=steps,
            guidance=guidance,
            strength=strength,
            seed=seed,
            num_images=num_images,
        )
    except ValidationError as exc:
        raise HTTPException(422, format_errors(exc.errors()))
    return jobs.public(jobs.submit("img2img", params, img))


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job id (the server may have restarted).")
    return jobs.public(job)


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    job = jobs.cancel(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job id.")
    return jobs.public(job)


@app.get("/api/gallery")
def gallery(limit: int = 60):
    return {"items": jobs.gallery(max(1, min(limit, 200)))}


@app.delete("/api/gallery/{image_id}")
def delete_image(image_id: str):
    if not jobs.delete_image(image_id):
        raise HTTPException(404, "Image not found.")
    return {"deleted": image_id}


app.mount("/outputs", StaticFiles(directory=OUT_DIR), name="outputs")

# Optional single-process deployment: `npm run build` in frontend/, then serve it from here.
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
