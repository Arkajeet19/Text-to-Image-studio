# Text to Image Studio

A text-to-image web app: **React** UI, **FastAPI** backend, **Stable Diffusion 1.5** running through
**Hugging Face Diffusers** on **PyTorch**. Tuned for an 8 GB GPU (RTX 3050).

![Text to Image Studio](docs/screenshot.png)

## Features

- Text-to-image and image-to-image (upload a picture, reimagine it with a prompt)
- Style presets, size presets (square, portrait, landscape, wallpaper), steps, guidance, seed, 1-4 images
- Job queue with live step-by-step progress, queue position and a Cancel button
- Gallery of everything you generated, with **Reuse settings** (restores prompt + seed to reproduce an image)
- Generation settings are embedded in each PNG (`parameters` text chunk, same layout as other SD tools)
- Mock mode (`T2I_MOCK=1`) so the whole app runs without a GPU for UI work and tests

## Architecture

```
React (Vite)  --HTTP-->  FastAPI  --queue-->  single GPU worker thread  -->  Diffusers pipeline
   polls /api/jobs/{id}        |                 (one job at a time)           (SD 1.5, fp16)
                               +--> backend/outputs/*.png + *.json  (served at /outputs)
```

- `backend/app/schemas.py` request validation, including size / batch limits for 8 GB VRAM
- `backend/app/engine.py` model loading, VRAM optimizations, txt2img + img2img, cancellation between steps
- `backend/app/jobs.py` queue, worker thread, saving images and metadata
- `backend/app/main.py` REST API
- `frontend/src/` React UI

img2img reuses the weights of the text-to-image pipeline (`pipe.components`), so it costs no extra VRAM.

## Setup (Windows, NVIDIA GPU)

You need Python 3.10+ and Node 18+. The first run downloads the model (about 4 GB).

### 1. Backend

```powershell
cd backend
python -m venv .venv
.venv\Scripts\activate

# Install the CUDA build of PyTorch first (check https://pytorch.org for the exact command for your CUDA version):
pip install torch --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
python -m uvicorn app.main:app --port 8000
```

Check it found your GPU: open http://127.0.0.1:8000/api/health. `device` should say `cuda`.
If it says `cpu`, you installed the CPU build of torch; reinstall it with the command above.

### 2. Frontend (new terminal)

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173.

### Single-process mode (optional)

```powershell
cd frontend; npm run build
cd ..\backend; python -m uvicorn app.main:app --port 8000
```

The backend then serves the built UI itself at http://127.0.0.1:8000.

## Configuration (environment variables)

| Variable | Default | Meaning |
| --- | --- | --- |
| `T2I_MODEL_ID` | `stable-diffusion-v1-5/stable-diffusion-v1-5` | Any SD 1.5 compatible Hugging Face repo, or a local folder |
| `T2I_CPU_OFFLOAD` | `0` | Set `1` if you hit out-of-memory errors (slower, uses much less VRAM) |
| `T2I_ATTENTION_SLICING` | `1` | Lower VRAM at a small speed cost |
| `T2I_SAFETY_CHECKER` | `1` | Set `0` to disable the NSFW filter (flagged images are blacked out by the checker) |
| `T2I_MOCK` | `0` | `1` = fake images, no GPU or model download |
| `T2I_OUTPUT_DIR` | `backend/outputs` | Where images are saved |
| `T2I_CORS_ORIGINS` | the Vite dev URLs | Comma-separated allowed origins |

PowerShell example: `$env:T2I_CPU_OFFLOAD = "1"; python -m uvicorn app.main:app --port 8000`

## VRAM notes (8 GB)

- fp16 weights + attention slicing + VAE slicing are enabled by default
- Sides are limited to 256-768 px and the total pixels per job to 4 x 512x512, so
  `768x768` is capped at 1 image per job. Edit `MAX_SIDE` / `PIXEL_BUDGET` in `schemas.py` to change this
- SD 1.5 is trained at 512x512; sizes far from that can give repeated or distorted subjects
- On an out-of-memory error the job fails with a clear message and the server keeps running

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Model status, GPU, limits |
| POST | `/api/generate` | JSON body, starts a text-to-image job |
| POST | `/api/img2img` | multipart form with `image` + parameters, starts an img2img job |
| GET | `/api/jobs/{id}` | Status, step progress, results |
| POST | `/api/jobs/{id}/cancel` | Cancel a queued or running job |
| GET | `/api/gallery` | Saved images with their settings |
| DELETE | `/api/gallery/{id}` | Delete an image |

Interactive docs: http://127.0.0.1:8000/docs

## Tests

```powershell
cd backend
pip install pytest httpx
pytest -q
```

Tests run against the mock engine, so they need no GPU.

## Ideas to extend it

- LoRA loading for a game concept-art style (`pipe.load_lora_weights`)
- ControlNet (canny / depth) for structure-guided generation
- Feed results into your super-resolution project to go from 512px to 2K
- SDXL-Turbo / SD 2.1 as a model dropdown (needs a different pipeline class)
- Persist jobs in SQLite and stream progress over WebSocket / SSE instead of polling
