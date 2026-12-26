import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  cancelJob,
  deleteImage,
  getGallery,
  getHealth,
  getJob,
  imageUrl,
  startGenerate,
  startImg2Img,
} from "./api.js";

const SIZES = [
  { label: "Square", w: 512, h: 512 },
  { label: "Portrait", w: 512, h: 768 },
  { label: "Landscape", w: 768, h: 512 },
  { label: "Wallpaper", w: 768, h: 448 },
  { label: "Large square", w: 768, h: 768 },
];

const STYLES = [
  { label: "None", text: "" },
  { label: "Concept art", text: "concept art, matte painting, highly detailed, dramatic lighting, artstation" },
  { label: "Cinematic", text: "cinematic still, volumetric light, shallow depth of field, 35mm film" },
  { label: "Anime", text: "anime style, vibrant colors, clean line art, studio quality" },
  { label: "Photo", text: "photorealistic, sharp focus, natural lighting, 8k, dslr" },
  { label: "Pixel art", text: "pixel art, 16-bit, limited palette" },
  { label: "Watercolor", text: "watercolor painting, soft washes, paper texture" },
];

const EXAMPLES = [
  "a floating island city above the clouds at sunrise, waterfalls pouring into mist",
  "overgrown sci-fi space station corridor, bioluminescent plants, volumetric fog",
  "a cozy cabin by a frozen lake under the northern lights",
  "ruined desert temple half buried in dunes, golden hour, a lone explorer",
];

const DEFAULT_NEGATIVE = "blurry, low quality, deformed, watermark, text, extra limbs";

const DEFAULTS = {
  prompt: "",
  negative_prompt: DEFAULT_NEGATIVE,
  width: 512,
  height: 512,
  steps: 25,
  guidance: 7.5,
  strength: 0.7,
  num_images: 1,
  seed: "",
};

const loadPref = (key, fallback) => {
  try {
    const v = localStorage.getItem(key);
    return v === null ? fallback : JSON.parse(v);
  } catch {
    return fallback;
  }
};
const savePref = (key, value) => {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    /* storage unavailable */
  }
};

export default function App() {
  const [form, setForm] = useState(() => ({ ...DEFAULTS, ...loadPref("t2i.form", {}), seed: "" }));
  const [mode, setMode] = useState("txt2img");
  const [style, setStyle] = useState(() => loadPref("t2i.style", "None"));
  const [initFile, setInitFile] = useState(null);
  const [initPreview, setInitPreview] = useState(null);
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState(false);
  const [job, setJob] = useState(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [gallery, setGallery] = useState([]);
  const [lightbox, setLightbox] = useState(null);
  const [notice, setNotice] = useState("");
  const pollRef = useRef(null);

  const set = (patch) => setForm((f) => ({ ...f, ...patch }));

  useEffect(() => {
    const { seed, ...rest } = form;
    savePref("t2i.form", rest);
  }, [form]);
  useEffect(() => savePref("t2i.style", style), [style]);

  // ---- server health (also tells us when the model has finished loading)
  useEffect(() => {
    let stop = false;
    let timer;
    const tick = async () => {
      try {
        const h = await getHealth();
        if (stop) return;
        setHealth(h);
        setHealthError(false);
        timer = setTimeout(tick, h.status === "loading" ? 1500 : 8000);
      } catch {
        if (stop) return;
        setHealthError(true);
        timer = setTimeout(tick, 3000);
      }
    };
    tick();
    return () => {
      stop = true;
      clearTimeout(timer);
    };
  }, []);

  const refreshGallery = useCallback(() => {
    getGallery()
      .then((d) => setGallery(d.items))
      .catch(() => {});
  }, []);
  useEffect(refreshGallery, [refreshGallery]);

  // ---- poll the active job
  const jobId = job?.id;
  const jobStatus = job?.status;
  useEffect(() => {
    if (!jobId || (jobStatus !== "queued" && jobStatus !== "running")) return;
    let stop = false;
    const tick = async () => {
      try {
        const j = await getJob(jobId);
        if (stop) return;
        setJob(j);
        if (j.status === "queued" || j.status === "running") {
          pollRef.current = setTimeout(tick, 400);
        } else {
          if (j.status === "failed") setError(j.error || "Generation failed.");
          refreshGallery();
        }
      } catch (e) {
        if (stop) return;
        setError(e.message);
        pollRef.current = setTimeout(tick, 2000);
      }
    };
    tick();
    return () => {
      stop = true;
      clearTimeout(pollRef.current);
    };
  }, [jobId, jobStatus === "queued" || jobStatus === "running", refreshGallery]); // eslint-disable-line react-hooks/exhaustive-deps

  const busy = submitting || job?.status === "queued" || job?.status === "running";
  const modelReady = health?.status === "ready";

  const fullPrompt = useMemo(() => {
    const extra = STYLES.find((s) => s.label === style)?.text;
    return extra ? `${form.prompt.trim()}, ${extra}` : form.prompt.trim();
  }, [form.prompt, style]);

  const maxImages = Math.max(1, Math.floor((health?.limits?.pixel_budget ?? 4 * 512 * 512) / (form.width * form.height)));
  useEffect(() => {
    if (mode === "txt2img" && form.num_images > maxImages) set({ num_images: maxImages });
  }, [maxImages, mode]); // eslint-disable-line react-hooks/exhaustive-deps

  const chooseFile = (file) => {
    if (!file) return;
    if (initPreview) URL.revokeObjectURL(initPreview);
    setInitFile(file);
    setInitPreview(URL.createObjectURL(file));
  };

  const submit = async (e) => {
    e?.preventDefault();
    if (busy) return;
    setError("");
    if (!form.prompt.trim()) return setError("Describe what you want to see first.");
    if (mode === "img2img" && !initFile) return setError("Choose an input image for image-to-image.");
    setSubmitting(true);
    setJob(null);
    try {
      const params = {
        ...form,
        prompt: fullPrompt,
        seed: form.seed === "" ? null : Number(form.seed),
        num_images: Number(form.num_images),
      };
      const j =
        mode === "img2img" ? await startImg2Img(initFile, params) : await startGenerate(params);
      setJob(j);
    } catch (err) {
      setError(err.message);
    } finally {
      setSubmitting(false);
    }
  };

  const cancel = async () => {
    if (!job) return;
    try {
      setJob(await cancelJob(job.id));
    } catch (err) {
      setError(err.message);
    }
  };

  const reuse = (meta) => {
    setMode("txt2img");
    setStyle("None");
    set({
      prompt: meta.prompt,
      negative_prompt: meta.negative_prompt ?? "",
      width: meta.width,
      height: meta.height,
      steps: meta.steps,
      guidance: meta.guidance,
      seed: meta.seed,
    });
    setLightbox(null);
    window.scrollTo({ top: 0, behavior: "smooth" });
    flash("Settings loaded, including the seed");
  };

  const remove = async (img) => {
    try {
      await deleteImage(img.id);
      setLightbox(null);
      setGallery((g) => g.filter((x) => x.id !== img.id));
      setJob((j) => (j ? { ...j, images: j.images.filter((x) => x.id !== img.id) } : j));
    } catch (err) {
      setError(err.message);
    }
  };

  const flash = (msg) => {
    setNotice(msg);
    setTimeout(() => setNotice(""), 2200);
  };

  const progress =
    job?.status === "running" && job.total_steps ? Math.round((job.step / job.total_steps) * 100) : 0;

  return (
    <div className="app">
      <header className="top">
        <div className="brand">
          <span className="logo" aria-hidden>
            <svg viewBox="0 0 32 32" width="22" height="22">
              <path d="M6 24l6-9 5 6 4-5 5 8z" fill="currentColor" />
              <circle cx="22" cy="10" r="3" fill="currentColor" />
            </svg>
          </span>
          <div>
            <h1>Text to Image Studio</h1>
            <p>Stable Diffusion 1.5 · Diffusers · running locally</p>
          </div>
        </div>
        <StatusBadge health={health} offline={healthError} />
      </header>

      <main className="layout">
        <form className="panel controls" onSubmit={submit}>
          <div className="tabs" role="tablist">
            <button type="button" role="tab" aria-selected={mode === "txt2img"} className={mode === "txt2img" ? "on" : ""} onClick={() => setMode("txt2img")}>
              Text to image
            </button>
            <button type="button" role="tab" aria-selected={mode === "img2img"} className={mode === "img2img" ? "on" : ""} onClick={() => setMode("img2img")}>
              Image to image
            </button>
          </div>

          <label className="field">
            <span>Prompt</span>
            <textarea
              rows={4}
              value={form.prompt}
              maxLength={900}
              placeholder="Describe the image you want…"
              onChange={(e) => set({ prompt: e.target.value })}
              onKeyDown={(e) => {
                if ((e.ctrlKey || e.metaKey) && e.key === "Enter") submit(e);
              }}
            />
            <div className="examples">
              {EXAMPLES.map((ex) => (
                <button type="button" key={ex} className="chip" onClick={() => set({ prompt: ex })} title={ex}>
                  {ex.split(",")[0]}
                </button>
              ))}
            </div>
          </label>

          <div className="field">
            <span>Style</span>
            <div className="chips">
              {STYLES.map((s) => (
                <button type="button" key={s.label} className={"chip" + (style === s.label ? " on" : "")} onClick={() => setStyle(s.label)}>
                  {s.label}
                </button>
              ))}
            </div>
          </div>

          <label className="field">
            <span>Negative prompt</span>
            <input value={form.negative_prompt} onChange={(e) => set({ negative_prompt: e.target.value })} placeholder="What to avoid" />
          </label>

          {mode === "img2img" ? (
            <div className="field">
              <span>Input image</span>
              <label
                className="drop"
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  chooseFile(e.dataTransfer.files?.[0]);
                }}
              >
                <input type="file" accept="image/*" hidden onChange={(e) => chooseFile(e.target.files?.[0])} />
                {initPreview ? <img src={initPreview} alt="Input" /> : <em>Drop an image here or click to browse</em>}
              </label>
              <Slider label="Strength" hint="low keeps your image, high reimagines it" min={0.1} max={1} step={0.05} value={form.strength} onChange={(v) => set({ strength: v })} />
            </div>
          ) : (
            <div className="field">
              <span>Size</span>
              <div className="chips">
                {SIZES.map((s) => (
                  <button
                    type="button"
                    key={s.label}
                    className={"chip" + (form.width === s.w && form.height === s.h ? " on" : "")}
                    onClick={() => set({ width: s.w, height: s.h })}
                  >
                    {s.label} <small>{s.w}×{s.h}</small>
                  </button>
                ))}
              </div>
            </div>
          )}

          <div className="grid2">
            <Slider label="Steps" min={10} max={50} step={1} value={form.steps} onChange={(v) => set({ steps: v })} />
            <Slider label="Guidance" min={1} max={15} step={0.5} value={form.guidance} onChange={(v) => set({ guidance: v })} />
          </div>

          <div className="grid2">
            <label className="field">
              <span>Seed</span>
              <div className="seed">
                <input
                  type="number"
                  min="0"
                  max="4294967295"
                  placeholder="Random"
                  value={form.seed}
                  onChange={(e) => set({ seed: e.target.value })}
                />
                <button type="button" className="ghost" title="Random seed" onClick={() => set({ seed: "" })}>
                  Random
                </button>
              </div>
            </label>
            <label className="field">
              <span>Images</span>
              <div className="chips">
                {[1, 2, 3, 4].map((n) => (
                  <button
                    type="button"
                    key={n}
                    disabled={mode === "txt2img" && n > maxImages}
                    className={"chip" + (form.num_images === n ? " on" : "")}
                    onClick={() => set({ num_images: n })}
                  >
                    {n}
                  </button>
                ))}
              </div>
            </label>
          </div>

          {error && <div className="error" role="alert">{error}</div>}

          <div className="actions">
            {busy && job ? (
              <button type="button" className="danger" onClick={cancel}>
                {job.cancel_requested ? "Cancelling…" : "Cancel"}
              </button>
            ) : (
              <button type="submit" className="primary" disabled={busy || healthError}>
                {submitting ? "Sending…" : modelReady || !health ? "Generate" : "Generate (model still loading)"}
              </button>
            )}
            <small className="hint">Ctrl+Enter to generate</small>
          </div>
        </form>

        <section className="panel stage" aria-live="polite">
          <Stage job={job} progress={progress} health={health} busy={busy} form={form} onOpen={setLightbox} />
        </section>
      </main>

      <section className="gallery">
        <div className="gallery-head">
          <h2>Gallery</h2>
          <span>{gallery.length} saved</span>
        </div>
        {gallery.length === 0 ? (
          <p className="muted">Everything you generate is saved to <code>backend/outputs</code> and shows up here.</p>
        ) : (
          <div className="thumbs">
            {gallery.map((g) => (
              <button key={g.id} className="thumb" onClick={() => setLightbox(g)} title={g.prompt}>
                <img src={imageUrl(g.url)} alt={g.prompt} loading="lazy" />
              </button>
            ))}
          </div>
        )}
      </section>

      {lightbox && (
        <Lightbox
          img={lightbox}
          onClose={() => setLightbox(null)}
          onReuse={reuse}
          onDelete={remove}
          onCopy={() => flash("Prompt copied")}
          meta={gallery.find((g) => g.id === lightbox.id) || lightbox}
        />
      )}
      {notice && <div className="toast">{notice}</div>}
    </div>
  );
}

function StatusBadge({ health, offline }) {
  let tone = "wait";
  let text = "Connecting…";
  if (offline) {
    tone = "bad";
    text = "Backend offline";
  } else if (health?.status === "ready") {
    tone = "ok";
    text = health.mock ? "Mock mode (no GPU)" : `${health.gpu || health.device}${health.vram_gb ? ` · ${health.vram_gb} GB` : ""}`;
  } else if (health?.status === "loading") {
    text = "Loading model…";
  } else if (health?.status === "error") {
    tone = "bad";
    text = "Model failed to load";
  }
  return (
    <div className={`badge ${tone}`} title={health?.error || ""}>
      <i /> {text}
    </div>
  );
}

function Slider({ label, hint, min, max, step, value, onChange }) {
  return (
    <label className="field">
      <span>
        {label} <b>{value}</b>
      </span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
      {hint && <small className="muted">{hint}</small>}
    </label>
  );
}

function Stage({ job, progress, health, busy, form, onOpen }) {
  if (health?.status === "error") {
    return (
      <div className="empty">
        <h3>The model could not be loaded</h3>
        <p className="muted">{health.error}</p>
        <p className="muted">Check the backend terminal, your internet connection (first run downloads about 4 GB) and your GPU drivers.</p>
      </div>
    );
  }
  if (busy) {
    const queued = job?.status === "queued";
    const label = !job
      ? "Sending…"
      : queued
      ? job.queue_position ? `Waiting in queue (${job.queue_position} ahead)` : "Starting…"
      : `Step ${job.step} of ${job.total_steps}`;
    const count = job?.params?.num_images ?? form.num_images;
    return (
      <div className="busy">
        <div className={"skeletons n" + count}>
          {Array.from({ length: count }).map((_, i) => (
            <div key={i} className="skeleton" style={{ aspectRatio: `${job?.params?.width ?? form.width} / ${job?.params?.height ?? form.height}` }} />
          ))}
        </div>
        <div className="bar"><div style={{ width: `${progress}%` }} /></div>
        <p className="muted center">{label}</p>
      </div>
    );
  }
  if (job?.status === "done" && job.images.length) {
    return (
      <div>
        <div className={"results n" + job.images.length}>
          {job.images.map((img) => (
            <button key={img.id} className="result" onClick={() => onOpen({ ...img, ...job.params, prompt: job.params.prompt })}>
              <img src={imageUrl(img.url)} alt={job.params.prompt} />
              {img.nsfw_flagged && <span className="flag">Flagged by the safety checker</span>}
            </button>
          ))}
        </div>
        <p className="muted center">
          Done in {job.duration}s · seed {job.seed}
          {job.images.length > 1 ? ` (+${job.images.length - 1} for the rest)` : ""} · click an image to open it
        </p>
      </div>
    );
  }
  if (job?.status === "cancelled") {
    return <div className="empty"><h3>Cancelled</h3><p className="muted">Adjust the settings and generate again.</p></div>;
  }
  return (
    <div className="empty">
      <div className="empty-art" aria-hidden />
      <h3>Your images appear here</h3>
      <p className="muted">
        Write a prompt, pick a style and hit Generate.
        {health?.status === "loading" && " The model is still loading, the first start can take a minute or two."}
      </p>
    </div>
  );
}

function Lightbox({ img, meta, onClose, onReuse, onDelete, onCopy }) {
  useEffect(() => {
    const onKey = (e) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const src = imageUrl(img.url);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(meta.prompt);
      onCopy();
    } catch {
      /* clipboard blocked */
    }
  };
  return (
    <div className="lightbox" onClick={onClose} role="dialog" aria-modal="true">
      <div className="lb-card" onClick={(e) => e.stopPropagation()}>
        <img src={src} alt={meta.prompt} />
        <aside>
          <h3>Details</h3>
          <p className="prompt">{meta.prompt}</p>
          {meta.negative_prompt && <p className="muted">Avoid: {meta.negative_prompt}</p>}
          <dl>
            <dt>Size</dt><dd>{meta.width}×{meta.height}</dd>
            <dt>Seed</dt><dd>{img.seed ?? meta.seed}</dd>
            {meta.steps != null && (<><dt>Steps</dt><dd>{meta.steps}</dd></>)}
            {meta.guidance != null && (<><dt>Guidance</dt><dd>{meta.guidance}</dd></>)}
            {meta.strength != null && (<><dt>Strength</dt><dd>{meta.strength}</dd></>)}
          </dl>
          <div className="lb-actions">
            <a className="primary" href={src} download={`${img.id}.png`}>Download PNG</a>
            <button onClick={() => onReuse({ ...meta, seed: img.seed ?? meta.seed })}>Reuse settings</button>
            <button onClick={copy}>Copy prompt</button>
            <button className="danger-ghost" onClick={() => onDelete(img)}>Delete</button>
            <button className="ghost" onClick={onClose}>Close</button>
          </div>
        </aside>
      </div>
    </div>
  );
}
