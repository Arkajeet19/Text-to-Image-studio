// Thin client for the FastAPI backend. Same-origin by default (Vite proxies /api in dev).
const BASE = import.meta.env.VITE_API_URL || "";

async function request(path, options) {
  let res;
  try {
    res = await fetch(BASE + path, options);
  } catch {
    throw new Error("Cannot reach the server. Is the backend running on port 8000?");
  }
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      /* non-JSON error body */
    }
    throw new Error(detail);
  }
  return res.json();
}

export const imageUrl = (url) => BASE + url;

export const getHealth = () => request("/api/health");

export const startGenerate = (params) =>
  request("/api/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });

export const startImg2Img = (file, params) => {
  const form = new FormData();
  form.append("image", file);
  form.append("prompt", params.prompt);
  form.append("negative_prompt", params.negative_prompt || "");
  form.append("steps", params.steps);
  form.append("guidance", params.guidance);
  form.append("strength", params.strength);
  form.append("num_images", params.num_images);
  if (params.seed !== null && params.seed !== "") form.append("seed", params.seed);
  return request("/api/img2img", { method: "POST", body: form });
};

export const getJob = (id) => request(`/api/jobs/${id}`);
export const cancelJob = (id) => request(`/api/jobs/${id}/cancel`, { method: "POST" });
export const getGallery = () => request("/api/gallery?limit=80");
export const deleteImage = (id) => request(`/api/gallery/${id}`, { method: "DELETE" });
