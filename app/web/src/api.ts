export interface Lora {
  name: string;
  file: string;
  is_checkpoint: boolean;
  size_mb: number;
  modified: number;
}

export interface Dataset {
  name: string;
  path: string;
  images: number;
  captions: number;
  tags: number;
  validated: boolean;
  validation: unknown;
  training_type: string | null;
  loras: Lora[];
  chart: string | null;
  has_downloads: boolean;
}

// Same-origin in production (backend serves dist/); the Vite dev server
// proxies /api to the backend, so no base prefix is needed in either mode.
async function get<T>(path: string): Promise<T> {
  const res = await fetch(`/api${path}`);
  if (!res.ok) throw new Error(`GET ${path} -> ${res.status} ${await res.text()}`);
  return res.json() as Promise<T>;
}

async function post<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`/api${path}`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`POST ${path} -> ${res.status} ${await res.text()}`);
  return res.json() as Promise<T>;
}

export const api = {
  datasets: () => get<Dataset[]>("/datasets"),
  dataset: (name: string) => get<Dataset>(`/datasets/${encodeURIComponent(name)}`),
  post,
};
