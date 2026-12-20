export interface KeyValueStorage {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

function defaultStorage(): KeyValueStorage | null {
  return typeof localStorage === "undefined" ? null : localStorage;
}

/** Read a JSON draft; corrupt or missing values fall back safely. */
export function loadStored<T>(
  key: string,
  fallback: T,
  storage: KeyValueStorage | null = defaultStorage(),
): T {
  if (!storage) return fallback;
  try {
    const raw = storage.getItem(key);
    return raw === null ? fallback : (JSON.parse(raw) as T);
  } catch {
    return fallback;
  }
}

export function saveStored(
  key: string,
  value: unknown,
  storage: KeyValueStorage | null = defaultStorage(),
): void {
  if (!storage) return;
  try {
    storage.setItem(key, JSON.stringify(value));
  } catch {
    // Storage full or unavailable (private mode): drafts are best-effort.
  }
}
