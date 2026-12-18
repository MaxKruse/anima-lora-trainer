/** Format a validation subset folder relative to the dataset root. */
export function validationFolderLabel(folder: string): string {
  const clean = folder.trim().replace(/\\/g, "/").replace(/^\/+|\/+$/g, "");
  if (!clean || clean === "." || clean === "img") return "img/";
  const relative = clean.startsWith("img/") ? clean.slice(4) : clean;
  return `img/${relative.replace(/^\/+|\/+$/g, "")}/`;
}
