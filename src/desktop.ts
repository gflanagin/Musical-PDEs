// ---------------------------------------------------------------------------
// Desktop app bridge. The same page runs in a browser and inside the desktop app (Tauri, src-tauri/); this module
// is the only place that tells them apart. In a browser every function does what the page always did.
// Self-contained (no DOM state or app modules), so any module can import it.
// ---------------------------------------------------------------------------
const T: any = (globalThis as any).__TAURI_INTERNALS__;
export const isDesktop = !!T;

// Save a file the user asked for (a recording, an export). Browser: a download. Desktop: the native Save dialog,
// starting in Downloads with `name` suggested; the bytes go to the host as raw IPC (no JSON for big videos).
// Resolves to the saved path (desktop), '' (browser: the download started) or null (the user cancelled).
export async function saveBlob(blob: Blob, name: string): Promise<string | null> {
  if (!isDesktop) {
    const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 60000);
    return '';
  }
  const bytes = new Uint8Array(await blob.arrayBuffer());
  return T.invoke('save_file', bytes, { headers: { 'x-name': encodeURIComponent(name) } });
}

// Desktop only: put the window in or out of fullscreen (on omitted: just ask) and resolve to the state now.
export function fullscreen(on?: boolean): Promise<boolean> {
  return T.invoke('fullscreen', on === undefined ? {} : { on });
}
