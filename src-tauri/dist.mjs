// Build the page (build.py) and copy it into src-tauri/dist, the desktop app's frontend. Run from the repo root
// (the Tauri CLI does, as its before-build command).
import { execFileSync } from 'node:child_process';
import { copyFileSync, mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
const root = join(dirname(fileURLToPath(import.meta.url)), '..');
let built = false;
for (const py of ['python', 'python3', 'py']) {
  try { execFileSync(py, ['build.py'], { cwd: root, stdio: 'inherit' }); built = true; break; } catch (e) { if (e.code !== 'ENOENT') throw e; }
}
if (!built) throw new Error('Python not found: build.py needs python (or python3 / py) on PATH');
mkdirSync(join(root, 'src-tauri/dist'), { recursive: true });
copyFileSync(join(root, 'index.html'), join(root, 'src-tauri/dist/index.html'));
console.log('index.html -> src-tauri/dist/');
