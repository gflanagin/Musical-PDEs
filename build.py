"""Build index.html (one self-contained page) from src/template.html:
/*MAIN*/ <- esbuild bundle of src/main.ts (all of src/*.ts and docs/USER_GUIDE.md). Needs `npm install` once (esbuild)."""
import subprocess, sys
from pathlib import Path
root = Path(__file__).resolve().parent
U = 'utf-8'
t = (root / 'src/template.html').read_text(encoding=U)
esbuild = root / 'node_modules/esbuild/bin/esbuild'
if not esbuild.exists():
    sys.exit('esbuild not found: run `npm install` in the repository root first')
r = subprocess.run(['node', str(esbuild), str(root / 'src/main.ts'), '--bundle', '--format=iife', '--target=es2022',
                    '--charset=utf8', '--loader:.md=text', '--loader:.webp=dataurl', '--loader:.webm=dataurl', '--legal-comments=none', '--log-level=warning'],
                   capture_output=True, cwd=root)
if r.returncode:
    sys.exit(r.stderr.decode(U, 'replace'))
main = r.stdout.decode(U).replace('</script', '<\\/script')
t = t.replace('/*MAIN*/', main)
(root / 'index.html').write_text(t, encoding=U, newline='\n')
print(len(t), 'bytes -> index.html')
