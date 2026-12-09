"""Inline src/fluid.js, src/mfg.js and src/main.js into src/template.html -> index.html (one self-contained page)."""
from pathlib import Path
root = Path(__file__).resolve().parent
U = 'utf-8'
t = (root / 'src/template.html').read_text(encoding=U)
fl = (root / 'src/fluid.js').read_text(encoding=U).replace(
    "if (typeof module !== 'undefined') module.exports = { FFT, FFT2D, SpectralFluid };", "")
mf = (root / 'src/mfg.js').read_text(encoding=U).replace(
    "if (typeof module !== 'undefined') module.exports = { MFG, MFGRef, mfgDepths, mfgMob, mfgKhat, mfgLap, mfgSigK, mfgKeff, mfgPress, mfgStab };", "")
t = t.replace('/*FLUID*/', fl + '\n' + mf).replace('/*MAIN*/', (root / 'src/main.js').read_text(encoding=U))
(root / 'index.html').write_text(t, encoding=U, newline='\n')
print(len(t), 'bytes -> index.html')
