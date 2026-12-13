"""Inline src/fluid.js, src/mfg.js, src/chladni.js, src/rd.js, src/midi.js, src/kick.js, src/main.js, src/midiui.js, src/vj.js, src/rec.js and src/lens.js into src/template.html -> index.html (one self-contained page)."""
from pathlib import Path
root = Path(__file__).resolve().parent
U = 'utf-8'
t = (root / 'src/template.html').read_text(encoding=U)
fl = (root / 'src/fluid.js').read_text(encoding=U).replace(
    "if (typeof module !== 'undefined') module.exports = { FFT, FFT2D, SpectralFluid };", "")
mf = (root / 'src/mfg.js').read_text(encoding=U).replace(
    "if (typeof module !== 'undefined') module.exports = { MFG, MFGRef, mfgDepths, mfgMob, mfgKhat, mfgLap, mfgSigK, mfgKeff, mfgPress, mfgStab };", "")
ch = (root / 'src/chladni.js').read_text(encoding=U).replace(
    "if (typeof module !== 'undefined') module.exports = { CLA, claShells, claMu, claCoef, claWeights, ClaPlate };", "")
rd = (root / 'src/rd.js').read_text(encoding=U).replace(
    "if (typeof module !== 'undefined') module.exports = { RD, RD_IDS, RDRef, rdLinear, BRU, BAR, CGL, BAR_FAIL, barFail, ksn };", "")
mi = (root / 'src/midi.js').read_text(encoding=U).replace(
    "if (typeof module !== 'undefined') module.exports = { midiParse, midiKey, midiZone, midiDev, midiKeyLabel, midiRel, midiWrap, midiClassify, midiDecode, midiPickup, MidiMap, MidiPerform, PERF, midiMirror };", "")
# main.js is one block (its names stay off window); midiui.js, vj.js, rec.js and lens.js go inside it, before the closing brace
main = (root / 'src/main.js').read_text(encoding=U).rstrip()
assert main.endswith('}'), 'src/main.js should end with the closing brace of its block'
main = main[:-1] + '\n' + '\n'.join((root / f'src/{n}.js').read_text(encoding=U) for n in ('midiui', 'vj', 'rec', 'lens', 'lab')) + '}\n'
kk = (root / 'src/kick.js').read_text(encoding=U).replace(
    "if (typeof module !== 'undefined') module.exports = { KICK, kickBiquad, KickDetector, KICK_WORKLET };", "")
music = (root / 'src/music.js').read_text(encoding=U)
t = t.replace('/*FLUID*/', fl + '\n' + mf + '\n' + ch + '\n' + rd + '\n' + mi + '\n' + kk + '\n' + music).replace('/*MAIN*/', main)
(root / 'index.html').write_text(t, encoding=U, newline='\n')
print(len(t), 'bytes -> index.html')
