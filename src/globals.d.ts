// Page globals set outside the modules: window.track (the visit counter in src/template.html), window.__viz
// (src/boot.ts: the test and console handle) and Safari's prefixed AudioContext.
declare module '*.md' { const text: string; export default text; }   // bundled as text (build.py)
interface Window { __viz: any; track: any; webkitAudioContext: any; }
