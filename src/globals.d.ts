// Page globals set outside the modules: window.track (the visit counter in src/template.html), window.__viz
// (src/boot.ts: the test and console handle) and Safari's prefixed AudioContext.
declare module '*.md' { const text: string; export default text; }   // bundled as text (build.py)
declare module '*.webp' { const url: string; export default url; }   // bundled as data URLs
declare module '*.webm' { const url: string; export default url; }
interface Window { __viz: any; track: any; webkitAudioContext: any; }
