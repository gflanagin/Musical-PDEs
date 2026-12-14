// Page globals set outside the modules: window.track (the visit counter in src/template.html), window.__viz
// (src/boot.ts: the test and console handle) and Safari's prefixed AudioContext.
interface Window { __viz: any; track: any; webkitAudioContext: any; }
