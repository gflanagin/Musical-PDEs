import './lens.ts';   // load order: the previous module first (see src/main.ts)
import { $, clamp } from './config.ts';
import { canvas } from './gpu.ts';
import { renderState } from './state.ts';
import { lens } from './lens.ts';

// Dragging on the picture of a 3D surface moves its camera. It moves the Geometry sliders, so a drag is saved, recorded
// (Studio's Arm) and modulated like any other slider move. The surface follows the hand:
//   exterior  sideways: Path offset (the shape turns), up and down: Orbit tilt, wheel: Distance
//   interior  Look sideways / Look up, wheel: Field of view. Where the view turns with the surface, this starts free look,
//             which stops that. A double click goes back to where the camera faced before.
//   both      Shift + up and down: Displacement. The arrow keys do what a drag does, but push the camera, not the surface.
const DEG = 180 / Math.PI;
let last: { id: number, x: number, y: number } | null = null;
const at: Record<string, number> = {};   // unrounded values during a drag: the sliders snap to their steps

function move(id: string, d: number, wrap = false) {
  const el = $(id), min = +el.min, max = +el.max;
  let v = (Math.abs(at[id] - +el.value) <= +el.step ? at[id] : +el.value) + d;
  if (wrap) { if (v > max) v -= 360; else if (v < min) v += 360; }
  at[id] = clamp(v, min, max);
  const before = el.value;
  el.value = String(at[id]);
  if (el.value !== before) el.dispatchEvent(new Event('input', { bubbles: true }));
}
function put(id: string, v: string) {
  const el = $(id);
  if (el.value !== v) { el.value = v; el.dispatchEvent(new Event(el.tagName === 'SELECT' ? 'change' : 'input', { bubbles: true })); }
}
let home = '0';   // the Facing choice before free look
const release = () => { for (const id in at) delete at[id]; };
// The camera, or null when there is nothing to drag.
const camera = () => (renderState.on ? null : lens.camera());
// The picture's height on the page (it can be letterboxed)
const height = () => Math.max(1, Math.min(canvas.clientHeight, canvas.clientWidth * canvas.height / canvas.width));

function drag(dx: number, dy: number, displace: boolean) {
  const c = camera(); if (!c) return;
  const h = height();
  if (displace) { move('geoDisplace', -dy / h); return; }
  // undo the camera's roll, so that the drag follows the surface (y up)
  const cos = Math.cos(c.roll), sin = Math.sin(c.roll), x = cos * dx - sin * dy, y = -sin * dx - cos * dy;
  if (c.exterior) {
    const turn = 180 / Math.max(1, Math.min(h, canvas.clientWidth));   // half a turn across the short edge
    move('geoTravel', (c.shape === 1 ? x : -x) * turn, true);
    move('geoTilt', (c.shape === 5 ? -y : y) * turn);
  } else {
    const free = lens.takeOver();
    if (free) {
      home = $('geoAim').value;
      put('geoAim', '2'); put('geoLookX', String(free.x)); put('geoLookY', String(free.y));
      at.geoLookX = free.x; at.geoLookY = free.y;
      free.start();
    }
    const turn = 2 * Math.tan(c.fov / 2) / h * DEG;
    move('geoLookX', -x * turn / Math.max(0.3, Math.cos(c.pitch)), true);   // sideways turns look slower towards the poles
    move('geoLookY', -y * turn);
  }
}

canvas.addEventListener('pointerdown', (e: PointerEvent) => {
  if (e.button !== 0 || last || !camera()) return;
  last = { id: e.pointerId, x: e.clientX, y: e.clientY };
  release();
  canvas.setPointerCapture(e.pointerId);
  canvas.classList.add('dragging');
});
canvas.addEventListener('pointermove', (e: PointerEvent) => {
  if (last?.id !== e.pointerId) return;
  drag(e.clientX - last.x, e.clientY - last.y, e.shiftKey);
  last.x = e.clientX; last.y = e.clientY;
});
canvas.addEventListener('lostpointercapture', (e: PointerEvent) => {
  if (last?.id !== e.pointerId) return;
  last = null; release();
  canvas.classList.remove('dragging');
});
canvas.addEventListener('dblclick', () => {
  const c = camera(); if (!c || c.exterior) return;
  if ($('geoAim').value === '2') put('geoAim', home);
  put('geoLookX', '0'); put('geoLookY', '0');
  release();
});
canvas.addEventListener('wheel', (e: WheelEvent) => {
  const c = camera(); if (!c || e.ctrlKey) return;
  e.preventDefault();
  const pixels = clamp(e.deltaY * (e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 400 : 1), -200, 200);
  if (c.exterior) move('geoDistance', +$('geoDistance').value * (Math.exp(pixels * 0.0008) - 1));
  else move('geoFov', pixels * 0.05);
}, { passive: false });

// Arrow keys: held keys move steadily, 0.6 picture heights of dragging a second.
const ARROWS: Record<string, number[]> = { ArrowLeft: [1, 0], ArrowRight: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] };
const held = new Set<string>();
let shift = false, frame = 0, then = 0;
function push(seconds: number) {
  const d = 0.6 * height() * seconds;
  let x = 0, y = 0;
  for (const k of held) { x += ARROWS[k][0]; y += ARROWS[k][1]; }
  if (shift) y = -y;   // up is more displacement
  if (x || y) drag(x * d, y * d, shift);
}
function glide(now: number) {
  frame = 0;
  if (!held.size) return;
  push(Math.min(0.05, Math.max(0, now - then) / 1000)); then = now;
  frame = requestAnimationFrame(glide);
}
addEventListener('keydown', (e: KeyboardEvent) => {
  shift = e.shiftKey;
  if (!(e.key in ARROWS) || e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey || !camera()) return;
  // Sliders, menus, text and Studio's handles keep their arrow keys.
  const t = e.target as HTMLElement;
  if (t !== document.body && !(t.tagName === 'BUTTON' && !t.closest('#info, dialog, [popover], [role=toolbar], [role=tablist]'))) return;
  e.preventDefault();
  if (e.repeat && held.has(e.key)) return;
  held.add(e.key);
  push(0.03);   // a short tap moves too
  if (!frame) { then = performance.now(); frame = requestAnimationFrame(glide); }
});
addEventListener('keyup', (e: KeyboardEvent) => { shift = e.shiftKey; held.delete(e.key); });
addEventListener('blur', () => held.clear());
