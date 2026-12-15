// ---------------------------------------------------------------------------
// MP4 muxer for the HD render (src/render.ts): one H.264 video track and an optional AAC audio track, from the
// chunks WebCodecs encoders produce. Self-contained (no DOM, no app modules), so Node tests load it.
//
// Layout: ftyp, mdat, moov. The samples are written to `sink` as they arrive (one chunk per sample), so a long
// render never has to sit in memory as one buffer; moov (the sample tables) comes last. The mdat header has a
// 64-bit size, only known at the end: finish() returns the patched header (ftyp + mdat header, the first
// `headerSize` bytes of the file) for the caller to write back at position 0, and moov to append.
// ---------------------------------------------------------------------------

export type Mp4Video = { width: number, height: number, fps: number, avcC: Uint8Array };
export type Mp4Audio = { sampleRate: number, channels: number, asc?: Uint8Array | null, bitrate?: number };
type Track = { sizes: number[], offsets: number[], dts: number[], pts: number[], sync: number[], timescale: number };

// ---- byte building ----
const enc = new TextEncoder();
class Bytes {
  declare a: number[];
  constructor() { this.a = []; }
  u8(x: number) { this.a.push(x & 255); return this; }
  u16(x: number) { return this.u8(x >>> 8).u8(x); }
  u24(x: number) { return this.u8(x >>> 16).u16(x & 0xffff); }
  u32(x: number) { return this.u16(Math.floor(x / 65536) & 0xffff).u16(x & 0xffff); }
  i32(x: number) { return this.u32(x < 0 ? x + 4294967296 : x); }
  u64(x: number) { return this.u32(Math.floor(x / 4294967296)).u32(x % 4294967296); }
  str(s: string) { for (const c of enc.encode(s)) this.u8(c); return this; }
  bytes(b: ArrayLike<number>) { for (let i = 0; i < b.length; i++) this.u8(b[i]); return this; }
  zeros(n: number) { for (let i = 0; i < n; i++) this.u8(0); return this; }
  out() { return Uint8Array.from(this.a); }
}
function box(type: string, ...parts: Uint8Array[]) {
  const n = 8 + parts.reduce((s, p) => s + p.length, 0), out = new Uint8Array(n);
  new DataView(out.buffer).setUint32(0, n);
  out.set(enc.encode(type), 4);
  let o = 8;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}
const full = (type: string, version: number, flags: number, body: Bytes | Uint8Array, ...more: Uint8Array[]) =>
  box(type, new Bytes().u8(version).u24(flags).out(), body instanceof Bytes ? body.out() : body, ...more);
const MATRIX = [0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000];
const matrix = (b: Bytes) => { for (const m of MATRIX) b.u32(m); return b; };

// ---- descriptors (esds) ----
function desc(tag: number, body: Uint8Array) {
  const b = new Bytes().u8(tag), n = body.length;
  if (n < 128) b.u8(n); else b.u8(0x80 | (n >>> 21)).u8(0x80 | ((n >>> 14) & 127)).u8(0x80 | ((n >>> 7) & 127)).u8(n & 127);
  return b.bytes(body).out();
}
const RATES = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];
// AAC-LC AudioSpecificConfig, for encoders that give no description
export function aacConfig(sampleRate: number, channels: number) {
  const fi = RATES.indexOf(sampleRate);
  if (fi < 0) throw Error('AAC: unsupported sample rate ' + sampleRate);
  const v = (2 << 11) | (fi << 7) | (channels << 3);
  return Uint8Array.of(v >>> 8, v & 255);
}

// run-length (count, delta) pairs of a sequence of sample durations
function runs(d: number[]) {
  const r: [number, number][] = [];
  for (const x of d) { const last = r[r.length - 1]; if (last && last[1] === x) last[0]++; else r.push([1, x]); }
  return r;
}

export class Mp4Muxer {
  declare video: Mp4Video; declare audio: Mp4Audio | null; declare sink: (b: Uint8Array) => unknown;
  declare v: Track; declare s: Track | null; declare pos: number; declare headerSize: number; declare done: boolean;

  constructor(o: { video: Mp4Video, audio?: Mp4Audio | null, sink: (b: Uint8Array) => unknown }) {
    this.video = o.video; this.audio = o.audio || null; this.sink = o.sink; this.done = false;
    if (!(o.video.width > 0 && o.video.height > 0 && o.video.fps > 0)) throw Error('Mp4Muxer: video size and fps');
    if (!o.video.avcC?.length) throw Error('Mp4Muxer: avcC (the encoder\'s decoderConfig.description) is required');
    // video timescale: 1000 ticks per frame keeps integer deltas at any fps that divides into microseconds
    this.v = { sizes: [], offsets: [], dts: [], pts: [], sync: [], timescale: Math.round(o.video.fps * 1000) };
    this.s = this.audio ? { sizes: [], offsets: [], dts: [], pts: [], sync: [], timescale: this.audio.sampleRate } : null;
    const header = this.header(0);
    this.headerSize = header.length; this.pos = header.length;
    this.sink(header);
  }
  // ftyp + mdat header with a 64-bit size (mdatBytes: the samples' total)
  header(mdatBytes: number) {
    const ftyp = box('ftyp', new Bytes().str('isom').u32(0x200).str('isomiso2avc1mp41').out());
    const mdat = new Bytes().u32(1).str('mdat').u64(16 + mdatBytes).out();
    const out = new Uint8Array(ftyp.length + mdat.length); out.set(ftyp); out.set(mdat, ftyp.length);
    return out;
  }
  private add(t: Track, data: Uint8Array, pts: number, dts: number, key: boolean) {
    if (this.done) throw Error('Mp4Muxer: finished');
    t.sizes.push(data.length); t.offsets.push(this.pos); t.pts.push(pts); t.dts.push(dts);
    if (key) t.sync.push(t.sizes.length);
    this.pos += data.length;
    return this.sink(data);
  }
  // one encoded video frame; ptsUs: its presentation time in µs (frames arrive in decode order)
  addVideo(data: Uint8Array, ptsUs: number, key: boolean) {
    const t = this.v, tick = Math.round(ptsUs * t.timescale / 1e6), frame = Math.round(t.timescale / this.video.fps);
    return this.add(t, data, tick, t.sizes.length * frame, key);
  }
  // one encoded AAC frame; ptsUs: its time in µs
  addAudio(data: Uint8Array, ptsUs: number) {
    const t = this.s; if (!t) throw Error('Mp4Muxer: no audio track');
    const tick = Math.round(ptsUs * t.timescale / 1e6);
    return this.add(t, data, tick, tick, true);
  }
  get mdatBytes() { return this.pos - this.headerSize; }

  // the sample tables; returns { header, moov }: write header at position 0 (same length as the first sink call)
  // and append moov
  finish() {
    if (this.done) throw Error('Mp4Muxer: finished twice');
    this.done = true;
    const V = this.video, v = this.v, n = v.sizes.length;
    if (!n) throw Error('Mp4Muxer: no video frames');
    const frame = Math.round(v.timescale / V.fps);
    // durations: dts steps, the last sample one frame
    const vDur = n * frame, vd = Array.from({ length: n }, () => frame);
    const ctts = v.pts.map((p, i) => p - v.dts[i]);
    const hasCtts = ctts.some((c) => c !== 0);
    const big = this.pos > 0xffffffff;
    const stco = (t: Track) => big ? full('co64', 0, 0, (() => { const b = new Bytes().u32(t.offsets.length); for (const o of t.offsets) b.u64(o); return b; })())
      : full('stco', 0, 0, (() => { const b = new Bytes().u32(t.offsets.length); for (const o of t.offsets) b.u32(o); return b; })());
    const stsz = (t: Track) => full('stsz', 0, 0, (() => { const b = new Bytes().u32(0).u32(t.sizes.length); for (const s of t.sizes) b.u32(s); return b; })());
    const stts = (d: number[]) => full('stts', 0, 0, (() => { const r = runs(d), b = new Bytes().u32(r.length); for (const [c, x] of r) b.u32(c).u32(x); return b; })());
    const stsc = full('stsc', 0, 0, new Bytes().u32(1).u32(1).u32(1).u32(1));
    const dinf = box('dinf', full('dref', 0, 0, new Bytes().u32(1), full('url ', 0, 1, new Uint8Array(0))));
    const MS = 1000, msOf = (ticks: number, ts: number) => Math.round(ticks * MS / ts);
    const tkhd = (id: number, dur: number, audio: boolean, w = 0, h = 0) => full('tkhd', 0, 3,
      matrix(new Bytes().u32(0).u32(0).u32(id).u32(0).u32(dur).zeros(8).u16(0).u16(audio ? 1 : 0).u16(audio ? 0x100 : 0).u16(0))
        .u32(w * 65536).u32(h * 65536));
    const mdhd = (ts: number, dur: number) => full('mdhd', 0, 0, new Bytes().u32(0).u32(0).u32(ts).u32(dur).u16(0x55c4).u16(0));
    const hdlr = (type: string, name: string) => full('hdlr', 0, 0, new Bytes().u32(0).str(type).zeros(12).str(name).u8(0));

    // video track
    const avc1 = box('avc1', new Bytes().zeros(6).u16(1).zeros(16).u16(V.width).u16(V.height).u32(0x480000).u32(0x480000).u32(0).u16(1)
      .zeros(32).u16(0x18).u16(0xffff).out(), box('avcC', V.avcC));
    const vstbl = box('stbl', full('stsd', 0, 0, new Bytes().u32(1), avc1), stts(vd),
      ...(hasCtts ? [full('ctts', 1, 0, (() => { const r = runs(ctts), b = new Bytes().u32(r.length); for (const [c, x] of r) b.u32(c).i32(x); return b; })())] : []),
      ...(v.sync.length < n ? [full('stss', 0, 0, (() => { const b = new Bytes().u32(v.sync.length); for (const s of v.sync) b.u32(s); return b; })())] : []),
      stsc, stsz(v), stco(v));
    const vtrak = box('trak', tkhd(1, msOf(vDur, v.timescale), false, V.width, V.height),
      box('mdia', mdhd(v.timescale, vDur), hdlr('vide', 'VideoHandler'),
        box('minf', full('vmhd', 0, 1, new Bytes().u16(0).u16(0).u16(0).u16(0)), dinf, vstbl)));
    let movieMs = msOf(vDur, v.timescale), traks = [vtrak];

    // audio track
    const A = this.audio, s = this.s;
    if (A && s && s.sizes.length) {
      const m = s.sizes.length, ad: number[] = [];
      for (let i = 0; i < m; i++) ad.push(i + 1 < m ? Math.max(1, s.dts[i + 1] - s.dts[i]) : 1024);
      const aDur = ad.reduce((x, y) => x + y, 0);
      const asc = A.asc?.length ? A.asc : aacConfig(A.sampleRate, A.channels), br = A.bitrate || 256000;
      const dcd = desc(4, new Bytes().u8(0x40).u8(0x15).u24(0).u32(br).u32(br).bytes(desc(5, asc)).out());
      const es = desc(3, new Bytes().u16(1).u8(0).bytes(dcd).bytes(desc(6, Uint8Array.of(2))).out());
      const mp4a = box('mp4a', new Bytes().zeros(6).u16(1).zeros(8).u16(A.channels).u16(16).u16(0).u16(0).u32(A.sampleRate * 65536).out(),
        full('esds', 0, 0, es));
      const astbl = box('stbl', full('stsd', 0, 0, new Bytes().u32(1), mp4a), stts(ad), stsc, stsz(s), stco(s));
      traks.push(box('trak', tkhd(2, msOf(aDur, s.timescale), true),
        box('mdia', mdhd(s.timescale, aDur), hdlr('soun', 'SoundHandler'),
          box('minf', full('smhd', 0, 0, new Bytes().u16(0).u16(0)), dinf, astbl))));
      movieMs = Math.max(movieMs, msOf(aDur, s.timescale));
    }
    const mvhd = full('mvhd', 0, 0, matrix(new Bytes().u32(0).u32(0).u32(MS).u32(movieMs).u32(0x10000).u16(0x100).zeros(10))
      .zeros(24).u32(traks.length + 1));
    return { header: this.header(this.mdatBytes), moov: box('moov', mvhd, ...traks) };
  }
}
