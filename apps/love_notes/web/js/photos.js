// Photos: the author's pipeline (decode, read EXIF, resize, encrypt, upload) and
// the lazy decrypt-to-blob-URL cache both the reader and the builder display from.

import * as api from './api.js';
import { open, randomId, seal } from './crypto.js';

export const MAX_EDGE = 1600;
export const MAX_ENVELOPE = 3 * 1024 * 1024;
const ENVELOPE_OVERHEAD = 3 + 12 + 16;

export class PhotoError extends Error {
  constructor(code, message) {
    super(message);
    this.code = code;
  }
}

// ---- EXIF (JPEG only): capture date and GPS, read before the metadata is discarded ----

export function readExif(buffer) {
  const out = { date: null, lat: null, lng: null };
  try {
    const v = new DataView(buffer);
    if (v.byteLength < 4 || v.getUint16(0) !== 0xffd8) return out;
    let at = 2;
    while (at + 4 <= v.byteLength) {
      const marker = v.getUint16(at);
      if ((marker & 0xff00) !== 0xff00 || marker === 0xffda) break;
      const size = v.getUint16(at + 2);
      if (marker === 0xffe1 && v.getUint32(at + 4) === 0x45786966 && v.getUint16(at + 8) === 0) {
        parseTiff(v, at + 10, Math.min(v.byteLength, at + 2 + size), out);
        break;
      }
      at += 2 + size;
    }
  } catch {
    /* malformed metadata is simply ignored */
  }
  return out;
}

function parseTiff(v, base, end, out) {
  const little = v.getUint16(base) === 0x4949;
  const u16 = (o) => v.getUint16(o, little);
  const u32 = (o) => v.getUint32(o, little);
  if (u16(base + 2) !== 42) return;

  const readIfd = (offset) => {
    const tags = new Map();
    const start = base + offset;
    if (start + 2 > end) return tags;
    const n = u16(start);
    for (let i = 0; i < n; i++) {
      const e = start + 2 + i * 12;
      if (e + 12 > end) break;
      tags.set(u16(e), { type: u16(e + 2), count: u32(e + 4), valueAt: e + 8 });
    }
    return tags;
  };
  const dataAt = (tag, bytesPer) => (tag.count * bytesPer <= 4 ? tag.valueAt : base + u32(tag.valueAt));
  const ascii = (tag) => {
    if (!tag || tag.type !== 2) return '';
    const at = dataAt(tag, 1);
    let s = '';
    for (let i = 0; i < tag.count && at + i < end; i++) {
      const c = v.getUint8(at + i);
      if (c === 0) break;
      s += String.fromCharCode(c);
    }
    return s;
  };
  const rationals = (tag) => {
    if (!tag || tag.type !== 5) return [];
    const at = dataAt(tag, 8);
    const vals = [];
    for (let i = 0; i < tag.count && at + i * 8 + 8 <= end; i++) {
      const den = u32(at + i * 8 + 4);
      vals.push(den ? u32(at + i * 8) / den : 0);
    }
    return vals;
  };

  const ifd0 = readIfd(u32(base + 4));
  let stamp = '';
  if (ifd0.has(0x8769)) {
    const exif = readIfd(u32(ifd0.get(0x8769).valueAt));
    stamp = ascii(exif.get(0x9003)) || ascii(exif.get(0x9004));
  }
  stamp = stamp || ascii(ifd0.get(0x0132));
  const m = /^(\d{4}):(\d{2}):(\d{2})/.exec(stamp);
  if (m && +m[1] > 1900) out.date = { year: +m[1], month: +m[2], day: +m[3] };

  if (ifd0.has(0x8825)) {
    const gps = readIfd(u32(ifd0.get(0x8825).valueAt));
    const deg = (vals) => (vals.length === 3 ? vals[0] + vals[1] / 60 + vals[2] / 3600 : null);
    const lat = deg(rationals(gps.get(2)));
    const lng = deg(rationals(gps.get(4)));
    if (lat !== null && lng !== null && (lat !== 0 || lng !== 0) && lat <= 90 && lng <= 180) {
      out.lat = +(ascii(gps.get(1)) === 'S' ? -lat : lat).toFixed(5);
      out.lng = +(ascii(gps.get(3)) === 'W' ? -lng : lng).toFixed(5);
    }
  }
}

// ---- author side -----------------------------------------------------------

async function canvasBlob(canvas, quality) {
  const raw = await new Promise((resolve, reject) => {
    canvas.toBlob((b) => (b ? resolve(b) : reject(new PhotoError('encode', 'Could not encode photo.'))), 'image/jpeg', quality);
  });
  return new Blob([stripJpegMetadata(new Uint8Array(await raw.arrayBuffer()))], { type: 'image/jpeg' });
}

// Re-encoding through a canvas drops the original metadata, but some encoders
// (Safari's) write a small EXIF block of their own. Remove every metadata segment
// from the JPEG header so the stored image carries none: keep only JFIF (APP0),
// a colour profile (APP2 "ICC_PROFILE") and Adobe's colour-transform flag (APP14),
// which affect how the pixels decode.
export function stripJpegMetadata(bytes) {
  if (bytes.length < 4 || bytes[0] !== 0xff || bytes[1] !== 0xd8) return bytes;
  const keep = [bytes.subarray(0, 2)];
  let at = 2;
  while (at + 4 <= bytes.length && bytes[at] === 0xff) {
    const marker = bytes[at + 1];
    if (marker === 0xda || marker === 0xd9) break; // start of scan: the rest is image data
    const len = (bytes[at + 2] << 8) | bytes[at + 3];
    if (len < 2 || at + 2 + len > bytes.length) return bytes; // not a header we understand
    const seg = bytes.subarray(at, at + 2 + len);
    const isApp = marker >= 0xe0 && marker <= 0xef;
    const tag = String.fromCharCode(...seg.subarray(4, 15));
    const drop = marker === 0xfe || (isApp && !(marker === 0xe0 || marker === 0xee || (marker === 0xe2 && tag.startsWith('ICC_PROFILE'))));
    if (!drop) keep.push(seg);
    at += 2 + len;
  }
  keep.push(bytes.subarray(at));
  const out = new Uint8Array(keep.reduce((n, k) => n + k.length, 0));
  let o = 0;
  for (const k of keep) { out.set(k, o); o += k.length; }
  return out;
}

// Decode, read EXIF, resize to MAX_EDGE on the long side, re-encode as JPEG.
// The returned image carries no metadata; `exif` is for prefilling the (encrypted) caption fields.
export async function preparePhoto(file) {
  const exif = readExif(await file.arrayBuffer());
  let bitmap;
  try {
    bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
  } catch {
    throw new PhotoError('decode', 'Convert this photo to JPEG and try again.');
  }
  const scale = Math.min(1, MAX_EDGE / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(bitmap.width * scale));
  canvas.height = Math.max(1, Math.round(bitmap.height * scale));
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#fff'; // JPEG has no alpha
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  if (bitmap.close) bitmap.close();
  // JPEG rather than WebP: Safari's canvas WebP encoding is inconsistent.
  let blob = await canvasBlob(canvas, 0.85);
  for (const q of [0.7, 0.5]) {
    if (blob.size + ENVELOPE_OVERHEAD <= MAX_ENVELOPE) break;
    blob = await canvasBlob(canvas, q);
  }
  if (blob.size + ENVELOPE_OVERHEAD > MAX_ENVELOPE) {
    throw new PhotoError('too-large', 'This photo is too large even after resizing.');
  }
  return { blob, width: canvas.width, height: canvas.height, exif };
}

function postForm(url, fields, bytes, onProgress) {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    for (const [k, val] of Object.entries(fields)) form.append(k, val);
    form.append('file', new Blob([bytes], { type: 'application/octet-stream' })); // must be last
    const xhr = new XMLHttpRequest();
    xhr.open('POST', url);
    xhr.upload.onprogress = (e) => {
      if (onProgress && e.lengthComputable) onProgress(e.loaded / e.total);
    };
    xhr.onload = () => (xhr.status >= 200 && xhr.status < 300 ? resolve() : reject(new PhotoError('upload', 'Upload was rejected (' + xhr.status + ').')));
    xhr.onerror = () => reject(new PhotoError('network', 'Upload failed. Check your connection.'));
    xhr.send(form);
  });
}

// Encrypt and upload one prepared photo. Returns its new id (ids are never reused).
// `request(photoId, size)` asks the API for the upload form; `release(photoId)` gives
// quota back after a failure. The defaults are the author's routes.
export async function uploadPhoto(keys, blob, {
  onProgress, attempts = 3,
  request = (id, size) => api.requestPhotoUpload(keys, id, size),
  release = (id) => api.deletePhoto(keys, id),
} = {}) {
  const photoId = randomId(16);
  const envelope = await seal(keys.key, 'p/' + photoId, new Uint8Array(await blob.arrayBuffer()));
  let lastError;
  for (let i = 0; i < attempts; i++) {
    try {
      // Asking again for the same id and size does not spend more quota.
      const { url, fields } = await request(photoId, envelope.length);
      await postForm(url, fields, envelope, onProgress);
      return photoId;
    } catch (err) {
      lastError = err;
      const retryable = err.code === 'network' || err.code === 'upload' || err.status === 0 || err.status >= 500;
      if (!retryable) break;
      await new Promise((r) => setTimeout(r, 600 * (i + 1)));
    }
  }
  // Give the reserved quota back; the object was never stored.
  if (release) Promise.resolve(release(photoId)).catch(() => {});
  throw lastError;
}

// Run `worker` over items, at most `limit` at a time.
export async function pool(items, limit, worker) {
  let next = 0;
  const run = async () => {
    while (next < items.length) {
      const i = next++;
      await worker(items[i], i);
    }
  };
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, run));
}

// ---- display side ----------------------------------------------------------

function sniffType(bytes) {
  if (bytes[0] === 0xff && bytes[1] === 0xd8) return 'image/jpeg';
  if (bytes[0] === 0x89 && bytes[1] === 0x50) return 'image/png';
  if (bytes[0] === 0x52 && bytes[1] === 0x49 && bytes[8] === 0x57 && bytes[9] === 0x45) return 'image/webp';
  return 'application/octet-stream';
}

// Decrypted photos as object URLs, least-recently-used first out.
export function createPhotoCache(keys, max = 30) {
  const urls = new Map(); // photoId -> object URL, oldest first
  const inflight = new Map();
  let observer = null;

  function remember(id, objectUrl) {
    urls.delete(id);
    urls.set(id, objectUrl);
    while (urls.size > max) {
      const [oldId, oldUrl] = urls.entries().next().value;
      urls.delete(oldId);
      URL.revokeObjectURL(oldUrl);
    }
  }

  function cached(id) {
    const u = urls.get(id);
    if (u) remember(id, u);
    return u || null;
  }

  function url(id) {
    const hit = cached(id);
    if (hit) return Promise.resolve(hit);
    if (inflight.has(id)) return inflight.get(id);
    const job = (async () => {
      const res = await api.fetchData(keys.sid, 'p/' + id);
      if (!res) throw new PhotoError('missing', 'Photo not found.');
      const bytes = await open(keys.key, 'p/' + id, res.bytes);
      const objectUrl = URL.createObjectURL(new Blob([bytes], { type: sniffType(bytes) }));
      remember(id, objectUrl);
      return objectUrl;
    })().finally(() => inflight.delete(id));
    inflight.set(id, job);
    return job;
  }

  // Seed the cache with a photo that was just prepared locally.
  function put(id, blob) {
    remember(id, URL.createObjectURL(blob));
  }

  // ` data-photo="id" src="blob:..."` (src only when already decrypted), for templates.
  function attrs(id) {
    const hit = cached(id);
    return ` data-photo="${id}"` + (hit ? ` src="${hit}"` : '');
  }

  function load(img) {
    const id = img.dataset.photo;
    url(id).then(
      (u) => {
        if (img.isConnected && img.dataset.photo === id) img.src = u;
      },
      () => img.classList.add('ln-photo-missing'),
    );
  }

  // Resolve every <img data-photo> under root as it nears the viewport.
  function observe(root) {
    const pending = root.querySelectorAll('img[data-photo]:not([src])');
    if (!pending.length) return;
    if (!('IntersectionObserver' in globalThis)) {
      pending.forEach(load);
      return;
    }
    if (!observer) {
      observer = new IntersectionObserver(
        (entries) => {
          for (const e of entries) {
            if (!e.isIntersecting) continue;
            observer.unobserve(e.target);
            load(e.target);
          }
        },
        { rootMargin: '300px' },
      );
    }
    pending.forEach((img) => observer.observe(img));
  }

  function clear() {
    for (const u of urls.values()) URL.revokeObjectURL(u);
    urls.clear();
  }

  return { url, cached, put, attrs, observe, clear };
}
