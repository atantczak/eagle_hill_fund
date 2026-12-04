// Key derivation and the encryption envelope (SPEC sections 5 and 6).
//
// No DOM: only WebCrypto, TextEncoder and btoa/atob, so this file runs unchanged
// in a browser and under `node --test`.
//
//   E (32 random bytes, author only)
//   V      = HKDF(E, "view")        shared with the reader
//   K_enc  = HKDF(V, "enc")         AES-256-GCM content key, never leaves the browser
//   sid    = b64url(HKDF(V, "sid", 16))   storage id: a read capability for ciphertext
//   T_view = HKDF(V, "auth-view")   reader's API token
//   T_edit = HKDF(E, "auth-edit")   author's API token
//
// Envelope: "LN1" | 12-byte IV | AES-GCM ciphertext+tag, AAD = the object key
// relative to the book root ("index", "c/<id>", "p/<id>", "r/<chapter>.<entry>").

const subtle = globalThis.crypto.subtle;
const enc = new TextEncoder();
const dec = new TextDecoder('utf-8', { fatal: true });

const SALT = enc.encode('love-notes/v1');
const MAGIC = enc.encode('LN1');
const IV_LEN = 12;
const HEADER_LEN = MAGIC.length + IV_LEN;

export class EnvelopeError extends Error {}

// ---- encodings -------------------------------------------------------------

export function b64u(bytes) {
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) {
    s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  }
  return btoa(s).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

export function unb64u(str) {
  if (!/^[A-Za-z0-9_-]*$/.test(str)) throw new Error('not base64url');
  const s = atob(str.replace(/-/g, '+').replace(/_/g, '/'));
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

export function randomBytes(n) {
  return globalThis.crypto.getRandomValues(new Uint8Array(n));
}

// A random id for chapters, entries and photos: URL-safe, never reused.
export function randomId(chars = 12) {
  return b64u(randomBytes(Math.ceil((chars * 3) / 4))).slice(0, chars);
}

// ---- derivation ------------------------------------------------------------

export async function hkdf(ikm, info, length) {
  const key = await subtle.importKey('raw', ikm, 'HKDF', false, ['deriveBits']);
  const bits = await subtle.deriveBits(
    { name: 'HKDF', hash: 'SHA-256', salt: SALT, info: enc.encode(info) },
    key,
    length * 8,
  );
  return new Uint8Array(bits);
}

export function newEditSecret() {
  return randomBytes(32);
}

// Everything a reader can derive. `key` is a non-extractable CryptoKey.
export async function deriveFromView(V) {
  if (!(V instanceof Uint8Array) || V.length !== 32) throw new Error('bad view secret');
  const [kEnc, sidBytes, tView] = await Promise.all([
    hkdf(V, 'enc', 32),
    hkdf(V, 'sid', 16),
    hkdf(V, 'auth-view', 32),
  ]);
  const key = await subtle.importKey('raw', kEnc, 'AES-GCM', false, ['encrypt', 'decrypt']);
  return { role: 'view', V, key, sid: b64u(sidBytes), tView };
}

// Everything an author can derive: the reader's set plus the edit token.
export async function deriveFromEdit(E) {
  if (!(E instanceof Uint8Array) || E.length !== 32) throw new Error('bad edit secret');
  const [V, tEdit] = await Promise.all([hkdf(E, 'view', 32), hkdf(E, 'auth-edit', 32)]);
  const view = await deriveFromView(V);
  return { ...view, role: 'edit', E, tEdit };
}

// ---- links -----------------------------------------------------------------

// "#e.<b64url(E)>" or "#v.<b64url(V)>" (leading # optional) -> { role, bytes } | null
export function parseSecret(fragment) {
  const m = /^#?([ev])\.([A-Za-z0-9_-]{43})$/.exec(String(fragment || '').trim());
  if (!m) return null;
  let bytes;
  try {
    bytes = unb64u(m[2]);
  } catch {
    return null;
  }
  if (bytes.length !== 32) return null;
  return { role: m[1] === 'e' ? 'edit' : 'view', bytes };
}

export function formatSecret(role, bytes) {
  return (role === 'edit' ? 'e.' : 'v.') + b64u(bytes);
}

export async function deriveFromSecret(secret) {
  return secret.role === 'edit' ? deriveFromEdit(secret.bytes) : deriveFromView(secret.bytes);
}

export function authHeader(keys, role = keys.role) {
  if (role === 'edit') {
    if (!keys.tEdit) throw new Error('no edit token');
    return 'Bearer e.' + b64u(keys.tEdit);
  }
  return 'Bearer v.' + b64u(keys.tView);
}

// ---- envelope --------------------------------------------------------------

export async function seal(key, relKey, plaintext) {
  const iv = randomBytes(IV_LEN);
  const ct = new Uint8Array(
    await subtle.encrypt(
      { name: 'AES-GCM', iv, additionalData: enc.encode(relKey), tagLength: 128 },
      key,
      plaintext,
    ),
  );
  const out = new Uint8Array(HEADER_LEN + ct.length);
  out.set(MAGIC, 0);
  out.set(iv, MAGIC.length);
  out.set(ct, HEADER_LEN);
  return out;
}

export async function open(key, relKey, envelope) {
  const env = envelope instanceof Uint8Array ? envelope : new Uint8Array(envelope);
  if (env.length < HEADER_LEN + 16) throw new EnvelopeError('envelope too short');
  for (let i = 0; i < MAGIC.length; i++) {
    if (env[i] !== MAGIC[i]) throw new EnvelopeError('bad magic');
  }
  const iv = env.subarray(MAGIC.length, HEADER_LEN);
  try {
    const pt = await subtle.decrypt(
      { name: 'AES-GCM', iv, additionalData: enc.encode(relKey), tagLength: 128 },
      key,
      env.subarray(HEADER_LEN),
    );
    return new Uint8Array(pt);
  } catch {
    throw new EnvelopeError('decryption failed');
  }
}

export async function sealJson(key, relKey, value) {
  return seal(key, relKey, enc.encode(JSON.stringify(value)));
}

export async function openJson(key, relKey, envelope) {
  return JSON.parse(dec.decode(await open(key, relKey, envelope)));
}
