// node --test apps/love_notes/tests/unit
import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  EnvelopeError,
  authHeader,
  b64u,
  deriveFromEdit,
  deriveFromView,
  formatSecret,
  hkdf,
  newEditSecret,
  open,
  openJson,
  parseSecret,
  randomId,
  seal,
  sealJson,
  unb64u,
} from '../../web/js/crypto.js';

// Reference values computed with an independent HKDF-SHA-256 (Python hmac/hashlib),
// salt "love-notes/v1", E = bytes 0..31. If these change, every existing link breaks.
const E = Uint8Array.from({ length: 32 }, (_, i) => i);
const VECTORS = {
  V: 'QkiYbHPigTrJLiknKk7CXeCwKl_hARytUDNvZAE8eaU',
  kEnc: 'bCPHMKDkCVdj3O8Z38a_dsDZCEfRgUKyw76hr0ilS4A',
  sid: 'dXa2_L_WK0okFw7dpZmJbw',
  tView: 'eciGnX1Rz7Kh1ws5H2JcjlTWRYP7_3n0M7M_10GL6hk',
  tEdit: '221qFttuz71-OgJT6hZPSgvBzrrn2QqwaRhsak4GMYE',
};

const text = (s) => new TextEncoder().encode(s);

test('HKDF vectors are stable', async () => {
  const k = await deriveFromEdit(E);
  assert.equal(b64u(k.V), VECTORS.V);
  assert.equal(k.sid, VECTORS.sid);
  assert.equal(k.sid.length, 22);
  assert.equal(b64u(k.tView), VECTORS.tView);
  assert.equal(b64u(k.tEdit), VECTORS.tEdit);
  assert.equal(b64u(await hkdf(k.V, 'enc', 32)), VECTORS.kEnc);
});

test('edit secret derives the same sid and content key as its view secret', async () => {
  const author = await deriveFromEdit(E);
  const reader = await deriveFromView(author.V);
  assert.equal(reader.sid, author.sid);
  assert.deepEqual(reader.tView, author.tView);
  assert.equal(reader.tEdit, undefined);
  assert.equal(reader.E, undefined);
  // The keys are non-extractable, so prove equality by crossing them.
  const env = await seal(author.key, 'index', text('hello'));
  assert.deepEqual(await open(reader.key, 'index', env), text('hello'));
  const back = await seal(reader.key, 'r/abc.D01', text('answer'));
  assert.deepEqual(await open(author.key, 'r/abc.D01', back), text('answer'));
});

test('a fresh edit secret gives a different book', async () => {
  const a = await deriveFromEdit(newEditSecret());
  const b = await deriveFromEdit(newEditSecret());
  assert.notEqual(a.sid, b.sid);
  const env = await seal(a.key, 'index', text('x'));
  await assert.rejects(open(b.key, 'index', env), EnvelopeError);
});

test('envelope layout: magic, 12-byte IV, ciphertext with 16-byte tag', async () => {
  const k = await deriveFromEdit(E);
  const pt = text('twelve bytes');
  const env = await seal(k.key, 'c/chapter01', pt);
  assert.equal(new TextDecoder().decode(env.subarray(0, 3)), 'LN1');
  assert.equal(env.length, 3 + 12 + pt.length + 16);
});

test('IV is fresh for every encryption', async () => {
  const k = await deriveFromEdit(E);
  const a = await seal(k.key, 'index', text('same'));
  const b = await seal(k.key, 'index', text('same'));
  assert.notDeepEqual(a.subarray(3, 15), b.subarray(3, 15));
  assert.notDeepEqual(a, b);
});

test('round trip: bytes and JSON', async () => {
  const k = await deriveFromEdit(E);
  const big = new Uint8Array(200_000).map((_, i) => i % 251);
  assert.deepEqual(await open(k.key, 'p/photo0001', await seal(k.key, 'p/photo0001', big)), big);
  const obj = { v: 1, title: 'For Sam ❤', chapters: [{ id: 'k3J9aQ2m' }] };
  assert.deepEqual(await openJson(k.key, 'index', await sealJson(k.key, 'index', obj)), obj);
});

test('decrypt fails on wrong key, wrong AAD, flipped byte and bad magic', async () => {
  const k = await deriveFromEdit(E);
  const other = await deriveFromEdit(newEditSecret());
  const env = await seal(k.key, 'c/aaaaaaaa', text('secret'));

  await assert.rejects(open(other.key, 'c/aaaaaaaa', env), EnvelopeError);
  // The server cannot swap one object for another inside a book.
  await assert.rejects(open(k.key, 'c/bbbbbbbb', env), EnvelopeError);

  for (const at of [3, 14, 15, env.length - 1]) {
    const bad = env.slice();
    bad[at] ^= 0x01;
    await assert.rejects(open(k.key, 'c/aaaaaaaa', bad), EnvelopeError, `flip at ${at}`);
  }

  const magic = env.slice();
  magic[2] = '2'.charCodeAt(0);
  await assert.rejects(open(k.key, 'c/aaaaaaaa', magic), /bad magic/);
  await assert.rejects(open(k.key, 'c/aaaaaaaa', env.subarray(0, 20)), /too short/);
});

test('link secrets parse and format', async () => {
  const k = await deriveFromEdit(E);
  const e = formatSecret('edit', E);
  const v = formatSecret('view', k.V);
  assert.deepEqual(parseSecret('#' + e), { role: 'edit', bytes: E });
  assert.deepEqual(parseSecret(v), { role: 'view', bytes: k.V });
  for (const bad of ['', '#', '#x.' + b64u(E), '#e.short', '#e.' + b64u(E) + 'A', '#e.' + '*'.repeat(43)]) {
    assert.equal(parseSecret(bad), null, bad);
  }
  assert.equal(authHeader(k), 'Bearer e.' + VECTORS.tEdit);
  assert.equal(authHeader(k, 'view'), 'Bearer v.' + VECTORS.tView);
  const reader = await deriveFromView(k.V);
  assert.equal(authHeader(reader), 'Bearer v.' + VECTORS.tView);
  assert.throws(() => authHeader(reader, 'edit'));
});

test('base64url and ids', () => {
  const bytes = Uint8Array.from([0xfb, 0xff, 0xfe, 0x00, 0x01]);
  assert.equal(b64u(bytes), '-__-AAE');
  assert.deepEqual(unb64u('-__-AAE'), bytes);
  assert.throws(() => unb64u('a+b/'));
  const ids = new Set(Array.from({ length: 200 }, () => randomId()));
  assert.equal(ids.size, 200);
  for (const id of ids) assert.match(id, /^[A-Za-z0-9_-]{12}$/);
});
