#!/usr/bin/env node
// Create a demo book from reference-engine/chapters/demo: one chapter that uses
// every module, three placeholder photos, generic copy. Encrypts with the same
// crypto.js the browser uses, then prints the two links.
//
//   node apps/love_notes/scripts/seed_demo.mjs --base http://127.0.0.1:8787 --invite DEV-INVITE
//   node apps/love_notes/scripts/seed_demo.mjs --base https://dxxxx.cloudfront.net --invite <code>
//
// The links are the only keys to the demo book; they are printed once.

import { readFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';

import {
  authHeader, b64u, deriveFromEdit, formatSecret, newEditSecret, randomId, seal, sealJson,
} from '../web/js/crypto.js';

const here = dirname(fileURLToPath(import.meta.url));
const demoDir = join(here, '..', 'reference-engine', 'chapters', 'demo');

const { values: args } = parseArgs({
  options: {
    base: { type: 'string', default: 'http://127.0.0.1:8787' },
    invite: { type: 'string', default: 'DEV-INVITE' },
    json: { type: 'boolean', default: false },
  },
});
const base = args.base.replace(/\/$/, '');

async function api(method, path, { auth, body, headers = {} } = {}) {
  const init = { method, headers: { ...headers } };
  if (auth) init.headers.Authorization = auth;
  if (body instanceof Uint8Array) {
    init.headers['Content-Type'] = 'application/octet-stream';
    init.body = body;
  } else if (body) {
    init.headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(body);
  }
  const res = await fetch(base + path, init);
  const payload = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(`${method} ${path}: ${res.status} ${payload.error || ''} ${payload.message || ''}`);
  return payload;
}

async function uploadPhoto(keys, bytes) {
  const photoId = randomId(16);
  const envelope = await seal(keys.key, 'p/' + photoId, bytes);
  const { url, fields } = await api('POST', `/api/books/${keys.sid}/photos`, {
    auth: authHeader(keys, 'edit'),
    body: { photoId, size: envelope.length },
  });
  const form = new FormData();
  for (const [k, v] of Object.entries(fields)) form.append(k, v);
  form.append('file', new Blob([envelope], { type: 'application/octet-stream' }));
  const res = await fetch(url, { method: 'POST', body: form });
  if (!res.ok) throw new Error(`photo upload: ${res.status} ${await res.text()}`);
  return photoId;
}

const keys = await deriveFromEdit(newEditSecret());
await api('POST', '/api/books', {
  body: { invite: args.invite, sid: keys.sid, editToken: b64u(keys.tEdit), viewToken: b64u(keys.tView) },
});

const demo = JSON.parse(await readFile(join(demoDir, 'chapter.json'), 'utf8'));
const photoIds = {};
for (const name of ['p1', 'p2', 'p3']) {
  photoIds[`img/${name}.webp`] = await uploadPhoto(keys, new Uint8Array(await readFile(join(demoDir, 'img', `${name}.webp`))));
}

// The reference schema points at image paths; the app's points at photo ids.
const chapterId = randomId(12);
const chapter = { ...demo, v: 1, id: chapterId };
chapter.memories = demo.memories.map(({ img, ...m }) => ({ ...m, photo: photoIds[img] }));
chapter.entries = demo.entries.map((e) => {
  // The reference engine has no photo request; add one to the entry with the hold.
  if (e.hold) return { ...e, photoAsk: { prompt: 'Send a photo back. Anything you like.', button: 'Choose a photo', thanks: 'Sent. Only the two of you can see it.' } };
  if (!e.reveal) return e;
  const { img, ...reveal } = e.reveal;
  return { ...e, reveal: { ...reveal, photo: photoIds[img] } };
});

await api('PUT', `/api/books/${keys.sid}/chapters/${chapterId}`, {
  auth: authHeader(keys, 'edit'),
  body: await sealJson(keys.key, 'c/' + chapterId, chapter),
  headers: { 'If-Rev': '0' },
});

const index = {
  v: 1,
  title: 'Love Notes',
  subtitle: 'demo',
  initials: ['L', 'N'],
  chapters: [{
    id: chapterId, title: demo.title, blurb: 'Every module with generic content.',
    date: '2026', coverPhoto: photoIds['img/p1.webp'], live: null,
  }],
  updatedAt: Date.now(),
};
await api('PUT', `/api/books/${keys.sid}/index`, {
  auth: authHeader(keys, 'edit'),
  body: await sealJson(keys.key, 'index', index),
  headers: { 'If-Rev': '0' },
});

const links = {
  sid: keys.sid,
  chapterId,
  edit: `${base}/edit#${formatSecret('edit', keys.E)}`,
  read: `${base}/read#${formatSecret('view', keys.V)}`,
  preview: `${base}/read?preview=1#${formatSecret('edit', keys.E)}`,
};
if (args.json) console.log(JSON.stringify(links));
else {
  console.log('Demo book created.');
  console.log('  Reader link:  ' + links.read);
  console.log('  Edit link:    ' + links.edit);
  console.log('  Preview:      ' + links.preview);
}
