// fetch wrappers for the write API (/api/*) and ciphertext reads (/d/*).
// Everything is same-origin; the only foreign request the app ever makes is the
// presigned photo upload in photos.js.

import { authHeader, b64u } from './crypto.js';

export class ApiError extends Error {
  constructor(status, code, message, body) {
    super(message || code || 'Request failed');
    this.status = status;
    this.code = code;
    this.body = body || {};
  }
}

async function call(method, path, { auth, body, headers = {}, keepalive = false } = {}) {
  const init = { method, headers: { ...headers }, cache: 'no-store', keepalive };
  if (auth) init.headers.Authorization = auth;
  if (body instanceof Uint8Array) {
    init.headers['Content-Type'] = 'application/octet-stream';
    init.body = body;
  } else if (body !== undefined) {
    init.headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(body);
  }
  let res;
  try {
    res = await fetch(path, init);
  } catch {
    throw new ApiError(0, 'network', 'Could not reach the server. Check your connection.');
  }
  let payload = {};
  try {
    payload = await res.json();
  } catch {
    /* non-JSON error page */
  }
  if (!res.ok) {
    throw new ApiError(res.status, payload.error || 'http_' + res.status, payload.message, payload);
  }
  return payload;
}

const book = (keys) => '/api/books/' + keys.sid;

export const health = () => call('GET', '/api/health');

export function createBook(keys, invite) {
  return call('POST', '/api/books', {
    body: { invite, sid: keys.sid, editToken: b64u(keys.tEdit), viewToken: b64u(keys.tView) },
  });
}

export function putIndex(keys, envelope, rev) {
  return call('PUT', book(keys) + '/index', {
    auth: authHeader(keys, 'edit'),
    body: envelope,
    headers: { 'If-Rev': String(rev) },
  });
}

export function putChapter(keys, chapterId, envelope, rev) {
  return call('PUT', `${book(keys)}/chapters/${chapterId}`, {
    auth: authHeader(keys, 'edit'),
    body: envelope,
    headers: { 'If-Rev': String(rev) },
  });
}

export const deleteChapter = (keys, chapterId) =>
  call('DELETE', `${book(keys)}/chapters/${chapterId}`, { auth: authHeader(keys, 'edit') });

export const requestPhotoUpload = (keys, photoId, size) =>
  call('POST', book(keys) + '/photos', { auth: authHeader(keys, 'edit'), body: { photoId, size } });

// The reader's side of a photo request: a view token may add a new photo, nothing else.
export const requestReaderPhotoUpload = (keys, chapterId, photoId, size) =>
  call('POST', `${book(keys)}/responses/${chapterId}/photos`, { auth: authHeader(keys), body: { photoId, size } });

export const deletePhoto = (keys, photoId) =>
  call('DELETE', `${book(keys)}/photos/${photoId}`, { auth: authHeader(keys, 'edit') });

export const putResponse = (keys, chapterId, entryId, envelope, { keepalive = false } = {}) =>
  call('PUT', `${book(keys)}/responses/${chapterId}/${entryId}`, {
    auth: authHeader(keys),
    body: envelope,
    keepalive,
  });

export const listResponses = (keys) => call('GET', book(keys) + '/responses', { auth: authHeader(keys, 'edit') });

export const deleteBook = (keys) => call('DELETE', book(keys), { auth: authHeader(keys, 'edit') });

// Ciphertext straight from the CDN. Returns null when the object does not exist
// (S3 behind CloudFront answers 403 for a missing key).
export async function fetchData(sid, rel, { fresh = false } = {}) {
  let res;
  try {
    res = await fetch(`/d/${sid}/${rel}.enc`, { cache: fresh ? 'no-store' : 'default' });
  } catch {
    throw new ApiError(0, 'network', 'Could not reach the server. Check your connection.');
  }
  if (res.status === 403 || res.status === 404) return null;
  if (!res.ok) throw new ApiError(res.status, 'http_' + res.status, 'Could not load.');
  const bytes = new Uint8Array(await res.arrayBuffer());
  const date = Date.parse(res.headers.get('Date') || '');
  const age = parseInt(res.headers.get('Age') || '0', 10) || 0;
  return {
    bytes,
    rev: parseInt(res.headers.get('x-amz-meta-rev') || '0', 10) || 0,
    // Server time when this response was produced, for the unlock clock.
    serverNow: Number.isFinite(date) ? date + age * 1000 : null,
  };
}
