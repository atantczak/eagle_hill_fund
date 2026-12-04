// Where the link secret lives: the URL fragment, and localStorage so a return
// visit without a fragment (iOS "Add to Home Screen") still opens the book.
// It is never sent anywhere.

import { deriveFromSecret, formatSecret, parseSecret } from './crypto.js';

const storageKey = (role) => 'ln:secret:' + role;

export function storedSecret(role) {
  try {
    return parseSecret(localStorage.getItem(storageKey(role)));
  } catch {
    return null;
  }
}

export function rememberSecret(secret) {
  try {
    localStorage.setItem(storageKey(secret.role), formatSecret(secret.role, secret.bytes));
  } catch {
    /* private mode: the fragment still works for this visit */
  }
}

export function forgetSecret(role) {
  try {
    localStorage.removeItem(storageKey(role));
  } catch {
    /* nothing to forget */
  }
}

// page: 'read' accepts either kind of link; 'edit' needs an edit link.
// Returns { keys, secret, fromFragment } or { error }.
export async function openSession(page, { preferEdit = false } = {}) {
  const fromUrl = parseSecret(location.hash);
  let secret = fromUrl;
  if (page === 'edit') {
    if (secret && secret.role !== 'edit') return { error: 'reader-link' };
    secret = secret || storedSecret('edit');
  } else if (!secret) {
    secret = preferEdit
      ? storedSecret('edit') || storedSecret('view')
      : storedSecret('view') || storedSecret('edit');
  }
  if (!secret) return { error: location.hash.length > 1 ? 'bad-link' : 'no-link' };
  const keys = await deriveFromSecret(secret);
  if (fromUrl) rememberSecret(secret);
  return { keys, secret, fromFragment: !!fromUrl };
}

export function linkFor(role, bytes, origin = location.origin) {
  return `${origin}/${role === 'edit' ? 'edit' : 'read'}#${formatSecret(role, bytes)}`;
}

export function fragmentFor(keys) {
  return '#' + (keys.role === 'edit' ? formatSecret('edit', keys.E) : formatSecret('view', keys.V));
}
