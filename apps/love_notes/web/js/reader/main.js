// Reader entry point (/read). Derives keys from the link, decrypts the index, then
// shows either the hub (list of chapters) or one chapter (?c=<chapterId>).
//
//   /read#v.<secret>              the reader's link
//   /read?c=<id>                  a chapter (secret from the fragment or localStorage)
//   /read?preview=1#e.<secret>    author preview: everything unlocked, nothing sent.
//                                 Only honoured with an edit secret.

import { EnvelopeError } from '../crypto.js';
import * as api from '../api.js';
import { createPhotoCache, uploadPhoto } from '../photos.js';
import { fragmentFor, openSession } from '../session.js';
import { loadChapter, loadIndex, sendResponse } from '../store.js';
import { $, esc } from '../util.js';
import { startChapter } from './chapter.js';
import { markSVG } from './mark.js';

const root = $('#al-root');
const hub = $('#hub');
const back = $('#back');

function message(title, detail = '') {
  hub.hidden = true;
  back.hidden = true;
  root.hidden = false;
  root.innerHTML = `<div class="boot"><div><strong>${esc(title)}</strong>${detail ? `<p>${detail}</p>` : ''}</div></div>`;
}

function renderHub({ index, preview, now, photos, href }) {
  document.title = index.title || 'Love Notes';
  root.hidden = true;
  back.hidden = true;
  hub.hidden = false;
  const visible = index.chapters.filter((c) => preview || !c.live || now() >= c.live);
  const cards = visible
    .map(
      (c) => `
      <a class="card" href="${esc(href(c.id))}" data-chapter="${c.id}">
        ${c.coverPhoto ? `<img class="cover"${photos.attrs(c.coverPhoto)} alt="" decoding="async">` : ''}
        <div class="body">
          <span class="ct">${esc(c.title || 'Untitled')}</span>
          ${c.date ? `<span class="cd">${esc(c.date)}</span>` : ''}
          ${c.blurb ? `<div class="cb">${esc(c.blurb)}</div>` : ''}
          ${preview && c.live && now() < c.live ? '<span class="badge">hidden from the reader for now</span>' : ''}
        </div>
      </a>`,
    )
    .join('');
  hub.innerHTML = `
    <div class="mark">${markSVG(84, index.initials)}</div>
    <h1>${esc(index.title) || '&nbsp;'}</h1>
    <div class="sub">${esc(index.subtitle)}</div>
    <div id="list">${cards || '<div class="empty">Nothing here yet.</div>'}</div>
    ${preview ? '<div class="preview-note">Preview: this is what your reader will see, with everything unlocked.</div>' : ''}`;
  photos.observe(hub);
}

async function main() {
  const params = new URLSearchParams(location.search);
  const wantsPreview = params.get('preview') === '1';
  const chapterId = params.get('c');

  const session = await openSession('read', { preferEdit: wantsPreview });
  if (session.error) {
    message(
      session.error === 'bad-link' ? 'That link is incomplete.' : 'Open your link to read.',
      session.error === 'bad-link'
        ? 'Copy the whole link, including everything after the # sign, and try again.'
        : 'This page needs the private link you were sent. <a href="/">Go to the start page</a>.',
    );
    return;
  }
  const { keys } = session;
  // Preview is an author tool: a reader link can never unlock early.
  const preview = wantsPreview && keys.role === 'edit';

  let loaded;
  try {
    loaded = await loadIndex(keys);
  } catch (err) {
    message(
      err instanceof EnvelopeError ? 'This link does not open this book.' : 'Could not load.',
      err instanceof EnvelopeError ? '' : 'Check your connection and try again.',
    );
    return;
  }
  if (!loaded) {
    message('There is nothing at this link.', 'The book may have been deleted, or the link may be mistyped.');
    return;
  }
  const { index, skew } = loaded;
  const now = () => Date.now() + skew;
  const photos = createPhotoCache(keys);
  // Carry the secret in every internal link so navigation works even where
  // localStorage does not (private browsing).
  const href = (id) => {
    const q = new URLSearchParams();
    if (id) q.set('c', id);
    if (preview) q.set('preview', '1');
    const qs = q.toString();
    return 'read' + (qs ? '?' + qs : '') + fragmentFor(keys);
  };

  if (!chapterId) {
    renderHub({ index, preview, now, photos, href });
    // A chapter going live should appear without a reload.
    setInterval(() => renderHub({ index, preview, now, photos, href }), 30000);
    document.addEventListener('visibilitychange', () => {
      if (!document.hidden) renderHub({ index, preview, now, photos, href });
    });
    return;
  }

  const meta = index.chapters.find((c) => c.id === chapterId);
  const hidden = meta && meta.live && now() < meta.live && !preview;
  if (!meta || hidden) {
    message('That chapter is not here.', `<a href="${esc(href(null))}">All chapters</a>`);
    return;
  }

  let chapter;
  let art = {};
  try {
    const [ch, artRes] = await Promise.all([
      loadChapter(keys, chapterId),
      fetch('assets/art.json').then((r) => (r.ok ? r.json() : {})).catch(() => ({})),
    ]);
    chapter = ch && ch.chapter;
    art = artRes;
  } catch {
    message('Could not load this chapter.', 'Check your connection and try again.');
    return;
  }
  if (!chapter) {
    message('That chapter is not here.', `<a href="${esc(href(null))}">All chapters</a>`);
    return;
  }

  document.title = chapter.title || meta.title || 'Love Notes';
  hub.hidden = true;
  root.hidden = false;
  back.hidden = false;
  back.href = href(null);
  startChapter({
    root,
    ch: chapter,
    art,
    sid: keys.sid,
    preview,
    now,
    photos,
    initials: index.initials,
    // The author's own clicks (preview, or opening the reader link to check it
    // with an edit secret) are never recorded as the reader's answers.
    canSend: keys.role === 'view',
    send: (entryId, payload, opts) => sendResponse(keys, chapter.id, entryId, payload, opts),
    // A photo the reader sends back: encrypted here with the book's key, then uploaded.
    uploadPhoto: async (blob, onProgress) => {
      const id = await uploadPhoto(keys, blob, {
        onProgress,
        request: (photoId, size) => api.requestReaderPhotoUpload(keys, chapter.id, photoId, size),
        release: null, // a reader link cannot delete; an unused reservation is harmless
      });
      photos.put(id, blob);
      return id;
    },
  });
}

main().catch(() => message('Something went wrong.', 'Reload the page to try again.'));
