// Answers tab: what the reader has opened and what they answered, decrypted here.

import * as api from '../api.js';
import { h, replace } from '../dom.js';
import { confirmButton, toast } from '../dom.js';
import { OBJECT_ID, loadResponse } from '../store.js';
import { entrySummary } from './entry.js';
import { localZone, shortTime } from './tz.js';

export function renderAnswers(app) {
  const root = h('div');
  const body = h('div', {}, h('div', { class: 'empty' }, 'Loading…'));
  const refresh = h('button', { class: 'btn small', type: 'button', onclick: () => load() }, 'Refresh');

  async function load() {
    refresh.disabled = true;
    try {
      const { items } = await api.listResponses(app.keys);
      const byChapter = new Map();
      for (const it of items) {
        const m = /^r\/([A-Za-z0-9_-]+)\.([A-Za-z0-9_-]+)$/.exec(it.key);
        if (!m) continue;
        if (!byChapter.has(m[1])) byChapter.set(m[1], []);
        byChapter.get(m[1]).push({ entryId: m[2], lastModified: it.lastModified });
      }
      const sections = [];
      for (const meta of app.index.chapters) {
        sections.push(await chapterSection(meta, byChapter.get(meta.id) || []));
      }
      replace(body, sections.length ? sections : h('div', { class: 'empty' }, 'No chapters yet.'));
    } catch {
      replace(body, h('div', { class: 'panel' }, h('p', { class: 'error' }, 'Could not load answers. Check your connection and try again.')));
    }
    refresh.disabled = false;
  }

  // A photo the reader sent back for a photo request, decrypted here.
  function photoReply(id) {
    const box = h('div', { class: 'answer-photo' }, h('span', { class: 'muted small' }, 'Decrypting photo…'));
    app.photos.url(id).then(
      (src) => replace(box,
        h('img', { src, alt: 'Photo from your reader' }),
        confirmButton('Delete photo', 'Tap again to delete', async () => {
          try {
            await api.deletePhoto(app.keys, id);
            replace(box, h('span', { class: 'muted small' }, 'Photo deleted.'));
          } catch {
            toast('Could not delete. Try again.');
          }
        })),
      () => replace(box, h('span', { class: 'muted small' }, 'This photo is no longer available.')),
    );
    return box;
  }

  async function chapterSection(meta, found) {
    const ch = await app.chapter(meta.id).catch(() => null);
    const entries = ch ? ch.data.entries.slice().sort((a, b) => a.time - b.time) : [];
    const tz = ch?.data.builder?.tz || localZone();
    const docs = new Map();
    await Promise.all(found.map(async (f) => {
      try {
        docs.set(f.entryId, await loadResponse(app.keys, meta.id, f.entryId));
      } catch {
        docs.set(f.entryId, null); // could not be decrypted: ignore rather than guess
      }
    }));

    const progress = docs.get('_progress');
    const opened = progress && typeof progress.opened === 'object' && progress.opened ? progress.opened : {};
    const openedTimes = Object.values(opened).filter((t) => typeof t === 'number');
    const openedCount = entries.filter((e) => opened[e.id]).length;
    const progressLine = openedTimes.length
      ? `Opened ${openedCount} of ${entries.length}, last at ${shortTime(Math.max(...openedTimes), tz)}`
      : `Nothing opened yet (${entries.length} ${entries.length === 1 ? 'entry' : 'entries'})`;

    const answers = entries
      .map((e) => ({ e, doc: docs.get(e.id) }))
      .filter(({ doc }) => doc && typeof doc.text === 'string' && doc.text)
      .map(({ e, doc }) =>
        h('div', { class: 'answer' },
          h('div', { class: 'who' }, h('span', {}, entrySummary(e)),
            h('span', {}, typeof doc.at === 'number' ? shortTime(doc.at, tz) : '')),
          h('pre', {}, doc.text),
          typeof doc.photo === 'string' && OBJECT_ID.test(doc.photo) ? photoReply(doc.photo) : null));

    return h('section', { class: 'panel', dataset: { chapter: meta.id } },
      h('h2', {}, meta.title || 'Untitled chapter'),
      h('p', { class: 'progress' }, progressLine),
      answers.length ? answers : h('div', { class: 'muted small' }, 'No answers sent yet.'));
  }

  replace(root,
    h('div', { class: 'crumb' }, h('h2', {}, 'Answers'), refresh),
    h('p', { class: 'muted small' }, 'What your reader has opened and answered. It is encrypted on their device and decrypted here; nobody in between can read it.'),
    body);
  load();
  return root;
}
