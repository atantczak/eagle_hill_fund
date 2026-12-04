// The builder (/edit): Book, Chapters (entries, memories, settings), Answers, Ideas.
// Everything is edited in memory, encrypted here, and autosaved 1.5 s after the
// last change. A save that loses a race with another tab reloads instead of
// overwriting.

import * as api from '../api.js';
import { randomId } from '../crypto.js';
import { confirmButton, h, replace, toast } from '../dom.js';
import { renderIdeas } from '../ideas.js';
import { createPhotoCache, preparePhoto, uploadPhoto } from '../photos.js';
import { forgetSecret, fragmentFor, linkFor, openSession } from '../session.js';
import { emptyChapter, loadChapter, loadIndex, normalizeChapter, saveChapter, saveIndex } from '../store.js';
import { $, copyText, debounce } from '../util.js';
import { renderAnswers } from './answers.js';
import { entryEditor, entryModules, entrySummary } from './entry.js';
import { area, field, lines, rows, text } from './forms.js';
import { renderMemories } from './memories.js';
import { localZone, shortTime, timeField } from './tz.js';

const view = $('#view');
const statusEl = $('#status');
const noticeEl = $('#notice');

const app = {
  keys: null,
  photos: null,
  index: null,
  art: [],
  chapters: new Map(), // id -> { data, saver }
  route: { tab: 'chapters', chapter: null, sub: 'entries', entry: null },
};

// ---- autosave ---------------------------------------------------------------

const savers = new Set();

function paintStatus() {
  let state = 'saved';
  for (const s of savers) {
    if (s.failed) { state = 'error'; break; }
    if (s.saving) state = 'saving';
    else if (s.dirty && state !== 'saving') state = 'unsaved';
  }
  statusEl.className = 'status ' + state;
  statusEl.textContent = { saved: 'Saved', saving: 'Saving…', unsaved: 'Unsaved', error: 'Not saved. Retrying' }[state];
}

function notice(message) {
  noticeEl.hidden = false;
  replace(noticeEl, h('p', {}, message),
    h('button', { class: 'btn small', type: 'button', onclick: () => (noticeEl.hidden = true) }, 'OK'));
  noticeEl.scrollIntoView({ block: 'nearest' });
}

// save(rev) -> new rev; reload() refetches after a conflict.
function makeSaver(save, reload, rev) {
  const s = { rev, dirty: false, saving: false, failed: false };
  const run = async () => {
    if (s.saving || !s.dirty) return;
    s.saving = true;
    s.dirty = false;
    paintStatus();
    try {
      s.rev = await save(s.rev);
      s.failed = false;
    } catch (err) {
      if (err.status === 409 && err.code === 'rev_conflict') {
        // Edited somewhere else since this tab loaded it: take the newer copy, never overwrite it.
        s.failed = false;
        await reload().catch(() => {});
        notice('This was changed in another tab or on another device. The latest version has been loaded, and your last change here was not saved.');
        render();
      } else {
        s.dirty = true;
        s.failed = true;
        setTimeout(() => { s.failed = false; kick(); paintStatus(); }, 5000);
      }
    }
    s.saving = false;
    paintStatus();
    if (s.dirty && !s.failed) kick();
  };
  const kick = debounce(run, 1500);
  s.touch = () => { s.dirty = true; paintStatus(); kick(); };
  s.flush = () => { kick.cancel(); return run(); };
  savers.add(s);
  return s;
}

let indexSaver = null;
const touchIndex = () => indexSaver.touch();

async function flushAll() {
  await Promise.all([...savers].map((s) => s.flush()));
}

window.addEventListener('beforeunload', (e) => {
  if ([...savers].some((s) => s.dirty || s.saving)) {
    flushAll();
    e.preventDefault();
    e.returnValue = '';
  }
});
document.addEventListener('visibilitychange', () => { if (document.hidden) flushAll(); });

// ---- chapters in memory -----------------------------------------------------

function adopt(id, data, rev) {
  data.builder = data.builder || { tz: localZone(), readerTz: '' };
  const existing = app.chapters.get(id);
  if (existing) {
    existing.data = data;
    existing.saver.rev = rev;
    return existing;
  }
  const entry = { data, saver: null };
  entry.saver = makeSaver(
    (r) => saveChapter(app.keys, normalizeChapter(entry.data, id), r),
    async () => {
      const fresh = await loadChapter(app.keys, id);
      if (fresh) adopt(id, fresh.chapter, fresh.rev);
    },
    rev,
  );
  app.chapters.set(id, entry);
  return entry;
}

app.chapter = async (id) => {
  if (app.chapters.has(id)) return app.chapters.get(id);
  const loaded = await loadChapter(app.keys, id);
  if (!loaded) return null;
  return adopt(id, loaded.chapter, loaded.rev);
};

app.touchChapter = (id) => app.chapters.get(id)?.saver.touch();
app.touchIndex = touchIndex;

// Prepare, encrypt and upload one photo file. Returns { id, exif }.
app.addPhoto = async (file, onProgress) => {
  const prepared = await preparePhoto(file);
  const id = await uploadPhoto(app.keys, prepared.blob, { onProgress });
  app.photos.put(id, prepared.blob);
  return { id, exif: prepared.exif };
};

app.removePhoto = (id) => {
  if (id) api.deletePhoto(app.keys, id).catch(() => {});
};

async function createChapter(seed = {}) {
  const data = { ...emptyChapter(randomId(12)), ...seed };
  data.builder = { tz: localZone(), readerTz: '' };
  const rev = await saveChapter(app.keys, normalizeChapter(data, data.id), 0);
  adopt(data.id, data, rev);
  app.index.chapters.push({ id: data.id, title: data.title, blurb: '', date: '', coverPhoto: null, live: null });
  touchIndex();
  return data.id;
}
app.createChapter = createChapter;

async function removeChapter(id) {
  const ch = await app.chapter(id).catch(() => null);
  const meta = app.index.chapters.find((c) => c.id === id);
  const photoIds = new Set();
  if (meta?.coverPhoto) photoIds.add(meta.coverPhoto);
  for (const m of ch?.data.memories || []) if (m.photo) photoIds.add(m.photo);
  for (const e of ch?.data.entries || []) if (e.reveal?.photo) photoIds.add(e.reveal.photo);
  if (ch) { savers.delete(ch.saver); app.chapters.delete(id); }
  app.index.chapters = app.index.chapters.filter((c) => c.id !== id);
  touchIndex();
  await api.deleteChapter(app.keys, id);
  for (const p of photoIds) await api.deletePhoto(app.keys, p).catch(() => {});
}

// ---- routing (query string only: the fragment is the secret) ----------------

function go(patch, { replaceState = false } = {}) {
  app.route = { ...app.route, ...patch };
  const q = new URLSearchParams();
  const r = app.route;
  if (r.tab !== 'chapters') q.set('tab', r.tab);
  if (r.chapter) q.set('c', r.chapter);
  if (r.chapter && r.sub !== 'entries') q.set('sub', r.sub);
  if (r.entry) q.set('e', r.entry);
  const url = 'edit' + (q.toString() ? '?' + q : '') + location.hash;
  history[replaceState ? 'replaceState' : 'pushState']({}, '', url);
  render();
  window.scrollTo(0, 0);
}
app.go = go;

function readRoute() {
  const q = new URLSearchParams(location.search);
  const tab = q.get('tab');
  app.route = {
    tab: ['book', 'chapters', 'answers', 'ideas'].includes(tab) ? tab : 'chapters',
    chapter: q.get('c'),
    sub: ['entries', 'memories', 'settings'].includes(q.get('sub')) ? q.get('sub') : 'entries',
    entry: q.get('e'),
  };
}
window.addEventListener('popstate', () => { readRoute(); render(); });

// ---- views ------------------------------------------------------------------

let renderToken = 0;
async function render() {
  const token = ++renderToken;
  const r = app.route;
  document.querySelectorAll('.tab').forEach((t) => t.classList.toggle('active', t.dataset.tab === r.tab));
  $('#book-title').textContent = app.index.title || 'Untitled book';
  let node;
  try {
    if (r.tab === 'book') node = bookView();
    else if (r.tab === 'answers') node = renderAnswers(app);
    else if (r.tab === 'ideas') node = renderIdeas(app);
    else if (r.chapter) node = await chapterView(r.chapter);
    else node = chaptersView();
  } catch (err) {
    node = h('div', { class: 'panel' }, h('p', { class: 'error' }, 'Could not load this. Check your connection and try again.'));
  }
  if (token !== renderToken) return; // a newer navigation won
  replace(view, node);
  app.photos.observe(view);
}
app.render = render;

function copyRow(label, link) {
  const btn = h('button', {
    class: 'btn small', type: 'button',
    onclick: async () => {
      btn.textContent = (await copyText(link)) ? 'Copied' : 'Select the link and copy it';
      setTimeout(() => (btn.textContent = label), 2200);
    },
  }, label);
  return [h('code', { class: 'linkbox' }, link), btn];
}

function bookView() {
  const idx = app.index;
  const initials = { a: idx.initials[0] || '', b: idx.initials[1] || '' };
  const syncInitials = () => {
    idx.initials = initials.a.trim() && initials.b.trim() ? [initials.a.trim(), initials.b.trim()] : [];
    touchIndex();
  };
  const confirmText = h('input', { type: 'text', autocomplete: 'off', placeholder: 'DELETE', 'aria-label': 'Type DELETE to confirm' });
  const del = h('button', {
    class: 'btn bad block', type: 'button', disabled: true,
    onclick: async () => {
      del.disabled = true;
      del.textContent = 'Deleting…';
      try {
        savers.clear();
        await api.deleteBook(app.keys);
        forgetSecret('edit');
        forgetSecret('view');
        replace(view, h('div', { class: 'panel' }, h('h2', {}, 'Book deleted'),
          h('p', {}, 'Every encrypted file and the record of this book have been removed. Both links are now dead.'),
          h('a', { class: 'btn block', href: '/' }, 'Back to the start')));
        statusEl.hidden = true;
      } catch {
        del.disabled = false;
        del.textContent = 'Delete this book forever';
        toast('Could not delete. Try again.');
      }
    },
  }, 'Delete this book forever');
  confirmText.addEventListener('input', () => (del.disabled = confirmText.value.trim() !== 'DELETE'));

  return h('div', {},
    h('section', { class: 'panel' },
      h('h3', {}, 'The book'),
      text(idx, 'title', touchIndex, { label: 'Title', placeholder: 'For Sam', max: 120, oninput: (v) => ($('#book-title').textContent = v || 'Untitled book') }),
      text(idx, 'subtitle', touchIndex, { label: 'Subtitle (optional)', placeholder: 'a growing collection', max: 160 }),
      h('div', { class: 'grid2' },
        text(initials, 'a', syncInitials, { label: 'Your initial', max: 2 }),
        text(initials, 'b', syncInitials, { label: 'Their initial', max: 2 })),
      h('div', { class: 'hint' }, 'Both initials make the monogram at the top of every page. Leave them empty for a neutral mark.')),
    h('section', { class: 'panel' },
      h('h3', {}, 'Reader link · send this to your partner'),
      copyRow('Copy reader link', linkFor('view', app.keys.V)),
      h('p', { class: 'small' }, 'Anyone with this link can read the book and send answers. It cannot edit.')),
    h('section', { class: 'panel' },
      h('h3', {}, 'Your edit link · keep this private'),
      copyRow('Copy edit link', linkFor('edit', app.keys.E)),
      h('p', { class: 'small' }, 'This is the only key. There is no password reset: if you lose it, the book cannot be recovered by anyone. ',
        h('a', { href: 'privacy' }, 'About privacy'))),
    h('section', { class: 'panel danger' },
      h('h3', {}, 'Danger zone'),
      h('p', {}, 'Deleting removes every letter, photo and answer for good, for you and for your reader. Type DELETE to confirm.'),
      field('Confirmation', confirmText),
      del));
}

function chaptersView() {
  const list = app.index.chapters;
  const move = (i, delta) => {
    const j = i + delta;
    if (j < 0 || j >= list.length) return;
    [list[i], list[j]] = [list[j], list[i]];
    touchIndex();
    render();
  };
  const add = h('button', {
    class: 'btn primary block', type: 'button',
    onclick: async () => {
      add.disabled = true;
      try {
        const id = await createChapter({ title: 'New chapter' });
        go({ chapter: id, sub: 'settings', entry: null });
      } catch (err) {
        add.disabled = false;
        toast(err.code === 'chapter_limit' ? 'This book has reached its chapter limit.' : 'Could not create a chapter. Try again.');
      }
    },
  }, '+ New chapter');
  return h('div', {},
    list.length
      ? list.map((c, i) =>
          h('div', { class: 'list-item' },
            h('div', { class: 'main', onclick: () => go({ chapter: c.id, sub: 'entries', entry: null }) },
              h('span', { class: 't' }, c.title || 'Untitled chapter'),
              h('span', { class: 's' }, [c.date, c.blurb].filter(Boolean).join(' · ') || 'Tap to edit'),
              c.live && c.live > Date.now() ? h('div', { class: 'chips' }, h('span', { class: 'chip warn' }, 'Hidden until ' + shortTime(c.live, localZone()))) : null),
            h('button', { class: 'icon-btn', type: 'button', title: 'Move up', disabled: i === 0, onclick: () => move(i, -1) }, '↑'),
            h('button', { class: 'icon-btn', type: 'button', title: 'Move down', disabled: i === list.length - 1, onclick: () => move(i, 1) }, '↓')))
      : h('div', { class: 'empty' }, 'No chapters yet. A chapter is one occasion: a weekend, a trip, an anniversary.'),
    add,
    h('p', { class: 'muted small center' }, 'Not sure what to write? Try the Ideas tab.'));
}

async function chapterView(id) {
  const ch = await app.chapter(id);
  const meta = app.index.chapters.find((c) => c.id === id);
  if (!ch || !meta) {
    return h('div', { class: 'panel' }, h('p', {}, 'That chapter no longer exists.'),
      h('button', { class: 'btn', type: 'button', onclick: () => go({ chapter: null, entry: null }) }, 'All chapters'));
  }
  const data = ch.data;
  const changed = () => ch.saver.touch();
  const r = app.route;

  if (r.entry) {
    const entry = data.entries.find((e) => e.id === r.entry);
    if (entry) {
      return entryEditor(
        {
          changed,
          photos: app.photos,
          art: app.art,
          addPhoto: async (file) => (await app.addPhoto(file)).id,
          removePhoto: app.removePhoto,
        },
        data,
        entry,
        {
          onBack: () => go({ entry: null }),
          onDelete: () => {
            if (entry.reveal?.photo) app.removePhoto(entry.reveal.photo);
            data.entries = data.entries.filter((e) => e !== entry);
            changed();
            go({ entry: null });
          },
        },
      );
    }
  }

  const preview = h('a', {
    class: 'btn small', target: '_blank', rel: 'noopener',
    href: `read?c=${id}&preview=1${fragmentFor(app.keys)}`,
    onclick: () => { flushAll(); },
  }, 'Preview');
  const sub = (key, label) =>
    h('button', { class: 'subtab' + (r.sub === key ? ' active' : ''), type: 'button', onclick: () => go({ sub: key, entry: null }) }, label);

  let body;
  if (r.sub === 'memories') body = renderMemories(app, data, changed);
  else if (r.sub === 'settings') body = chapterSettings(data, meta, changed);
  else body = entriesView(data, changed);

  return h('div', {},
    h('div', { class: 'crumb' },
      h('button', { class: 'icon-btn', type: 'button', title: 'All chapters', onclick: () => go({ chapter: null, entry: null }) }, '←'),
      h('h2', {}, data.title || 'Untitled chapter'),
      preview),
    h('div', { class: 'subtabs' }, sub('entries', `Entries (${data.entries.length})`), sub('memories', `Memories (${data.memories.length})`), sub('settings', 'Settings')),
    body);
}

function entriesView(data, changed) {
  const tz = data.builder.tz || localZone();
  const sorted = data.entries.slice().sort((a, b) => a.time - b.time);

  const addEntry = (day) => {
    const inDay = sorted.filter((e) => e.day === day);
    const last = inDay[inDay.length - 1] || sorted[sorted.length - 1];
    let time;
    if (last) time = last.time + 3 * 3600000;
    else {
      const d = new Date(Date.now() + 86400000);
      d.setHours(9, 0, 0, 0);
      time = d.getTime();
    }
    const entry = { id: randomId(8), day, time, body: '' };
    data.entries.push(entry);
    changed();
    go({ entry: entry.id });
  };

  const dayEditor = h('details', { class: 'module' },
    h('summary', {}, h('div', {}, 'Day tabs', h('small', {}, data.dayLabels.join(' · ')))),
    h('div', { class: 'module-body' },
      h('p', { class: 'muted small' }, 'The tabs across the top of the chapter. Each entry sits under one of them.'),
      (() => {
        const labels = data.dayLabels.map((l, i) => ({ label: l, orig: i }));
        const sync = () => {
          // Entries follow their tab when tabs are reordered; a removed tab's entries move to the nearest one.
          data.entries.forEach((e) => {
            const at = labels.findIndex((l) => l.orig === e.day);
            e.day = at === -1 ? Math.max(0, Math.min(e.day, labels.length - 1)) : at;
          });
          labels.forEach((l, i) => { l.orig = i; });
          data.dayLabels = labels.map((l) => l.label.trim() || 'Day');
          changed();
        };
        return rows(labels, sync, {
          itemLabel: 'Tab', addLabel: 'Add a day', min: 1, max: 14,
          newItem: () => ({ label: 'Day ' + (labels.length + 1), orig: -1 }),
          renderRow: (l) => text(l, 'label', sync, { max: 30 }),
        });
      })(),
      h('button', { class: 'btn small ghost', type: 'button', onclick: render }, 'Done')));

  return h('div', {},
    dayEditor,
    data.dayLabels.map((label, day) => {
      const list = sorted.filter((e) => e.day === day);
      return [
        h('div', { class: 'day-h' }, h('span', {}, label),
          h('button', { class: 'btn small', type: 'button', onclick: () => addEntry(day) }, '+ Add entry')),
        list.length
          ? list.map((e) =>
              h('div', { class: 'list-item' },
                h('div', { class: 'main', onclick: () => go({ entry: e.id }) },
                  h('span', { class: 't' }, entrySummary(e)),
                  h('span', { class: 's' }, shortTime(e.time, tz)),
                  h('div', { class: 'chips' }, entryModules(e).map((m) => h('span', { class: 'chip' }, m)))),
                h('button', { class: 'icon-btn', type: 'button', title: 'Edit', onclick: () => go({ entry: e.id }) }, '›')))
          : h('div', { class: 'muted small' }, 'Nothing on this day yet.'),
      ];
    }),
    h('p', { class: 'muted small', style: 'margin-top:1.4rem' }, `Times are shown in ${tz.replace(/_/g, ' ')}. Your reader sees them in their own phone’s time zone.`));
}

function chapterSettings(data, meta, changed) {
  const both = () => { changed(); touchIndex(); };
  const coverImg = h('img', { class: 'thumb', alt: '', hidden: !meta.coverPhoto });
  if (meta.coverPhoto) app.photos.url(meta.coverPhoto).then((u) => (coverImg.src = u), () => {});
  const coverStatus = h('span', { class: 'muted small' });
  const coverInput = h('input', {
    type: 'file', accept: 'image/*', hidden: true,
    onchange: async () => {
      const file = coverInput.files[0];
      coverInput.value = '';
      if (!file) return;
      coverStatus.textContent = 'Encrypting and uploading…';
      try {
        const old = meta.coverPhoto;
        meta.coverPhoto = (await app.addPhoto(file)).id;
        app.removePhoto(old);
        touchIndex();
        render();
      } catch (err) {
        coverStatus.textContent = err.message || 'Could not add that photo.';
      }
    },
  });

  return h('div', {},
    h('section', { class: 'panel' },
      h('h3', {}, 'This chapter'),
      text(data, 'title', both, { label: 'Title', max: 120, oninput: (v) => { meta.title = v; } }),
      text(data, 'subtitle', changed, { label: 'Line under the title (optional)', placeholder: 'three nights', max: 160 }),
      text(data, 'footer', changed, { label: 'Footer (optional)', placeholder: 'For you', max: 160 })),
    h('section', { class: 'panel' },
      h('h3', {}, 'On the home page'),
      text(meta, 'date', touchIndex, { label: 'Date line (optional)', placeholder: 'December 2026', max: 60 }),
      area(meta, 'blurb', touchIndex, { label: 'One line about it (optional)', rows: 2, max: 300 }),
      h('div', { class: 'f' },
        h('div', { class: 'f-label' }, 'Cover photo (optional)'),
        h('div', { class: 'row' }, coverImg,
          h('button', { class: 'btn small', type: 'button', onclick: () => coverInput.click() }, meta.coverPhoto ? 'Replace' : 'Choose photo'),
          meta.coverPhoto
            ? h('button', { class: 'btn small ghost', type: 'button', onclick: () => { app.removePhoto(meta.coverPhoto); meta.coverPhoto = null; touchIndex(); render(); } }, 'Remove')
            : null,
          coverStatus),
        coverInput),
      timeField({
        label: 'Hide this chapter from the reader until (optional)', value: meta.live, prefs: data.builder, optional: true,
        onChange: (ms) => { meta.live = ms; touchIndex(); }, onPrefs: changed,
      })),
    h('section', { class: 'panel' },
      h('h3', {}, 'Sass lines'),
      lines(data, 'sass', changed, { label: 'Shown when they tap something still sealed, one per row', rows: 4 })),
    h('section', { class: 'panel danger' },
      h('h3', {}, 'Delete chapter'),
      h('p', {}, 'Removes this chapter, its photos and any answers your reader sent for it.'),
      confirmButton('Delete this chapter', 'Tap again to delete it for good', async () => {
        try {
          await removeChapter(data.id);
          go({ chapter: null, entry: null });
          toast('Chapter deleted.');
        } catch {
          toast('Could not delete. Try again.');
        }
      }, 'btn bad block')));
}

// ---- boot -------------------------------------------------------------------

function fatal(title, detail, link = true) {
  $('#shell').hidden = true;
  replace($('#fatal'), h('div', { class: 'panel' }, h('h2', {}, title), h('p', {}, detail),
    link ? h('a', { class: 'btn block', href: '/' }, 'Go to the start page') : null));
  $('#fatal').hidden = false;
}

async function main() {
  const session = await openSession('edit');
  if (session.error === 'reader-link') {
    return fatal('This is a reader link', 'Reader links can open a book but cannot edit it. Use your edit link here.');
  }
  if (session.error) {
    return fatal('Open your edit link', 'The builder needs the private edit link you were given when you created your book.');
  }
  app.keys = session.keys;
  app.photos = createPhotoCache(app.keys, 60);

  let loaded;
  try {
    loaded = await loadIndex(app.keys);
  } catch {
    return fatal('Could not load your book', 'Check your connection and reload the page.', false);
  }
  if (!loaded) return fatal('There is no book at this link', 'It may have been deleted, or the link may be incomplete.');
  app.index = loaded.index;
  indexSaver = makeSaver(
    (rev) => saveIndex(app.keys, app.index, rev),
    async () => {
      const fresh = await loadIndex(app.keys);
      if (fresh) { app.index = fresh.index; indexSaver.rev = fresh.rev; }
    },
    loaded.rev,
  );
  app.art = await fetch('assets/art.json').then((r) => (r.ok ? r.json() : {})).then(Object.keys).catch(() => []);

  document.querySelectorAll('.tab').forEach((t) =>
    t.addEventListener('click', () => go({ tab: t.dataset.tab, chapter: null, entry: null })));
  readRoute();
  $('#shell').hidden = false;
  paintStatus();
  // A brand-new book starts on the Book tab so the title and links come first.
  if (!app.index.title && !app.index.chapters.length && !location.search) go({ tab: 'book' }, { replaceState: true });
  else render();
}

main();
