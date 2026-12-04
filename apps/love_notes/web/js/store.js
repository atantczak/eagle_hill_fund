// Load and save the book's encrypted objects, and the plaintext shapes they hold
// (SPEC section 12). Everything is encrypted or decrypted here, in the browser.

import * as api from './api.js';
import { openJson, randomId, sealJson } from './crypto.js';

export const ENTRY_ID = /^[A-Za-z0-9_-]{1,32}$/;
export const OBJECT_ID = /^[A-Za-z0-9_-]{8,32}$/;
export const BURSTS = ['kiss', 'flowers', 'tears', 'crying', 'leaves'];

// ---- index -----------------------------------------------------------------

export function emptyIndex() {
  return { v: 1, title: '', subtitle: '', initials: [], chapters: [], updatedAt: Date.now() };
}

export function normalizeIndex(raw) {
  const src = raw && typeof raw === 'object' ? raw : {};
  return {
    v: 1,
    title: str(src.title),
    subtitle: str(src.subtitle),
    initials: arr(src.initials)
      .map((s) => Array.from(str(s).trim())[0] || '')
      .slice(0, 2),
    chapters: arr(src.chapters)
      .filter((c) => c && OBJECT_ID.test(c.id))
      .map((c) => ({
        id: c.id,
        title: str(c.title),
        blurb: str(c.blurb),
        date: str(c.date),
        coverPhoto: OBJECT_ID.test(c.coverPhoto) ? c.coverPhoto : null,
        live: num(c.live),
      })),
    updatedAt: num(src.updatedAt) || 0,
  };
}

// Returns { index, rev, skew } or null when the book has no index (deleted, or a bad link).
export async function loadIndex(keys) {
  const res = await api.fetchData(keys.sid, 'index', { fresh: true });
  if (!res) return null;
  const index = normalizeIndex(await openJson(keys.key, 'index', res.bytes));
  // The unlock clock follows the server, not the device (SPEC 11.3.5). The Date
  // header has one-second resolution, so small differences are noise.
  let skew = 0;
  if (res.serverNow !== null) {
    const diff = res.serverNow - Date.now();
    if (Math.abs(diff) > 5000) skew = diff;
  }
  return { index, rev: res.rev, skew };
}

export async function saveIndex(keys, index, rev) {
  const body = { ...index, v: 1, updatedAt: Date.now() };
  const res = await api.putIndex(keys, await sealJson(keys.key, 'index', body), rev);
  return res.rev;
}

// ---- chapters --------------------------------------------------------------

export function emptyChapter(id = randomId(12)) {
  return {
    v: 1,
    id,
    title: '',
    subtitle: '',
    footer: '',
    dayLabels: ['Day one'],
    sass: ['Not yet.', 'Patience.', 'Nice try.'],
    memoryRelease: { firstBatch: 4, seed: Math.floor(Math.random() * 2 ** 31) },
    entries: [],
    memories: [],
  };
}

const str = (v) => (typeof v === 'string' ? v : v == null ? '' : String(v));
const arr = (v) => (Array.isArray(v) ? v : []);
const num = (v) => {
  if (typeof v === 'string' && v.trim() !== '') {
    const parsed = /^\d+$/.test(v.trim()) ? Number(v) : Date.parse(v);
    return Number.isFinite(parsed) ? parsed : null;
  }
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
};
const obj = (v) => (v && typeof v === 'object' && !Array.isArray(v) ? v : null);
const strs = (v) => arr(v).map(str);
const burst = (v) => (BURSTS.includes(v) ? v : undefined);

function normalizeEntry(raw, dayCount) {
  const e = obj(raw);
  if (!e || !ENTRY_ID.test(e.id) || e.id.startsWith('_')) return null;
  const time = num(e.time);
  if (time === null) return null;
  const out = {
    id: e.id,
    day: Math.min(Math.max(0, Math.trunc(num(e.day) || 0)), Math.max(0, dayCount - 1)),
    time,
  };
  for (const k of ['title', 'body', 'outro', 'arrivedLabel', 'expiredNote', 'art']) {
    if (str(e[k]) !== '') out[k] = str(e[k]);
  }
  if (num(e.expiresAt) !== null) out.expiresAt = num(e.expiresAt);
  if (arr(e.bullets).length) out.bullets = strs(e.bullets);

  const quiz = obj(e.quiz);
  if (quiz && arr(quiz.options).length) {
    const options = arr(quiz.options)
      .filter(obj)
      .map((o, i) => ({ id: /^[A-Za-z0-9]{1,4}$/.test(o.id) ? o.id : String.fromCharCode(65 + i), text: str(o.text) }));
    const reactions = {};
    for (const [k, r] of Object.entries(obj(quiz.reactions) || {})) {
      if (obj(r) && options.some((o) => o.id === k)) reactions[k] = { msg: str(r.msg), burst: burst(r.burst) };
    }
    out.quiz = {
      question: str(quiz.question),
      options,
      correct: str(quiz.correct),
      correctMsg: str(quiz.correctMsg),
      wrongMsg: str(quiz.wrongMsg),
      burst: burst(quiz.burst),
      reactions,
    };
  }

  const ch = obj(e.challenge);
  if (ch) {
    out.challenge = {
      lines: strs(ch.lines),
      seconds: Math.min(Math.max(3, num(ch.seconds) || 15), 600),
      accept: strs(ch.accept),
      rightMsg: str(ch.rightMsg),
      wrongMsg: str(ch.wrongMsg),
      timeoutMsg: str(ch.timeoutMsg),
    };
  }

  const vows = obj(e.vows);
  if (vows && arr(vows.items).length) {
    const names = strs(vows.names).filter((n) => n.trim() !== '').slice(0, 2);
    out.vows = {
      names: names.length === 2 ? names : ['Me', 'You'],
      items: arr(vows.items)
        .filter(obj)
        .map((it) => ({ q: str(it.q), a: str(it.a) })),
    };
  }

  const rev = obj(e.reveal);
  if (rev && OBJECT_ID.test(rev.photo)) {
    out.reveal = {
      photo: rev.photo,
      prompt: str(rev.prompt),
      grades: arr(rev.grades)
        .filter((g) => Array.isArray(g) && num(g[0]) !== null)
        .map((g) => [num(g[0]), str(g[1])]),
      failGrade: str(rev.failGrade) || 'F',
      needAll: arr(rev.needAll)
        .map((group) => strs(group).map((w) => w.toLowerCase().trim()).filter(Boolean))
        .filter((group) => group.length),
      partialMsg: str(rev.partialMsg),
      wrongMsg: str(rev.wrongMsg),
      answer: str(rev.answer),
    };
  }

  const hold = obj(e.hold);
  if (hold) {
    out.hold = {
      prompt: str(hold.prompt),
      button: str(hold.button),
      seconds: Math.min(Math.max(1, num(hold.seconds) || 5), 120),
      caption: str(hold.caption),
      reveal: str(hold.reveal),
      burst: burst(hold.burst),
    };
  }

  const ask = obj(e.photoAsk);
  if (ask) {
    out.photoAsk = { prompt: str(ask.prompt), button: str(ask.button), thanks: str(ask.thanks) };
  }

  const form = obj(e.form);
  if (form && arr(form.fields).length) {
    out.form = {
      title: str(form.title),
      subtitle: str(form.subtitle),
      fields: arr(form.fields)
        .filter(obj)
        .map((f) => ({
          label: str(f.label),
          type: ['single', 'multi', 'text'].includes(f.type) ? f.type : 'text',
          options: strs(f.options),
          placeholder: str(f.placeholder),
        })),
      closing: str(form.closing),
      footnote: str(form.footnote),
    };
  }

  const guesses = obj(e.guesses);
  if (guesses && arr(guesses.items).length) {
    out.guesses = {
      intro: str(guesses.intro),
      buttonLabel: str(guesses.buttonLabel),
      items: arr(guesses.items)
        .filter(obj)
        .map((it) => ({ q: str(it.q), a: str(it.a) })),
      closing: str(guesses.closing),
    };
  }

  const cd = obj(e.countdown);
  if (cd && num(cd.target) !== null) {
    out.countdown = { target: num(cd.target), label: str(cd.label), note: str(cd.note), doneNote: str(cd.doneNote) };
  }

  if (e.share === false) out.share = false;
  else if (obj(e.share)) {
    const sms = str(e.share.sms).replace(/[\s().-]/g, '');
    out.share = { heading: str(e.share.heading), instruction: str(e.share.instruction) };
    if (/^\+?\d{6,15}$/.test(sms)) out.share.sms = sms; // a phone number or nothing
  }
  return out;
}

// Coerce whatever was decrypted into exactly the shape the reader and builder
// expect, so a malformed chapter cannot throw (or inject) at render time.
export function normalizeChapter(raw, id) {
  const src = obj(raw) || {};
  const dayLabels = strs(src.dayLabels).filter((l) => l.trim() !== '');
  if (!dayLabels.length) dayLabels.push('Day one');
  const seen = new Set();
  const entries = arr(src.entries)
    .map((e) => normalizeEntry(e, dayLabels.length))
    .filter((e) => e && !seen.has(e.id) && seen.add(e.id))
    .sort((a, b) => a.time - b.time);
  const release = obj(src.memoryRelease) || {};
  const builder = obj(src.builder) || {};
  const out = {
    v: 1,
    id,
    title: str(src.title),
    subtitle: str(src.subtitle),
    footer: str(src.footer),
    dayLabels,
    sass: strs(src.sass).filter((l) => l.trim() !== ''),
    memoryRelease: {
      firstBatch: Math.max(0, Math.trunc(num(release.firstBatch) || 0)),
      seed: Math.trunc(num(release.seed) || 1),
    },
    entries,
    memories: arr(src.memories)
      .filter(obj)
      .map((m) => {
        const loc = obj(m.loc);
        const mem = {
          title: str(m.title),
          date: str(m.date),
          text: str(m.text),
          photo: OBJECT_ID.test(m.photo) ? m.photo : null,
        };
        if (loc && num(loc.lat) !== null && num(loc.lng) !== null) {
          mem.loc = {
            lat: Math.min(90, Math.max(-90, num(loc.lat))),
            lng: Math.min(180, Math.max(-180, num(loc.lng))),
            place: str(loc.place),
          };
        }
        if (str(m.info) !== '') mem.info = str(m.info);
        if (m.newest === true) mem.newest = true;
        if (m.fit === 'full') mem.fit = 'full';
        return mem;
      }),
  };
  if (str(builder.tz) || str(builder.readerTz)) {
    out.builder = { tz: str(builder.tz), readerTz: str(builder.readerTz) };
  }
  if (!out.sass.length) out.sass = ['Not yet.'];
  return out;
}

export const chapterKey = (chapterId) => 'c/' + chapterId;

// Returns { chapter, rev } or null.
export async function loadChapter(keys, chapterId, { fresh = true } = {}) {
  const res = await api.fetchData(keys.sid, chapterKey(chapterId), { fresh });
  if (!res) return null;
  const raw = await openJson(keys.key, chapterKey(chapterId), res.bytes);
  return { chapter: normalizeChapter(raw, chapterId), rev: res.rev };
}

export async function saveChapter(keys, chapter, rev) {
  const env = await sealJson(keys.key, chapterKey(chapter.id), { ...chapter, v: 1 });
  const res = await api.putChapter(keys, chapter.id, env, rev);
  return res.rev;
}

// ---- responses and progress ------------------------------------------------

export const responseKey = (chapterId, entryId) => `r/${chapterId}.${entryId}`;

export async function sendResponse(keys, chapterId, entryId, payload, opts) {
  const env = await sealJson(keys.key, responseKey(chapterId, entryId), payload);
  return api.putResponse(keys, chapterId, entryId, env, opts);
}

export async function loadResponse(keys, chapterId, entryId) {
  const rel = responseKey(chapterId, entryId);
  const res = await api.fetchData(keys.sid, rel, { fresh: true });
  if (!res) return null;
  return openJson(keys.key, rel, res.bytes);
}
