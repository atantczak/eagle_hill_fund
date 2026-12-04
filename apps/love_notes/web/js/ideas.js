// The idea library: a static set of cards (assets/ideas.json), filterable by module
// and by tone. "Add to chapter" inserts a pre-filled entry with placeholder copy for
// the author to rewrite. Nothing here is generated, and nothing is sent anywhere.

import { randomId } from './crypto.js';
import { h, replace, toast } from './dom.js';

const MODULE_LABELS = {
  text: 'Letter', quiz: 'Multiple choice', challenge: 'Timed challenge', vows: 'Who said it',
  hold: 'Hold to reveal', photoAsk: 'Photo request', guesses: 'Guess then reveal', form: 'Form', expires: 'Expiring entry',
  countdown: 'Countdown', reveal: 'Photo reveal', memories: 'Memories', settings: 'Chapter settings',
};
const TONES = ['sweet', 'funny', 'flirty'];

let library = null;
const filters = { module: '', tone: '' };

async function loadLibrary() {
  if (!library) {
    const res = await fetch('assets/ideas.json');
    library = (await res.json()).cards;
  }
  return library;
}

// Turn a card's template into real entries scheduled after `startAt`.
function buildEntries(card, day, startAt) {
  const templates = card.entries || (card.entry ? [card.entry] : []);
  return templates.map((tpl, i) => {
    const { expiresIn, unlockIn, ...rest } = JSON.parse(JSON.stringify(tpl));
    const time = unlockIn ? Date.now() + unlockIn : startAt + i * 86400000;
    const entry = { ...rest, id: randomId(8), day, time };
    if (expiresIn) entry.expiresAt = time + expiresIn;
    if (entry.countdown && entry.countdown.targetIn) {
      entry.countdown.target = time + entry.countdown.targetIn;
      delete entry.countdown.targetIn;
    }
    return entry;
  });
}

export function renderIdeas(app) {
  const root = h('div');
  const list = h('div');
  const chapters = app.index.chapters;
  const target = h('select', { 'aria-label': 'Chapter to add ideas to' },
    chapters.map((c) => h('option', { value: c.id }, c.title || 'Untitled chapter')));
  if (app.route.chapter && chapters.some((c) => c.id === app.route.chapter)) target.value = app.route.chapter;

  async function ensureChapter() {
    if (target.value) return target.value;
    const id = await app.createChapter({ title: 'New chapter' });
    return id;
  }

  async function add(card, btn) {
    btn.disabled = true;
    try {
      const id = await ensureChapter();
      const ch = await app.chapter(id);
      if (!ch) throw new Error('missing chapter');
      const data = ch.data;
      if (card.goto === 'memories') {
        app.go({ tab: 'chapters', chapter: id, sub: 'memories', entry: null });
        toast('Add the photos here, then caption them.');
        return;
      }
      if (card.sass) {
        data.sass = card.sass.slice();
        ch.saver.touch();
        app.go({ tab: 'chapters', chapter: id, sub: 'settings', entry: null });
        toast('Sass lines added. Make them sound like you.');
        return;
      }
      const sorted = data.entries.slice().sort((a, b) => a.time - b.time);
      const last = sorted[sorted.length - 1];
      let startAt;
      if (last) startAt = last.time + 3 * 3600000;
      else {
        const d = new Date(Date.now() + 86400000);
        d.setHours(9, 0, 0, 0);
        startAt = d.getTime();
      }
      const entries = buildEntries(card, last ? last.day : 0, startAt);
      data.entries.push(...entries);
      ch.saver.touch();
      app.go({ tab: 'chapters', chapter: id, sub: 'entries', entry: entries[0].id });
      toast(entries.length > 1 ? `Added ${entries.length} entries. Rewrite them and set their times.` : 'Added. Rewrite it and set its time.');
    } catch {
      btn.disabled = false;
      toast('Could not add that. Try again.');
    }
  }

  const draw = () => {
    const shown = library.filter(
      (c) => (!filters.module || c.module === filters.module) && (!filters.tone || c.tone.includes(filters.tone)),
    );
    replace(list, shown.length
      ? shown.map((card) => {
          const label = card.goto ? 'Open Memories' : card.sass ? 'Use these lines' : 'Add to chapter';
          const btn = h('button', { class: 'btn small primary', type: 'button', onclick: () => add(card, btn) }, label);
          return h('article', { class: 'idea', dataset: { idea: card.id } },
            h('h3', {}, card.title),
            h('div', { class: 'chips' },
              h('span', { class: 'chip' }, MODULE_LABELS[card.module] || card.module),
              card.tone.map((t) => h('span', { class: 'chip warn' }, t))),
            h('p', { class: 'pitch' }, card.pitch),
            h('ul', {}, card.prompts.map((p) => h('li', {}, p))),
            btn);
        })
      : h('div', { class: 'empty' }, 'Nothing matches those filters.'));
  };

  const chip = (group, value, label) => {
    const btn = h('button', {
      class: 'filter' + (filters[group] === value ? ' active' : ''), type: 'button',
      onclick: () => {
        filters[group] = value;
        btn.parentElement.querySelectorAll('.filter').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        draw();
      },
    }, label);
    return btn;
  };

  replace(root,
    h('div', { class: 'crumb' }, h('h2', {}, 'Ideas')),
    h('p', { class: 'muted small' }, 'Starting points for when you do not know what to write. Each one adds an entry with placeholder words for you to replace with your own.'),
    h('div', { class: 'empty' }, 'Loading…'));

  loadLibrary().then(
    () => {
      const modules = [...new Set(library.map((c) => c.module))];
      replace(root,
        h('div', { class: 'crumb' }, h('h2', {}, 'Ideas')),
        h('p', { class: 'muted small' }, 'Starting points for when you do not know what to write. Each one adds an entry with placeholder words for you to replace with your own.'),
        chapters.length
          ? h('label', { class: 'f' }, h('span', {}, 'Add to'), target)
          : h('p', { class: 'muted small' }, 'You have no chapters yet. Adding an idea will create one.'),
        h('div', { class: 'filters', dataset: { group: 'tone' } }, chip('tone', '', 'Any tone'), TONES.map((t) => chip('tone', t, t[0].toUpperCase() + t.slice(1)))),
        h('div', { class: 'filters', dataset: { group: 'module' } }, chip('module', '', 'All kinds'), modules.map((m) => chip('module', m, MODULE_LABELS[m] || m))),
        list);
      draw();
    },
    () => replace(root, h('div', { class: 'panel' }, h('p', { class: 'error' }, 'Could not load the idea library.'))),
  );
  return root;
}
