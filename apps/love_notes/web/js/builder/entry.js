// The entry editor: one form per module type. An entry can combine modules freely,
// exactly as the chapter schema allows (reference-engine/SCHEMA.md).

import { confirmButton, h, replace } from '../dom.js';
import { BURSTS } from '../store.js';
import { area, checkbox, field, lines, number, rows, select, text } from './forms.js';
import { timeField } from './tz.js';

const BURST_OPTIONS = [['', 'Default'], ...BURSTS.map((b) => [b, b[0].toUpperCase() + b.slice(1)])];

export const MODULE_NAMES = {
  quiz: 'Multiple choice',
  challenge: 'Timed challenge',
  vows: 'Who said it',
  reveal: 'Photo reveal',
  hold: 'Hold to reveal',
  photoAsk: 'Photo request',
  form: 'Form',
  guesses: 'Guess then reveal',
  countdown: 'Countdown',
  expires: 'Expires',
};

export function entryModules(entry) {
  const out = [];
  if (entry.body || entry.bullets?.length || entry.outro) out.push('Text');
  for (const k of ['quiz', 'challenge', 'vows', 'reveal', 'hold', 'photoAsk', 'form', 'guesses', 'countdown']) {
    if (entry[k]) out.push(MODULE_NAMES[k]);
  }
  if (entry.art) out.push('Drawing');
  if (entry.expiresAt) out.push('Expires');
  return out;
}

export function entrySummary(entry) {
  const first = (s) => (s || '').split('\n')[0].slice(0, 80);
  return (
    entry.title || first(entry.body) || entry.quiz?.question || entry.form?.title || entry.hold?.prompt ||
    entry.reveal?.prompt || entry.photoAsk?.prompt || first(entry.challenge?.lines?.[0]) || entry.countdown?.label ||
    entry.guesses?.items?.[0]?.q || entry.vows?.items?.[0]?.q || 'Empty entry'
  );
}

// ---- module editors --------------------------------------------------------
// Each returns the nodes for the module body; `c` is the debounced "chapter changed".

function quizEditor(entry, c) {
  const q = entry.quiz;
  const data = q.options.map((o) => ({
    text: o.text,
    correct: o.id === q.correct,
    msg: q.reactions?.[o.id]?.msg || '',
    burst: q.reactions?.[o.id]?.burst || '',
  }));
  const sync = () => {
    if (data.length && !data.some((r) => r.correct)) data[0].correct = true;
    q.options = data.map((r, i) => ({ id: String.fromCharCode(65 + i), text: r.text }));
    q.correct = q.options[data.findIndex((r) => r.correct)]?.id || 'A';
    q.reactions = {};
    data.forEach((r, i) => {
      if (!r.correct && (r.msg || r.burst)) q.reactions[q.options[i].id] = { msg: r.msg, burst: r.burst || undefined };
    });
    c();
  };
  return [
    area(q, 'question', c, { label: 'Question', rows: 2 }),
    h('div', { class: 'f-label' }, 'Choices'),
    rows(data, sync, {
      itemLabel: 'Choice', addLabel: 'Add a choice', min: 2, max: 8,
      newItem: () => ({ text: '', correct: false, msg: '', burst: '' }),
      renderRow: (r, i, redraw) => [
        text(r, 'text', sync, { label: 'Text', max: 300 }),
        h('label', { class: 'check' },
          h('input', {
            type: 'radio', name: 'correct-' + entry.id, checked: r.correct,
            onchange: () => {
              data.forEach((x) => (x.correct = x === r));
              sync();
              redraw();
            },
          }),
          h('span', {}, 'This is the right answer')),
        r.correct ? null : text(r, 'msg', sync, { label: 'What to say if they pick this (optional)', max: 300 }),
        r.correct ? null : select(r, 'burst', sync, BURST_OPTIONS.map(([v, l]) => [v, v ? l : 'None']), { label: 'Emoji burst for this wrong answer' }),
      ],
    }),
    text(q, 'correctMsg', c, { label: 'When they get it right', max: 300 }),
    text(q, 'wrongMsg', c, { label: 'When they get it wrong', hint: 'Used for choices without their own line. They keep guessing.', max: 300 }),
    select(q, 'burst', c, BURST_OPTIONS, { label: 'Emoji burst on the right answer' }),
  ];
}

function challengeEditor(entry, c) {
  const ch = entry.challenge;
  return [
    lines(ch, 'lines', c, { label: 'The question, one line per row', rows: 3 }),
    number(ch, 'seconds', c, { label: 'Seconds on the clock', min: 3, max: 600 }),
    lines(ch, 'accept', c, { label: 'Accepted answers, one per row', hint: 'Case, spaces and a leading $ are ignored.', rows: 3 }),
    text(ch, 'rightMsg', c, { label: 'If they are right', max: 300 }),
    text(ch, 'wrongMsg', c, { label: 'If they are wrong', max: 300 }),
    text(ch, 'timeoutMsg', c, { label: 'If time runs out', max: 300 }),
  ];
}

function vowsEditor(entry, c) {
  const v = entry.vows;
  const names = { a: v.names[0] || 'Me', b: v.names[1] || 'You' };
  const box = h('div');
  const syncNames = () => {
    const old = v.names.slice();
    v.names = [names.a.trim() || 'Me', names.b.trim() || 'You'];
    v.items.forEach((it) => {
      const at = old.indexOf(it.a);
      it.a = v.names[at === -1 ? 0 : at];
    });
    c();
  };
  const draw = () =>
    replace(box,
      rows(v.items, c, {
        itemLabel: 'Line', addLabel: 'Add a line', min: 1, max: 30,
        newItem: () => ({ q: '', a: v.names[0] }),
        renderRow: (it) => [
          area(it, 'q', c, { label: 'The line', rows: 2, max: 600 }),
          select(it, 'a', c, v.names.map((n) => [n, n]), { label: 'Who said it' }),
        ],
      }));
  draw();
  return [
    h('div', { class: 'grid2' },
      text(names, 'a', syncNames, { label: 'First name on the buttons', max: 30 }),
      text(names, 'b', syncNames, { label: 'Second name', max: 30 })),
    h('button', { class: 'btn small ghost', type: 'button', onclick: draw }, 'Apply names to the list below'),
    box,
  ];
}

function photoPicker(ctx, getId, setId, labelText) {
  const img = h('img', { class: 'thumb', alt: '' });
  const status = h('span', { class: 'muted small' });
  const paint = () => {
    const id = getId();
    img.hidden = !id;
    if (id) ctx.photos.url(id).then((u) => (img.src = u), () => (status.textContent = 'Photo missing.'));
  };
  const input = h('input', {
    type: 'file', accept: 'image/*', hidden: true,
    onchange: async () => {
      const file = input.files[0];
      input.value = '';
      if (!file) return;
      status.textContent = 'Encrypting and uploading…';
      try {
        const old = getId();
        const id = await ctx.addPhoto(file);
        setId(id);
        if (old) ctx.removePhoto(old);
        status.textContent = '';
        paint();
      } catch (err) {
        status.textContent = err.message || 'Could not add that photo.';
      }
    },
  });
  paint();
  return h('div', { class: 'f' },
    h('div', { class: 'f-label' }, labelText),
    h('div', { class: 'row' }, img,
      h('button', { class: 'btn small', type: 'button', onclick: () => input.click() }, getId() ? 'Replace photo' : 'Choose photo'),
      status),
    input);
}

function revealEditor(entry, c, ctx) {
  const r = entry.reveal;
  const proxy = {
    needAll: (r.needAll || []).map((g) => g.join(', ')),
    grades: (r.grades || []).map(([s, g]) => `${s}:${g}`).join(', '),
  };
  const syncNeed = () => {
    r.needAll = proxy.needAll.map((line) => line.split(',').map((w) => w.trim().toLowerCase()).filter(Boolean)).filter((g) => g.length);
    c();
  };
  const syncGrades = () => {
    r.grades = proxy.grades.split(',')
      .map((p) => p.split(':').map((s) => s.trim()))
      .filter((p) => p.length === 2 && Number.isFinite(parseFloat(p[0])) && p[1])
      .map((p) => [parseFloat(p[0]), p[1]])
      .sort((a, b) => a[0] - b[0]);
    c();
  };
  return [
    photoPicker(ctx, () => r.photo, (id) => { r.photo = id; c(); }, 'The photo (it zooms out slowly while a clock runs)'),
    text(r, 'prompt', c, { label: 'The question', placeholder: 'What was the occasion?', max: 300 }),
    lines(proxy, 'needAll', syncNeed, {
      label: 'Words a right answer must contain',
      hint: 'One row per required idea; separate alternatives with commas. "ferry, boat" on one row and "wedding, married" on the next means the guess needs one word from each row.',
      rows: 3,
    }),
    text(proxy, 'grades', syncGrades, { label: 'Grades by seconds', hint: 'Under 20 seconds is an A, under 30 a B, and so on.', placeholder: '20:A, 30:B, 40:C, 50:D' }),
    text(r, 'failGrade', c, { label: 'Grade when slower than all of those', max: 20 }),
    text(r, 'partialMsg', c, { label: 'When the guess is partly right', max: 300 }),
    text(r, 'wrongMsg', c, { label: 'When the guess is wrong', max: 300 }),
    area(r, 'answer', c, { label: 'The real answer, shown at the end', rows: 2, max: 1000 }),
  ];
}

function holdEditor(entry, c) {
  const o = entry.hold;
  return [
    text(o, 'prompt', c, { label: 'Line above the button', max: 300 }),
    text(o, 'button', c, { label: 'Button label', placeholder: 'Press and hold', max: 60 }),
    number(o, 'seconds', c, { label: 'Seconds to hold', min: 1, max: 120 }),
    text(o, 'caption', c, { label: 'Caption once it opens (optional)', max: 120 }),
    area(o, 'reveal', c, { label: 'What appears when it opens', rows: 4 }),
    select(o, 'burst', c, BURST_OPTIONS, { label: 'Emoji burst' }),
  ];
}

function photoAskEditor(entry, c) {
  const o = entry.photoAsk;
  return [
    area(o, 'prompt', c, { label: 'What you ask for', rows: 2, max: 600, placeholder: 'Send me a photo of you blowing a kiss.' }),
    text(o, 'button', c, { label: 'Button label', placeholder: 'Choose a photo', max: 60 }),
    text(o, 'thanks', c, { label: 'What they see after sending (optional)', placeholder: 'Got it. Only the two of us can see it.', max: 300 }),
    h('p', { class: 'muted small' }, 'Their photo is encrypted on their phone, like everything else, and appears in your Answers tab. They can replace it with a different one.'),
  ];
}

function formEditor(entry, c) {
  const f = entry.form;
  return [
    text(f, 'title', c, { label: 'Form title', max: 120 }),
    text(f, 'subtitle', c, { label: 'Subtitle (optional)', max: 200 }),
    h('div', { class: 'f-label' }, 'Questions'),
    rows(f.fields, c, {
      itemLabel: 'Question', addLabel: 'Add a question', min: 1, max: 30,
      newItem: () => ({ label: '', type: 'single', options: [], placeholder: '' }),
      renderRow: (fl, i, redraw) => [
        text(fl, 'label', c, { label: 'Question', max: 300 }),
        select(fl, 'type', c, [['single', 'Pick one'], ['multi', 'Pick any'], ['text', 'Free text']], { label: 'Answer type', onchange: redraw }),
        fl.type === 'text'
          ? text(fl, 'placeholder', c, { label: 'Placeholder (optional)', max: 120 })
          : lines(fl, 'options', c, { label: 'Options, one per row', rows: 3 }),
      ],
    }),
    text(f, 'closing', c, { label: 'Shown once every question is answered (optional)', max: 400 }),
    text(f, 'footnote', c, { label: 'Fine print at the bottom (optional)', max: 300 }),
  ];
}

function guessesEditor(entry, c) {
  const g = entry.guesses;
  return [
    text(g, 'intro', c, { label: 'Rules (optional)', max: 400 }),
    text(g, 'buttonLabel', c, { label: 'Button label', placeholder: 'Guess, then tap', max: 60 }),
    rows(g.items, c, {
      itemLabel: 'Question', addLabel: 'Add a question', min: 1, max: 30,
      newItem: () => ({ q: '', a: '' }),
      renderRow: (it) => [
        text(it, 'q', c, { label: 'Question', max: 300 }),
        area(it, 'a', c, { label: 'Your answer, shown after they tap', rows: 2, max: 1000 }),
      ],
    }),
    text(g, 'closing', c, { label: 'Shown after all are revealed (optional)', max: 400 }),
  ];
}

function countdownEditor(entry, c, ctx, chapter) {
  const cd = entry.countdown;
  return [
    timeField({
      label: 'Count down to', value: cd.target, prefs: chapter.builder,
      onChange: (ms) => { if (ms !== null) { cd.target = ms; c(); } }, onPrefs: c,
    }),
    text(cd, 'label', c, { label: 'Label above the clock', placeholder: 'Until you land', max: 120 }),
    text(cd, 'note', c, { label: 'Note under the clock (optional)', max: 300 }),
    text(cd, 'doneNote', c, { label: 'Note once it reaches zero (optional)', max: 300 }),
  ];
}

function expiresEditor(entry, c, ctx, chapter) {
  return [
    timeField({
      label: 'Disappears if not opened by', value: entry.expiresAt, prefs: chapter.builder,
      onChange: (ms) => { if (ms !== null) { entry.expiresAt = ms; c(); } }, onPrefs: c,
      hint: 'Once this passes, an unopened entry is gone for good. It shows red and pulsing while it is live.',
    }),
    text(entry, 'expiredNote', c, { label: 'What they see if they missed it', placeholder: 'This one only existed for a little while.', max: 300 }),
  ];
}

const MODULES = [
  { key: 'quiz', desc: 'A question with choices. Wrong picks never give away the answer.', editor: quizEditor,
    make: () => ({ question: '', options: [{ id: 'A', text: '' }, { id: 'B', text: '' }], correct: 'A', correctMsg: '', wrongMsg: '', reactions: {} }) },
  { key: 'challenge', desc: 'A question against the clock, typed answer.', editor: challengeEditor,
    make: () => ({ lines: [], seconds: 15, accept: [], rightMsg: '', wrongMsg: '', timeoutMsg: '' }) },
  { key: 'vows', desc: 'Lines from your vows, texts or cards; they guess who said each.', editor: vowsEditor,
    make: () => ({ names: ['Me', 'You'], items: [{ q: '', a: 'Me' }] }) },
  { key: 'reveal', desc: 'A photo zooms out while a clock runs. Faster guesses get better grades.', editor: revealEditor,
    make: () => ({ photo: null, prompt: '', grades: [[20, 'A'], [30, 'B'], [40, 'C'], [50, 'D']], failGrade: 'F', needAll: [], partialMsg: 'Warm.', wrongMsg: 'No.', answer: '' }) },
  { key: 'hold', desc: 'They press and hold a button for a few seconds before the text appears.', editor: holdEditor,
    make: () => ({ prompt: '', button: 'Press and hold', seconds: 5, caption: '', reveal: '' }) },
  { key: 'photoAsk', desc: 'Ask them to send a photo back. It arrives in your Answers tab.', editor: photoAskEditor,
    make: () => ({ prompt: '', button: '', thanks: '' }) },
  { key: 'form', desc: 'A fillable form. Their answers come back to your Answers tab.', editor: formEditor,
    make: () => ({ title: '', subtitle: '', fields: [{ label: '', type: 'single', options: [], placeholder: '' }], closing: '', footnote: '' }) },
  { key: 'guesses', desc: 'They guess what you said, tap, and see your real answer.', editor: guessesEditor,
    make: () => ({ intro: '', buttonLabel: '', items: [{ q: '', a: '' }], closing: '' }) },
  { key: 'countdown', desc: 'A live clock ticking down to a moment.', editor: countdownEditor,
    make: (entry) => ({ target: entry.time + 86400000, label: '', note: '', doneNote: '' }) },
  { key: 'expires', desc: 'Open it in time or it is gone.', editor: expiresEditor, flat: true,
    isOn: (entry) => typeof entry.expiresAt === 'number',
    add: (entry) => { entry.expiresAt = entry.time + 3 * 3600000; },
    remove: (entry) => { delete entry.expiresAt; delete entry.expiredNote; } },
];

// ctx: { changed(), photos, art: [names], addPhoto(file) -> id, removePhoto(id) }
export function entryEditor(ctx, chapter, entry, { onBack, onDelete }) {
  const c = ctx.changed;
  chapter.builder = chapter.builder || { tz: '', readerTz: '' };
  const root = h('div');

  const moduleSection = (m) => {
    const details = h('details', { class: 'module' });
    const draw = (open) => {
      const on = m.isOn ? m.isOn(entry) : !!entry[m.key];
      details.open = open ?? details.open;
      replace(details,
        h('summary', {}, h('div', {}, MODULE_NAMES[m.key], h('small', {}, m.desc)),
          h('span', { class: on ? 'on' : 'off' }, on ? 'On' : 'Off')),
        h('div', { class: 'module-body' },
          on
            ? [
                m.editor(entry, c, ctx, chapter),
                h('button', {
                  class: 'btn small bad', type: 'button',
                  onclick: () => {
                    if (m.key === 'reveal' && entry.reveal.photo) ctx.removePhoto(entry.reveal.photo);
                    if (m.remove) m.remove(entry); else delete entry[m.key];
                    c();
                    draw(false);
                  },
                }, 'Remove ' + MODULE_NAMES[m.key].toLowerCase()),
              ]
            : h('button', {
                class: 'btn small', type: 'button',
                onclick: () => {
                  if (m.add) m.add(entry); else entry[m.key] = m.make(entry);
                  c();
                  draw(true);
                },
              }, 'Add ' + MODULE_NAMES[m.key].toLowerCase())));
    };
    draw(false);
    return details;
  };

  const shareSection = () => {
    const state = { hide: entry.share === false, ...(entry.share || {}) };
    const sync = () => {
      if (state.hide) entry.share = false;
      else if (state.heading || state.instruction || state.sms) {
        entry.share = { heading: state.heading || '', instruction: state.instruction || '' };
        if (state.sms) entry.share.sms = state.sms;
      } else delete entry.share;
      c();
    };
    return h('details', { class: 'module' },
      h('summary', {}, h('div', {}, 'Sending answers back',
        h('small', {}, 'Entries with a quiz, challenge, who-said-it, form, photo reveal or photo request send answers to your Answers tab automatically.'))),
      h('div', { class: 'module-body' },
        text(state, 'heading', sync, { label: 'Heading on their answers (optional)', placeholder: 'My answers', max: 120 }),
        text(state, 'instruction', sync, { label: 'Line above their answers (optional)', placeholder: 'Send me these. I want to read every one.', max: 300 }),
        text(state, 'sms', sync, { label: 'Your mobile number, for a "Text it to me" button (optional)', type: 'tel', placeholder: '+15551234567', max: 20,
          hint: 'Stored encrypted inside this chapter, like everything else.' }),
        checkbox(state, 'hide', sync, 'Hide the answers block on this entry')));
  };

  const dayOptions = chapter.dayLabels.map((l, i) => [String(i), l]);
  const dayProxy = { day: String(entry.day) };

  replace(root,
    h('div', { class: 'crumb' },
      h('button', { class: 'icon-btn', type: 'button', title: 'Back to entries', onclick: onBack }, '←'),
      h('h2', {}, 'Entry'),
      confirmButton('Delete', 'Tap again to delete', onDelete)),

    h('section', { class: 'panel' },
      h('h3', {}, 'When'),
      timeField({
        label: 'Unlocks at', value: entry.time, prefs: chapter.builder,
        onChange: (ms) => { if (ms !== null) { entry.time = ms; c(); } }, onPrefs: c,
      }),
      select(dayProxy, 'day', () => { entry.day = parseInt(dayProxy.day, 10) || 0; c(); }, dayOptions,
        { label: 'Shown under', hint: 'The tab this entry sits on. Tabs are named in the chapter’s Entries list.' }),
      text(entry, 'title', c, { label: 'Label (only you see this)', max: 120 }),
      text(entry, 'arrivedLabel', c, { label: 'Text on the sealed card once it arrives (optional)', placeholder: 'A letter has arrived', max: 80 })),

    h('section', { class: 'panel' },
      h('h3', {}, 'Text'),
      area(entry, 'body', c, { label: 'Letter', rows: 8, hint: 'Line breaks are kept.' }),
      lines(entry, 'bullets', c, { label: 'Bullets, one per row (optional)', rows: 3 }),
      area(entry, 'outro', c, { label: 'Closing line after the bullets (optional)', rows: 2 }),
      select(entry, 'art', c, [['', 'None'], ...ctx.art.map((a) => [a, a.replace(/-/g, ' ')])], { label: 'Drawing above the text' })),

    h('h3', { class: 'sub-h' }, 'Interactive parts'),
    MODULES.map(moduleSection),
    shareSection(),
    h('button', { class: 'btn primary block', type: 'button', onclick: onBack }, 'Done'),
  );
  return root;
}
