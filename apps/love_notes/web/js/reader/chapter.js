// The chapter engine: timed letters, the interactive modules, memories and the map.
// Ported from reference-engine/assets/engine.js. Look, feel and behaviour are the
// reference's; what changed is where data comes from (decrypted objects, photo ids),
// the clock (server-corrected), and that answers and progress are sent back encrypted.
//
// Rendering rule: every piece of author or reader text goes through esc(). The only
// markup that is not escaped is the built-in drawing library (art.json).

import { preparePhoto } from '../photos.js';
import { debounce, esc, fmtClock } from '../util.js';
import { emojiBurst, fireworks } from './effects.js';
import { geoLoaded, initMapGestures, loadGeo, mapHtml } from './map.js';
import { markSVG } from './mark.js';

// ctx: { root, ch, art, sid, preview, now, photos, initials, canSend, send }
//   now()                      server-corrected epoch ms
//   send(entryId, payload, o)  encrypts and uploads a response; rejects on failure
export function startChapter(ctx) {
  const root = ctx.root;
  const CH = ctx.ch;
  const UNLOCK_ALL = !!ctx.preview;
  const LETTERS = CH.entries;
  const DAY_LABELS = CH.dayLabels;
  const SASS = CH.sass;
  const ART = ctx.art || {};
  const MEMORIES = CH.memories;
  const now = ctx.now;
  const photos = ctx.photos;
  const byId = (id) => LETTERS.find((x) => x.id === id);

  // ===========================================================================
  // MEMORY RELEASE SCHEDULE
  // Memories unlock in batches alongside the letters. The assignment is shuffled
  // but seeded, so it is identical on every device and never reshuffles.
  // ===========================================================================
  const FIRST_BATCH = CH.memoryRelease.firstBatch || 0;
  const MEM_SEED = CH.memoryRelease.seed || 1;

  function seededOrder(n, seed) {
    let s = seed >>> 0;
    const rnd = () => {
      s |= 0; s = (s + 0x6d2b79f5) | 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const arr = Array.from({ length: n }, (_, i) => i);
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(rnd() * (i + 1));
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }
    return arr;
  }

  // batches[k] = memory indices released with LETTERS[k]
  function buildBatches() {
    const pinned = []; // `newest` memories arrive with the final letter
    MEMORIES.forEach((m, i) => { if (m.newest) pinned.push(i); });
    const pool = seededOrder(MEMORIES.length, MEM_SEED).filter((i) => pinned.indexOf(i) === -1);
    if (LETTERS.length <= 1) return [pool.concat(pinned)];
    const batches = [pool.slice(0, FIRST_BATCH)];
    const rest = pool.slice(FIRST_BATCH);
    const slots = LETTERS.length - 1;
    const base = Math.floor(rest.length / slots);
    const extra = rest.length % slots;
    let p = 0;
    for (let k = 0; k < slots; k++) {
      const size = base + (k < extra ? 1 : 0);
      batches.push(rest.slice(p, p + size));
      p += size;
    }
    if (pinned.length) batches[batches.length - 1] = batches[batches.length - 1].concat(pinned);
    return batches;
  }
  const MEM_BATCHES = buildBatches();

  // indices visible right now, newest batch first
  function unlockedMemories() {
    if (!LETTERS.length) return MEM_BATCHES[0].slice();
    const t = now();
    const out = [];
    for (let k = LETTERS.length - 1; k >= 0; k--) {
      if (UNLOCK_ALL || t >= LETTERS[k].time) out.push(...MEM_BATCHES[k]);
    }
    return out;
  }

  // ===========================================================================
  // STATE (this device only; namespaced by book and chapter)
  // ===========================================================================
  let openedIds = [];
  let openedAt = {}; // entryId -> when it was opened
  let activeDay = 0;
  let memOpen = false;
  let memOrder = [];
  let mapOpen = false;
  let seenMemCount = 0;
  const quizState = {};  // entryId -> { wrong: [optionId], solved }
  const chState = {};    // entryId -> { result: 'right'|'wrong'|'timeout', value }
  const chDeadline = {}; // entryId -> when the countdown expires
  const chInput = {};    // entryId -> current typed value
  let chTicker = null;
  const vowState = {};   // entryId -> { index: name guessed }
  const revState = {};   // entryId -> { start, done, grade, secs, tries }
  let revTicker = null;
  const formState = {};  // entryId -> { fieldKey: value }
  const holdState = {};  // entryId -> true once revealed
  const guessState = {}; // entryId -> { index: 1 }
  const photoState = {}; // entryId -> { id, at }: the photo sent back for a photo request
  const photoBusy = {};  // entryId -> status text while a photo is being prepared or sent
  const photoErr = {};   // entryId -> last error message
  let uploadingNow = 0;  // suppress background re-render while a photo is on its way
  let cdTicker = null;
  let holdingNow = false; // suppress background re-render while a hold is in progress
  const collapsedIds = new Set();
  let sentText = {};      // entryId -> the answers text last delivered
  const sendStatus = {};  // entryId -> 'sending' | 'failed'
  const sendTimers = {};
  let progressSent = '';
  let stopped = false;

  const K = (key) => `${key}:${ctx.sid}:${CH.id}`;
  const store = {
    get(key) { try { return window.localStorage.getItem(K(key)); } catch { return null; } },
    set(key, value) { try { window.localStorage.setItem(K(key), value); } catch { /* storage unavailable */ } },
  };
  const readJson = (key, fallback) => {
    try { const v = store.get(key); return v ? JSON.parse(v) : fallback; } catch { return fallback; }
  };

  function loadState() {
    const opened = readJson('al-opened', []);
    openedIds = Array.isArray(opened) ? opened.filter((id) => byId(id)) : [];
    openedAt = readJson('al-opened-at', {}) || {};
    seenMemCount = parseInt(store.get('al-seen-mem') || '0', 10) || 0;
    Object.assign(quizState, readJson('al-quiz', {}));
    Object.assign(chState, readJson('al-ch', {}));
    Object.assign(vowState, readJson('al-vow', {}));
    Object.assign(revState, readJson('al-rev', {}));
    Object.assign(formState, readJson('al-form', {}));
    Object.assign(holdState, readJson('al-hold', {}));
    Object.assign(guessState, readJson('al-guess', {}));
    Object.assign(photoState, readJson('al-photo', {}));
    sentText = readJson('al-sent', {}) || {};
    progressSent = store.get('al-progress-sent') || '';
  }

  function resetAll() {
    openedIds = []; openedAt = {}; seenMemCount = 0; sentText = {}; progressSent = '';
    [quizState, chState, chDeadline, chInput, vowState, revState, formState, holdState, guessState, photoState, photoErr, sendStatus]
      .forEach((o) => Object.keys(o).forEach((k) => delete o[k]));
    try {
      const doomed = [];
      const suffix = `:${ctx.sid}:${CH.id}`;
      for (let i = 0; i < window.localStorage.length; i++) {
        const k = window.localStorage.key(i);
        if (k && k.indexOf('al-') === 0 && k.endsWith(suffix)) doomed.push(k);
      }
      doomed.forEach((k) => window.localStorage.removeItem(k));
    } catch { /* storage unavailable */ }
    collapsedIds.clear();
    if (chTicker) { clearInterval(chTicker); chTicker = null; }
    if (revTicker) { clearInterval(revTicker); revTicker = null; }
    memOpen = false; mapOpen = false; activeDay = 0;
    render();
    showToast('Wiped. Fresh start.');
  }

  // ===========================================================================
  // ANSWERS AND PROGRESS, sent back encrypted for the author
  // ===========================================================================
  function answerPayload(L) {
    const state = {};
    if (quizState[L.id]) state.quiz = quizState[L.id];
    if (chState[L.id]) state.challenge = chState[L.id];
    if (vowState[L.id]) state.vows = vowState[L.id];
    if (revState[L.id] && revState[L.id].done) state.reveal = revState[L.id];
    if (formState[L.id]) state.form = formState[L.id];
    if (holdState[L.id]) state.hold = true;
    if (guessState[L.id]) state.guesses = guessState[L.id];
    const payload = { v: 1, entryId: L.id, at: now(), text: shareTextFor(L), state };
    if (L.photoAsk && photoState[L.id]) payload.photo = photoState[L.id].id;
    return payload;
  }

  function sendLabel(id) {
    const L = byId(id);
    if (sendStatus[id] === 'sending') return 'Sending…';
    if (sendStatus[id] === 'failed') return 'Could not send. Tap to retry';
    if (L && sentText[id] && sentText[id] === shareTextFor(L)) return 'Sent';
    return sentText[id] ? 'Send again' : 'Send';
  }

  function paintSend(id) {
    const btn = root.querySelector(`[data-send="${id}"]`);
    if (!btn) return;
    btn.textContent = sendLabel(id);
    btn.classList.toggle('done', btn.textContent === 'Sent');
    btn.classList.toggle('failed', sendStatus[id] === 'failed');
  }

  async function sendNow(L, opts) {
    if (!ctx.canSend || !L) return;
    clearTimeout(sendTimers[L.id]);
    delete sendTimers[L.id];
    const payload = answerPayload(L);
    if (!payload.text) return;
    sendStatus[L.id] = 'sending';
    paintSend(L.id);
    try {
      await ctx.send(L.id, payload, opts);
      delete sendStatus[L.id];
      sentText[L.id] = payload.text;
      store.set('al-sent', JSON.stringify(sentText));
    } catch {
      sendStatus[L.id] = 'failed';
    }
    paintSend(L.id);
  }

  function queueSend(L, ms) {
    if (!ctx.canSend || !L) return;
    clearTimeout(sendTimers[L.id]);
    sendTimers[L.id] = setTimeout(() => sendNow(L), ms);
  }

  async function sendProgress(opts) {
    if (!ctx.canSend) return;
    const snapshot = JSON.stringify(openedAt);
    if (snapshot === '{}' || snapshot === progressSent) return;
    try {
      await ctx.send('_progress', { v: 1, opened: openedAt }, opts);
      progressSent = snapshot;
      store.set('al-progress-sent', snapshot);
    } catch { /* retried on the next open or visit */ }
  }
  const queueProgress = debounce(() => sendProgress(), 5000);

  // Leaving the page: deliver whatever is still waiting on a timer.
  function flushPending() {
    Object.keys(sendTimers).forEach((id) => sendNow(byId(id), { keepalive: true }));
    if (queueProgress.pending()) {
      queueProgress.cancel();
      sendProgress({ keepalive: true });
    }
  }

  // ===========================================================================
  // RENDER
  // ===========================================================================
  function lockIcoSVG() {
    return `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="#9b93ab" stroke-width="1.8">
      <rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/></svg>`;
  }

  function envIcoSVG() {
    return `<svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="#fff" stroke-width="1.8">
      <rect x="3" y="5" width="18" height="14" rx="3"/><path d="M3 8l9 6 9-6"/></svg>`;
  }

  function letterCard(L) {
    const t = now();
    const isOpened = openedIds.indexOf(L.id) !== -1;
    const isAvailable = UNLOCK_ALL || t >= L.time;
    const isExpired = !UNLOCK_ALL && L.expiresAt && t >= L.expiresAt && !isOpened;

    if (isExpired) {
      return `<div class="al-env expired">
        <div class="al-lock-ico">${lockIcoSVG()}</div>
        <div>
          <span class="al-locked-time">Gone.</span>
          <span class="al-locked-sub">${esc(L.expiredNote || 'This one only existed for a little while.')}</span>
        </div>
      </div>`;
    }
    if (!isAvailable) {
      return `<div class="al-env locked">
        <div class="al-lock-ico">${lockIcoSVG()}</div>
        <div>
          <span class="al-locked-time">Sealed until ${fmtClock(L.time)}</span>
          <span class="al-locked-sub">${esc(DAY_LABELS[L.day])}</span>
        </div>
      </div>`;
    }
    if (!isOpened) {
      const urgent = L.expiresAt && !UNLOCK_ALL;
      // Have the mystery photo decrypted before the clock starts.
      if (L.reveal) photos.url(L.reveal.photo).catch(() => {});
      return `<div class="al-env unopened ${urgent ? 'urgent' : ''}" data-letter="${L.id}">
        <div class="al-mini-mark">${envIcoSVG()}</div>
        <div>
          <span class="al-open-title">${esc(L.arrivedLabel || 'A letter has arrived')}</span>
          <span class="al-tap-hint">${urgent ? 'Open it before ' + fmtClock(L.expiresAt) : 'Tap to open'}</span>
        </div>
      </div>`;
    }
    const bulletsHtml = L.bullets ? `<ul class="al-bullets">${L.bullets.map((b) => `<li>${esc(b)}</li>`).join('')}</ul>` : '';
    // Drawings come only from the built-in library, never from the chapter.
    const artHtml = L.art && Object.hasOwn(ART, L.art) ? `<div class="al-art">${ART[L.art]}</div>` : '';
    return `<div class="al-env opened ${collapsedIds.has(L.id) ? 'collapsed' : ''}" data-toggle="${L.id}">
      <div class="al-opened-head">
        <span class="al-open-title">${fmtClock(L.time)}</span>
        <svg class="al-chev" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2"><path d="M6 9l6 6 6-6"/></svg>
      </div>
      ${artHtml}
      ${L.body ? `<div class="al-body-text">${esc(L.body)}</div>` : ''}
      ${bulletsHtml}
      ${L.outro ? `<div class="al-body-text al-outro">${esc(L.outro)}</div>` : ''}
      ${L.hold ? renderHold(L) : ''}
      ${L.photoAsk ? renderPhotoAsk(L) : ''}
      ${L.form ? renderForm(L) : ''}
      ${L.quiz ? renderQuiz(L) : ''}
      ${L.vows ? renderVows(L) : ''}
      ${L.reveal ? renderReveal(L) : ''}
      ${L.challenge ? renderChallenge(L) : ''}
      ${L.countdown ? renderCountdown(L) : ''}
      ${L.guesses ? renderGuesses(L) : ''}
      ${renderShare(L)}
    </div>`;
  }

  function render() {
    if (stopped) return;
    const t = now();
    // remember where the memory carousel was, so a re-render doesn't reset it
    let memScrollIdx = null;
    const prevScroller = root.querySelector('#al-mem-scroll');
    if (prevScroller && prevScroller.clientWidth) {
      memScrollIdx = Math.round(prevScroller.scrollLeft / prevScroller.clientWidth);
    }

    const tabsHtml = DAY_LABELS.map((lbl, i) => {
      const hasAvailable = LETTERS.some((L) => L.day === i && (UNLOCK_ALL || t >= L.time) && openedIds.indexOf(L.id) === -1);
      return `<button class="al-day-tab ${i === activeDay ? 'active' : ''}" data-day="${i}">${esc(Array.from(lbl).slice(0, 3).join(''))}${hasAvailable ? '<span class="al-dot"></span>' : ''}</button>`;
    }).join('');

    const lettersHtml = LETTERS.filter((L) => L.day === activeDay).map(letterCard).join('');
    const unlocked = MEMORIES.length ? unlockedMemories().length : 0;
    const fresh = unlocked - seenMemCount;

    root.innerHTML = `
      <div class="al-hero">
        <div class="al-mark-wrap">${markSVG(96, ctx.initials)}</div>
        <h1>${esc(CH.title)}</h1>
        ${CH.subtitle ? `<div class="al-range">${esc(CH.subtitle)}</div>` : ''}
      </div>
      <div class="al-route">
        <div class="al-days">${tabsHtml}</div>
        <div class="al-day-label">${esc(DAY_LABELS[activeDay])}</div>
        <div class="al-letters">${lettersHtml}</div>
        ${nextUpHtml()}
      </div>
      <div class="al-footer">
        ${esc(CH.footer)}
        ${UNLOCK_ALL ? `<span class="al-preview-note">Preview: everything is unlocked and nothing is sent.</span>
          <span class="al-reset" id="al-reset-btn">reset preview</span>` : ''}
      </div>
      ${MEMORIES.length ? `<button class="al-fab" id="al-mem-tab">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="M21 15l-5-5L5 21"/></svg>
        Memories
        ${unlocked > 0 && fresh > 0 ? `<span class="al-mem-badge">+${fresh}</span>` : ''}
      </button>` : ''}
      ${memOpen ? memHtml() : ''}
    `;
    wire(memScrollIdx);
    photos.observe(root);
  }

  function wire(memScrollIdx) {
    const all = (sel) => root.querySelectorAll(sel);

    all('.al-day-tab').forEach((btn) => {
      btn.addEventListener('click', () => { activeDay = parseInt(btn.dataset.day, 10); render(); });
    });
    all('.al-env.unopened').forEach((el) => el.addEventListener('click', () => openLetter(el.dataset.letter)));
    all('.al-env.locked').forEach((el) => el.addEventListener('click', showSass));

    all('.al-quiz-opt').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const L = byId(btn.dataset.quiz);
        if (!L) return;
        const st = quizState[L.id] || (quizState[L.id] = { wrong: [], solved: false });
        if (st.solved) return;
        const pick = btn.dataset.opt;
        if (st.wrong.indexOf(pick) !== -1) return;
        const q = L.quiz;
        if (pick === q.correct) {
          st.solved = true;
          store.set('al-quiz', JSON.stringify(quizState));
          render();
          emojiBurst(root, q.burst || 'kiss', 50);
          sendNow(L);
        } else {
          st.wrong.push(pick);
          store.set('al-quiz', JSON.stringify(quizState));
          render();
          const r = q.reactions && q.reactions[pick];
          if (r && r.burst) emojiBurst(root, r.burst, 34);
        }
      });
    });

    all('.al-ch-input[data-ch]').forEach((inp) => {
      inp.addEventListener('click', (e) => e.stopPropagation());
      inp.addEventListener('input', () => { chInput[inp.dataset.ch] = inp.value; });
      inp.addEventListener('keydown', (e) => {
        e.stopPropagation();
        if (e.key === 'Enter') {
          const L = byId(inp.dataset.ch);
          if (L) settleChallenge(L, inp.value, false);
        }
      });
    });
    all('[data-chgo]').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const L = byId(btn.dataset.chgo);
        const inp = root.querySelector('#al-ch-in-' + btn.dataset.chgo);
        if (L) settleChallenge(L, inp ? inp.value : '', false);
      });
    });
    startChallengeTicker();
    wireHold(); wirePhotoAsk(); wireForm(); wireGuesses(); wireShare(); startCountdownTicker();

    all('.al-vow-btn').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const L = byId(btn.dataset.vow);
        if (!L) return;
        const vi = parseInt(btn.dataset.vi, 10);
        const who = L.vows.names[parseInt(btn.dataset.who, 10)];
        const st = vowState[L.id] || (vowState[L.id] = {});
        if (st[vi] || who === undefined) return;
        st[vi] = who;
        store.set('al-vow', JSON.stringify(vowState));
        render();
        if (L.vows.items[vi].a === who) fireworks(root);
        if (Object.keys(st).length >= L.vows.items.length) sendNow(L);
      });
    });

    all('.al-rev-input').forEach((inp) => {
      inp.addEventListener('click', (e) => e.stopPropagation());
      inp.addEventListener('keydown', (e) => {
        e.stopPropagation();
        if (e.key === 'Enter') {
          const L = byId(inp.dataset.rev);
          if (L) checkReveal(L, inp.value);
        }
      });
    });
    all('[data-revgo]').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const L = byId(btn.dataset.revgo);
        const inp = root.querySelector('#al-rev-in-' + btn.dataset.revgo);
        if (L) checkReveal(L, inp ? inp.value : '');
      });
    });
    startRevealTicker();

    all('.al-env.opened').forEach((el) => {
      el.addEventListener('click', () => {
        const id = el.dataset.toggle;
        if (collapsedIds.has(id)) collapsedIds.delete(id); else collapsedIds.add(id);
        render();
      });
    });

    const memTab = root.querySelector('#al-mem-tab');
    if (memTab) memTab.addEventListener('click', () => {
      memOrder = unlockedMemories();
      memOpen = true;
      seenMemCount = memOrder.length;
      store.set('al-seen-mem', String(seenMemCount));
      render();
    });

    const resetBtn = root.querySelector('#al-reset-btn');
    if (resetBtn) resetBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      e.preventDefault();
      if (resetBtn.dataset.armed === '1') {
        resetAll();
      } else {
        resetBtn.dataset.armed = '1';
        resetBtn.textContent = 'tap again to wipe everything';
        resetBtn.classList.add('armed');
        setTimeout(() => {
          if (!resetBtn.isConnected) return;
          resetBtn.dataset.armed = '0';
          resetBtn.textContent = 'reset preview';
          resetBtn.classList.remove('armed');
        }, 4000);
      }
    });

    if (!memOpen) return;
    const memClose = root.querySelector('#al-mem-close');
    if (memClose) memClose.addEventListener('click', () => { memOpen = false; mapOpen = false; render(); });
    const mapBtn = root.querySelector('#al-map-btn');
    if (mapBtn) mapBtn.addEventListener('click', () => {
      mapOpen = !mapOpen;
      render();
      // The world outline is only downloaded the first time the map is opened.
      if (mapOpen && !geoLoaded()) loadGeo().then(() => { if (mapOpen && memOpen) render(); });
    });
    initMapGestures(root);
    all('.al-pin').forEach((pin) => {
      pin.addEventListener('click', () => {
        const stage = root.querySelector('#al-map-stage');
        if (stage && stage._didMove && stage._didMove()) return;
        const idx = memOrder.indexOf(parseInt(pin.dataset.mi, 10));
        mapOpen = false;
        render();
        requestAnimationFrame(() => {
          const sc = root.querySelector('#al-mem-scroll');
          if (sc && idx >= 0) {
            sc.scrollLeft = idx * sc.clientWidth;
            const c = root.querySelector('#al-mem-counter');
            if (c) c.textContent = idx + 1 + ' / ' + memOrder.length;
          }
        });
      });
    });
    all('.al-mem-card img').forEach((im) => im.addEventListener('click', () => openLightbox(im.dataset.photo)));
    all('.al-mem-info-btn').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const panel = root.querySelector('#al-mi-' + btn.dataset.mi);
        if (panel) {
          panel.classList.toggle('open');
          btn.classList.toggle('active');
        }
      });
    });
    const scroller = root.querySelector('#al-mem-scroll');
    const counter = root.querySelector('#al-mem-counter');
    if (scroller && memScrollIdx) {
      scroller.scrollLeft = memScrollIdx * scroller.clientWidth;
      if (counter) counter.textContent = memScrollIdx + 1 + ' / ' + scroller.children.length;
    }
    if (scroller && counter) {
      scroller.addEventListener('scroll', () => {
        const idx = Math.round(scroller.scrollLeft / scroller.clientWidth) + 1;
        const total = scroller.children.length;
        counter.textContent = Math.min(Math.max(idx, 1), total) + ' / ' + total;
      }, { passive: true });
    }
  }

  // ---------------- MULTIPLE CHOICE ----------------
  function renderQuiz(L) {
    const q = L.quiz;
    const st = quizState[L.id] || { wrong: [], solved: false };
    const opts = q.options.map((o) => {
      let cls = '';
      if (st.solved) cls = o.id === q.correct ? 'right' : 'dim';
      else if (st.wrong.indexOf(o.id) !== -1) cls = 'wrong'; // eliminated, but the answer stays hidden
      const dis = st.solved || st.wrong.indexOf(o.id) !== -1 ? 'disabled' : '';
      return `<button class="al-quiz-opt ${cls}" data-quiz="${L.id}" data-opt="${esc(o.id)}" ${dis}>
        <span class="al-quiz-letter">${esc(o.id)}</span>
        <span>${esc(o.text)}</span>
      </button>`;
    }).join('');
    let feedback = '';
    if (st.solved) {
      feedback = `<div class="al-quiz-feedback right">${esc(q.correctMsg)}</div>`;
    } else if (st.wrong.length) {
      const lastWrong = st.wrong[st.wrong.length - 1];
      const react = q.reactions[lastWrong] && q.reactions[lastWrong].msg ? q.reactions[lastWrong].msg : q.wrongMsg;
      feedback = `<div class="al-quiz-feedback wrong">${esc(react)}<br/><span class="al-quiz-again">Guess again.</span></div>`;
    }
    return `<div class="al-quiz">
      <div class="al-quiz-q">${esc(q.question)}</div>
      <div class="al-quiz-opts">${opts}</div>
      ${feedback}
    </div>`;
  }

  // ---------------- WHO SAID IT ----------------
  function renderVows(L) {
    const st = vowState[L.id] || (vowState[L.id] = {});
    const total = L.vows.items.length;
    const answered = Object.keys(st).length;
    const rightCount = L.vows.items.reduce((n, it, i) => n + (st[i] === it.a ? 1 : 0), 0);

    const rows = L.vows.items.map((it, i) => {
      const g = st[i];
      const state = !g ? '' : g === it.a ? 'right' : 'wrong';
      const btns = L.vows.names.map((who, wi) => {
        let cls = '';
        if (g) cls = who === it.a ? 'is-answer' : who === g ? 'is-miss' : 'is-dim';
        return `<button class="al-vow-btn ${cls}" ${g ? 'disabled' : ''} data-vow="${L.id}" data-vi="${i}" data-who="${wi}">${esc(who)}</button>`;
      }).join('');
      return `<div class="al-vow-row ${state}">
        <div class="al-vow-q">&ldquo;${esc(it.q)}&rdquo;</div>
        <div class="al-vow-btns">${btns}</div>
      </div>`;
    }).join('');

    const score = answered === total ? `<div class="al-vow-score">${rightCount} / ${total}</div>` : '';
    return `<div class="al-vows"><div class="al-vows-inner">${rows}${score}</div></div>`;
  }

  // ---------------- PHOTO REVEAL ----------------
  function gradeFor(L, secs) {
    for (const [lim, g] of L.reveal.grades) { if (secs < lim) return g; }
    return L.reveal.failGrade;
  }

  const revealScale = (elapsed) => Math.max(1, 6 - (elapsed / 20) * 5); // 6x down to 1x over 20 seconds

  function renderReveal(L) {
    const r = L.reveal;
    const st = revState[L.id] || (revState[L.id] = { start: now(), done: false, tries: 0, msg: '' });
    if (!st.start) st.start = now();

    if (st.done) {
      return `<div class="al-rev">
        <div class="al-rev-frame done"><img${photos.attrs(r.photo)} alt=""/></div>
        <div class="al-rev-result">
          <div class="al-rev-grade">${esc(st.grade)}</div>
          <div class="al-rev-secs">${Number(st.secs).toFixed(1)}s</div>
        </div>
        <div class="al-rev-answer">${esc(r.answer)}</div>
      </div>`;
    }

    const el = (now() - st.start) / 1000;
    return `<div class="al-rev">
      <div class="al-rev-frame"><img id="al-rev-img-${L.id}"${photos.attrs(r.photo)} style="transform:scale(${revealScale(el).toFixed(3)})" alt=""/></div>
      <div class="al-rev-timer"><span id="al-rev-t-${L.id}">${el.toFixed(1)}</span>s</div>
      <div class="al-rev-prompt">${esc(r.prompt)}</div>
      ${st.msg ? `<div class="al-rev-msg">${esc(st.msg)}</div>` : ''}
      <div class="al-ch-row">
        <input class="al-ch-input al-rev-input" id="al-rev-in-${L.id}" type="text"
               placeholder="Your guess" autocomplete="off" data-rev="${L.id}"/>
        <button class="al-ch-go" data-revgo="${L.id}">Guess</button>
      </div>
    </div>`;
  }

  function checkReveal(L, value) {
    const r = L.reveal;
    const st = revState[L.id];
    if (!st || st.done) return;
    const v = String(value || '').toLowerCase();
    const hits = r.needAll.map((group) => group.some((w) => v.includes(w)));
    st.tries++;
    if (hits.length && hits.every(Boolean)) {
      st.secs = (now() - st.start) / 1000;
      st.grade = gradeFor(L, st.secs);
      st.done = true;
      st.guess = String(value || '').slice(0, 200);
      store.set('al-rev', JSON.stringify(revState));
      if (revTicker) { clearInterval(revTicker); revTicker = null; }
      render();
      emojiBurst(root, st.grade === 'A' ? 'flowers' : 'leaves', 40);
      fireworks(root);
      sendNow(L);
    } else {
      st.msg = hits.some(Boolean) ? r.partialMsg : r.wrongMsg;
      render();
    }
  }

  function startRevealTicker() {
    if (revTicker) return;
    revTicker = setInterval(() => {
      let live = false;
      LETTERS.forEach((L) => {
        if (!L.reveal) return;
        const st = revState[L.id];
        if (!st || st.done) return;
        if (openedIds.indexOf(L.id) === -1) return;
        live = true;
        const el = (now() - st.start) / 1000;
        const tEl = root.querySelector('#al-rev-t-' + L.id);
        if (tEl) tEl.textContent = el.toFixed(1);
        const im = root.querySelector('#al-rev-img-' + L.id);
        if (im) im.style.transform = 'scale(' + revealScale(el).toFixed(3) + ')';
      });
      if (!live) { clearInterval(revTicker); revTicker = null; }
    }, 100);
  }

  function nextUpHtml() {
    if (UNLOCK_ALL) return '';
    const t = now();
    const upcoming = LETTERS.filter((L) => L.time > t).sort((a, b) => a.time - b.time)[0];
    if (!upcoming) return '';
    const d = new Date(upcoming.time);
    const sameDay = new Date(t).toDateString() === d.toDateString();
    const dayName = sameDay ? 'today' : d.toLocaleDateString(undefined, { weekday: 'long' });
    return `<div class="al-nextup"><span class="al-nextup-dot"></span>Next one arrives ${esc(dayName)} at ${fmtClock(upcoming.time)}</div>`;
  }

  // ---------------- SHARE ANSWERS (send / copy / text) ----------------
  function collectAnswers(L) {
    const lines = [];
    if (L.photoAsk && photoState[L.id]) lines.push('Photo: sent');

    if (L.form) {
      const st = formState[L.id] || {};
      L.form.fields.forEach((fl, i) => {
        const v = st['f' + i];
        if (v === undefined) return;
        let val;
        if (fl.type === 'text') val = v;
        else if (fl.type === 'multi') val = (Array.isArray(v) ? v : []).map((j) => fl.options[j]).join(', ');
        else val = fl.options[v];
        if (val !== undefined && String(val).trim() !== '') lines.push(fl.label + ': ' + val);
      });
    }

    if (L.quiz) {
      const st = quizState[L.id];
      if (st && (st.solved || (st.wrong || []).length)) {
        const pick = st.solved ? L.quiz.correct : st.wrong[st.wrong.length - 1];
        const opt = L.quiz.options.find((o) => o.id === pick);
        lines.push(L.quiz.question);
        lines.push('My answer: ' + (opt ? opt.text : pick) + (st.solved ? ' (got it)' : ' (still guessing)'));
        if ((st.wrong || []).length) lines.push('Wrong guesses: ' + st.wrong.length);
      }
    }

    if (L.challenge) {
      const st = chState[L.id];
      if (st) {
        lines.push(L.challenge.lines.join(' '));
        lines.push('My answer: ' + (st.value || '(ran out of time)'));
        lines.push('Result: ' + (st.result === 'right' ? 'correct' : st.result === 'timeout' ? 'timed out' : 'wrong'));
      }
    }

    if (L.vows) {
      const st = vowState[L.id] || {};
      if (Object.keys(st).length) {
        let right = 0;
        L.vows.items.forEach((it, i) => {
          if (!st[i]) return;
          if (st[i] === it.a) right++;
          lines.push('"' + it.q + '" -> I said ' + st[i] + (st[i] === it.a ? ' (right)' : ' (wrong)'));
        });
        lines.push('Score: ' + right + ' / ' + L.vows.items.length);
      }
    }

    if (L.reveal) {
      const st = revState[L.id];
      if (st && st.done) lines.push('Grade: ' + st.grade + ' in ' + Number(st.secs).toFixed(1) + 's');
    }

    return lines;
  }

  function shareTextFor(L) {
    const sh = L.share || {};
    const lines = collectAnswers(L);
    if (!lines.length) return '';
    const head = sh.heading || (L.form && L.form.title) || 'My answers';
    return head + '\n\n' + lines.join('\n');
  }

  function renderShare(L) {
    if (L.share === false) return '';
    if (!(L.form || L.quiz || L.challenge || L.vows || L.reveal)) return '';
    const txt = shareTextFor(L);
    if (!txt) return '';
    const sh = L.share || {};
    const label = sendLabel(L.id);
    const send = ctx.canSend
      ? `<button class="al-share-send ${label === 'Sent' ? 'done' : ''} ${sendStatus[L.id] === 'failed' ? 'failed' : ''}" data-send="${L.id}">${esc(label)}</button>`
      : '';
    const sms = sh.sms ? `<a class="al-share-sms" href="sms:${esc(sh.sms)}${/iPhone|iPad|Mac/.test(navigator.userAgent) ? '&' : '?'}body=${encodeURIComponent(txt)}">
        <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 11.5a8.4 8.4 0 0 1-8.5 8.5 8.5 8.5 0 0 1-3.8-.9L3 21l1.9-5.7A8.5 8.5 0 1 1 21 11.5z"/></svg>
        Text it to me
      </a>` : '';
    return `<div class="al-share">
      <div class="al-share-note">${esc(sh.instruction || 'Send me these. I want to read every one.')}</div>
      <pre class="al-share-box" id="al-share-${L.id}">${esc(txt)}</pre>
      <div class="al-share-row">
        ${send}
        ${sms}
        <button class="al-share-copy" data-share="${L.id}">Copy my answers</button>
      </div>
    </div>`;
  }

  function wireShare() {
    root.querySelectorAll('[data-send]').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        sendNow(byId(btn.dataset.send));
      });
    });
    root.querySelectorAll('.al-share-copy').forEach((btn) => {
      btn.addEventListener('click', async (e) => {
        e.stopPropagation();
        const L = byId(btn.dataset.share);
        const txt = L ? shareTextFor(L) : '';
        let ok = false;
        try { await navigator.clipboard.writeText(txt); ok = true; } catch { /* try the old way */ }
        if (!ok) {
          try {
            const ta = document.createElement('textarea');
            ta.value = txt;
            ta.style.cssText = 'position:fixed;top:0;left:0;opacity:0';
            document.body.appendChild(ta); ta.focus(); ta.select();
            ok = document.execCommand('copy');
            ta.remove();
          } catch { /* fall through to selection */ }
        }
        if (!ok) {
          // last resort: select the visible block so it can be long-press copied
          const pre = root.querySelector('#al-share-' + btn.dataset.share);
          if (pre) {
            const r = document.createRange(); r.selectNodeContents(pre);
            const s = window.getSelection(); s.removeAllRanges(); s.addRange(r);
          }
          btn.textContent = 'Selected. Hold to copy';
        } else {
          btn.textContent = 'Copied. Now paste it to me.';
        }
        btn.classList.add('done');
        setTimeout(() => { btn.textContent = 'Copy my answers'; btn.classList.remove('done'); }, 3200);
      });
    });
    root.querySelectorAll('.al-share-sms, .al-share-box').forEach((el) => {
      el.addEventListener('click', (e) => e.stopPropagation());
    });
  }

  // ---------------- HOLD TO REVEAL ----------------
  function renderHold(L) {
    const o = L.hold;
    if (holdState[L.id]) {
      return `<div class="al-hold done">
        ${o.caption ? `<div class="al-hold-caption">${esc(o.caption)}</div>` : ''}
        <div class="al-hold-body">${esc(o.reveal)}</div>
      </div>`;
    }
    return `<div class="al-hold">
      ${o.prompt ? `<div class="al-hold-prompt">${esc(o.prompt)}</div>` : ''}
      <button class="al-hold-btn" data-hold="${L.id}">
        <span class="al-hold-fill"></span>
        <span class="al-hold-label">${esc(o.button || 'Press and hold')}</span>
      </button>
      <div class="al-hold-count" id="al-hold-c-${L.id}"></div>
    </div>`;
  }

  // ===========================================================================
  // PHOTO REQUEST: the reader sends a photo back
  // ===========================================================================
  function renderPhotoAsk(L) {
    const o = L.photoAsk;
    const prompt = o.prompt ? `<div class="al-pa-prompt">${esc(o.prompt)}</div>` : '';
    if (!ctx.canSend || !ctx.uploadPhoto) {
      return `<div class="al-pa">${prompt}
        <div class="al-pa-note">Your reader adds their photo here. It arrives in your Answers tab.</div></div>`;
    }
    const st = photoState[L.id];
    const busy = photoBusy[L.id];
    const label = busy || (st ? 'Send a different one' : (o.button || 'Choose a photo'));
    return `<div class="al-pa ${st ? 'done' : ''}">
      ${prompt}
      ${st ? `<div class="al-pa-photo"><img${photos.attrs(st.id)} alt="The photo you sent"/></div>
        <div class="al-pa-thanks">${esc(o.thanks || 'Sent. Only the two of you can see it.')}</div>` : ''}
      <label class="al-pa-btn ${busy ? 'busy' : ''} ${st ? 'again' : ''}">
        <input class="al-pa-input" type="file" accept="image/*" data-photoask="${L.id}"${busy ? ' disabled' : ''}/>
        <span id="al-pa-l-${L.id}">${esc(label)}</span>
      </label>
      ${photoErr[L.id] ? `<div class="al-pa-err">${esc(photoErr[L.id])}</div>` : ''}
    </div>`;
  }

  function wirePhotoAsk() {
    root.querySelectorAll('.al-pa-btn').forEach((label) => {
      label.addEventListener('click', (e) => e.stopPropagation());
    });
    root.querySelectorAll('[data-photoask]').forEach((inp) => {
      inp.addEventListener('change', async () => {
        const L = byId(inp.dataset.photoask);
        const file = inp.files && inp.files[0];
        if (!L || !file || photoBusy[L.id]) return;
        const say = (text) => {
          photoBusy[L.id] = text;
          const el = root.querySelector('#al-pa-l-' + L.id);
          if (el) el.textContent = text;
        };
        delete photoErr[L.id];
        uploadingNow++;
        photoBusy[L.id] = 'Preparing…';
        render();
        let sent = false;
        try {
          // Resized, stripped of metadata and encrypted on this device before it leaves.
          const { blob } = await preparePhoto(file);
          say('Sending…');
          const id = await ctx.uploadPhoto(blob, (p) => say(`Sending… ${Math.round(p * 100)}%`));
          photoState[L.id] = { id, at: now() };
          store.set('al-photo', JSON.stringify(photoState));
          sent = true;
        } catch (err) {
          const own = err && ['decode', 'too-large', 'quota_exceeded', 'photo_limit'].includes(err.code);
          photoErr[L.id] = own && err.message ? err.message : 'Could not send the photo. Check your connection and try again.';
        }
        delete photoBusy[L.id];
        uploadingNow--;
        render();
        if (sent) {
          emojiBurst(root, 'kiss', 36);
          sendNow(L);
        }
      });
    });
  }

  function wireHold() {
    root.querySelectorAll('.al-hold-btn').forEach((btn) => {
      const L = byId(btn.dataset.hold);
      if (!L) return;
      const secs = L.hold.seconds || 5;
      const fill = btn.querySelector('.al-hold-fill');
      const cnt = root.querySelector('#al-hold-c-' + L.id);
      let raf = null, start = 0;
      function tick() {
        const el = (Date.now() - start) / 1000;
        if (fill) fill.style.width = Math.min(100, (el / secs) * 100) + '%';
        if (cnt) cnt.textContent = Math.max(0, secs - el).toFixed(1);
        if (el >= secs) {
          stop(true);
          holdState[L.id] = true;
          store.set('al-hold', JSON.stringify(holdState));
          render();
          emojiBurst(root, L.hold.burst || 'kiss', 44);
          return;
        }
        raf = requestAnimationFrame(tick);
      }
      function begin(e) {
        e.preventDefault(); e.stopPropagation();
        if (raf) return;
        start = Date.now();
        holdingNow = true;
        btn.classList.add('holding');
        raf = requestAnimationFrame(tick);
      }
      function stop(done) {
        if (raf) { cancelAnimationFrame(raf); raf = null; }
        holdingNow = false;
        btn.classList.remove('holding');
        if (!done) {
          if (fill) fill.style.width = '0%';
          if (cnt) cnt.textContent = '';
        }
      }
      btn.addEventListener('pointerdown', (e) => {
        // capture the pointer so a little finger drift does not cancel the hold
        try { btn.setPointerCapture(e.pointerId); } catch { /* synthetic pointer */ }
        begin(e);
      });
      btn.addEventListener('pointerup', () => stop(false));
      btn.addEventListener('pointercancel', () => stop(false));
      btn.addEventListener('contextmenu', (e) => e.preventDefault());
      btn.addEventListener('click', (e) => e.stopPropagation());
    });
  }

  // ---------------- INTAKE FORM ----------------
  function renderForm(L) {
    const f = L.form;
    const st = formState[L.id] || (formState[L.id] = {});
    const fields = f.fields.map((fl, i) => {
      const key = 'f' + i;
      if (fl.type === 'text') {
        return `<div class="al-ff"><div class="al-ff-q">${esc(fl.label)}</div>
          <input class="al-ff-text" data-formtext="${L.id}" data-k="${key}" value="${esc(st[key] || '')}" placeholder="${esc(fl.placeholder)}" autocomplete="off"/></div>`;
      }
      const multi = fl.type === 'multi';
      const chosen = multi ? (Array.isArray(st[key]) ? st[key] : []) : st[key];
      const isOn = (j) => (multi ? chosen.indexOf(j) !== -1 : chosen === j);
      const opts = fl.options.map((o, j) => `
        <button class="al-ff-opt ${isOn(j) ? 'on' : ''}" data-form="${L.id}" data-k="${key}" data-j="${j}"${multi ? ' data-multi="1"' : ''}>
          <span class="al-ff-box">${isOn(j) ? '&#10003;' : ''}</span><span>${esc(o)}</span>
        </button>`).join('');
      return `<div class="al-ff"><div class="al-ff-q">${esc(fl.label)}</div><div class="al-ff-opts">${opts}</div></div>`;
    }).join('');
    const complete = Object.keys(st).length >= f.fields.length;
    return `<div class="al-form">
      <div class="al-form-head">
        <div class="al-form-title">${esc(f.title || 'Intake form')}</div>
        ${f.subtitle ? `<div class="al-form-sub">${esc(f.subtitle)}</div>` : ''}
      </div>
      ${fields}
      ${complete && f.closing ? `<div class="al-form-done">${esc(f.closing)}</div>` : ''}
      ${f.footnote ? `<div class="al-form-foot">${esc(f.footnote)}</div>` : ''}
    </div>`;
  }

  function wireForm() {
    root.querySelectorAll('.al-ff-opt').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const lid = btn.dataset.form, k = btn.dataset.k, j = parseInt(btn.dataset.j, 10);
        const st = formState[lid] || (formState[lid] = {});
        if (btn.dataset.multi) {
          const cur = Array.isArray(st[k]) ? st[k] : [];
          const at = cur.indexOf(j);
          if (at === -1) cur.push(j); else cur.splice(at, 1);
          if (cur.length) st[k] = cur; else delete st[k];
        } else {
          st[k] = j;
        }
        store.set('al-form', JSON.stringify(formState));
        render();
        queueSend(byId(lid), 2000);
      });
    });
    root.querySelectorAll('.al-ff-text').forEach((inp) => {
      inp.addEventListener('click', (e) => e.stopPropagation());
      inp.addEventListener('keydown', (e) => e.stopPropagation());
      inp.addEventListener('input', () => {
        const lid = inp.dataset.formtext;
        const st = formState[lid] || (formState[lid] = {});
        if (inp.value.trim()) st[inp.dataset.k] = inp.value; else delete st[inp.dataset.k];
        store.set('al-form', JSON.stringify(formState));
        // refresh the share preview in place, without a full re-render (keeps focus)
        const L = byId(lid);
        const pre = root.querySelector('#al-share-' + lid);
        if (pre && L) pre.textContent = shareTextFor(L);
        paintSend(lid);
        queueSend(L, 2000);
      });
      // the share block only exists once something is answered
      inp.addEventListener('blur', () => {
        const lid = inp.dataset.formtext;
        const L = byId(lid);
        const card = inp.closest('.al-form');
        // ...and the closing line only once every field has an answer
        const complete = L && L.form && Object.keys(formState[lid] || {}).length >= L.form.fields.length;
        const closingDue = complete && L.form.closing && card && !card.querySelector('.al-form-done');
        if ((!root.querySelector('#al-share-' + lid) && inp.value.trim()) || closingDue) render();
      });
    });
  }

  // ---------------- GUESS THEN REVEAL ----------------
  function renderGuesses(L) {
    const st = guessState[L.id] || (guessState[L.id] = {});
    const shown = Object.keys(st).length;
    const rows = L.guesses.items.map((it, i) => {
      const open = !!st[i];
      return `<div class="al-g ${open ? 'open' : ''}">
        <div class="al-g-n">${i + 1}</div>
        <div class="al-g-main">
          <div class="al-g-q">${esc(it.q)}</div>
          ${open ? `<div class="al-g-a">${esc(it.a)}</div>`
                 : `<button class="al-g-btn" data-guess="${L.id}" data-gi="${i}">${esc(L.guesses.buttonLabel || 'Guess, then tap')}</button>`}
        </div>
      </div>`;
    }).join('');
    return `<div class="al-guesses">
      ${L.guesses.intro ? `<div class="al-g-intro">${esc(L.guesses.intro)}</div>` : ''}
      ${rows}
      ${shown === L.guesses.items.length && L.guesses.closing ? `<div class="al-g-closing">${esc(L.guesses.closing)}</div>` : ''}
    </div>`;
  }

  function wireGuesses() {
    root.querySelectorAll('.al-g-btn').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const st = guessState[btn.dataset.guess] || (guessState[btn.dataset.guess] = {});
        st[btn.dataset.gi] = 1;
        store.set('al-guess', JSON.stringify(guessState));
        render();
      });
    });
  }

  // ---------------- COUNTDOWN ----------------
  function cdParts(ms) {
    const s = Math.floor(Math.max(0, ms) / 1000);
    return { d: Math.floor(s / 86400), h: Math.floor((s % 86400) / 3600), m: Math.floor((s % 3600) / 60), s: s % 60 };
  }

  function renderCountdown(L) {
    const c = L.countdown;
    const left = c.target - now();
    const p = cdParts(left);
    const note = left <= 0 ? c.doneNote : c.note;
    return `<div class="al-cd" id="al-cd-${L.id}" data-target="${c.target}">
      ${c.label ? `<div class="al-cd-label">${esc(c.label)}</div>` : ''}
      <div class="al-cd-row">
        <div class="al-cd-cell"><b data-u="d">${p.d}</b><i>days</i></div>
        <div class="al-cd-cell"><b data-u="h">${p.h}</b><i>hrs</i></div>
        <div class="al-cd-cell"><b data-u="m">${p.m}</b><i>min</i></div>
        <div class="al-cd-cell"><b data-u="s">${p.s}</b><i>sec</i></div>
      </div>
      ${note ? `<div class="al-cd-note">${esc(note)}</div>` : ''}
    </div>`;
  }

  function startCountdownTicker() {
    if (cdTicker) return;
    cdTicker = setInterval(() => {
      const els = root.querySelectorAll('.al-cd');
      if (!els.length) { clearInterval(cdTicker); cdTicker = null; return; }
      els.forEach((el) => {
        const p = cdParts(parseInt(el.dataset.target, 10) - now());
        ['d', 'h', 'm', 's'].forEach((u) => {
          const n = el.querySelector('b[data-u="' + u + '"]');
          if (n) n.textContent = p[u];
        });
      });
    }, 1000);
  }

  // ---------------- TIMED CHALLENGE ----------------
  function renderChallenge(L) {
    const c = L.challenge;
    const st = chState[L.id];
    const lines = `<div class="al-ch-lines">${c.lines.map((l) => `<div>${esc(l)}</div>`).join('')}</div>`;

    if (st) {
      const cls = st.result === 'right' ? 'right' : 'wrong';
      const msg = st.result === 'right' ? c.rightMsg : st.result === 'timeout' ? c.timeoutMsg : c.wrongMsg;
      return `<div class="al-ch">
        ${lines}
        ${st.value ? `<div class="al-ch-your">Your answer: <strong>${esc(st.value)}</strong></div>` : ''}
        <div class="al-ch-verdict ${cls}">${esc(msg)}</div>
      </div>`;
    }

    // live countdown
    if (!chDeadline[L.id]) chDeadline[L.id] = now() + c.seconds * 1000;
    const remaining = chDeadline[L.id] - now();
    const left = Math.max(0, Math.ceil(remaining / 1000));
    const pct = Math.max(0, Math.min(100, (remaining / (c.seconds * 1000)) * 100));

    return `<div class="al-ch">
      ${lines}
      <div class="al-ch-timer ${left <= 3 ? 'urgent' : ''}">
        <div class="al-ch-count">${left}</div>
        <div class="al-ch-bar"><div class="al-ch-bar-fill" style="width:${pct}%"></div></div>
      </div>
      <div class="al-ch-row">
        <input class="al-ch-input" id="al-ch-in-${L.id}" type="text"
               placeholder="Your answer" autocomplete="off" value="${esc(chInput[L.id] || '')}" data-ch="${L.id}"/>
        <button class="al-ch-go" data-chgo="${L.id}">Lock it in</button>
      </div>
    </div>`;
  }

  function normalizeAns(s) {
    return String(s || '').toLowerCase().replace(/[\s,]/g, '').replace(/dollars?$/, '').replace(/^\$/, '').replace(/\.00$/, '');
  }

  function settleChallenge(L, value, timedOut) {
    if (chState[L.id]) return;
    let result = 'timeout';
    if (!timedOut) {
      const norm = normalizeAns(value);
      result = L.challenge.accept.some((a) => normalizeAns(a) === norm) ? 'right' : 'wrong';
    }
    chState[L.id] = { result, value: timedOut ? '' : String(value || '').slice(0, 200) };
    store.set('al-ch', JSON.stringify(chState));
    if (chTicker) { clearInterval(chTicker); chTicker = null; }
    render();
    fireworks(root);
    sendNow(L);
  }

  function startChallengeTicker() {
    if (chTicker) return;
    chTicker = setInterval(() => {
      let anyLive = false;
      LETTERS.forEach((L) => {
        if (!L.challenge || chState[L.id] || !chDeadline[L.id]) return;
        if (openedIds.indexOf(L.id) === -1) return;
        if (now() >= chDeadline[L.id]) settleChallenge(L, '', true);
        else anyLive = true;
      });
      if (!anyLive) { clearInterval(chTicker); chTicker = null; return; }
      // repaint just the countdown, no full re-render
      LETTERS.forEach((L) => {
        if (!L.challenge || chState[L.id] || !chDeadline[L.id]) return;
        const wrap = root.querySelector(`[data-toggle="${L.id}"] .al-ch-timer`);
        if (!wrap) return;
        const remaining = chDeadline[L.id] - now();
        const left = Math.max(0, Math.ceil(remaining / 1000));
        const cnt = wrap.querySelector('.al-ch-count');
        const bar = wrap.querySelector('.al-ch-bar-fill');
        if (cnt) cnt.textContent = left;
        if (bar) bar.style.width = Math.max(0, Math.min(100, (remaining / (L.challenge.seconds * 1000)) * 100)) + '%';
        wrap.classList.toggle('urgent', left <= 3);
      });
    }, 200);
  }

  // ---------------- TOASTS ----------------
  function showToast(text) {
    const old = root.querySelector('.al-toast');
    if (old) old.remove();
    const t = document.createElement('div');
    t.className = 'al-toast';
    t.textContent = text;
    root.appendChild(t);
    setTimeout(() => t.remove(), 2700);
  }

  let lastSassIdx = -1;
  function showSass() {
    let idx;
    do { idx = Math.floor(Math.random() * SASS.length); } while (SASS.length > 1 && idx === lastSassIdx);
    lastSassIdx = idx;
    showToast(SASS[idx]);
  }

  function openLetter(id) {
    if (openedIds.indexOf(id) === -1) {
      openedIds.push(id);
      openedAt[id] = now();
      store.set('al-opened', JSON.stringify(openedIds));
      store.set('al-opened-at', JSON.stringify(openedAt));
      queueProgress();
    }
    render();
    requestAnimationFrame(() => {
      const card = root.querySelector(`.al-env.opened[data-toggle="${id}"]`);
      if (card) card.classList.add('al-revealing');
    });
  }

  // ---------------- MEMORIES ----------------
  function memHtml() {
    const order = memOrder;
    const header = (extra) => `<div class="al-mem-header">
        <span class="al-mem-title">Memories</span>
        ${extra}
        <button class="al-chat-close" id="al-mem-close" aria-label="Close">&times;</button>
      </div>`;
    if (!order.length) {
      return `<div class="al-mem-overlay"><div class="al-mem-panel">
        ${header('')}
        <div class="al-mem-empty">Nothing here yet.<br/><span>Memories arrive with the letters.</span></div>
      </div></div>`;
    }
    const cards = order.map((i) => {
      const M = MEMORIES[i];
      return `<div class="al-mem-card">
        ${M.photo ? `<img${photos.attrs(M.photo)} class="${M.fit === 'full' ? 'full' : ''}" decoding="async" alt=""/>` : ''}
        <div class="al-mem-body">
          <div class="al-mem-title-row">
            <span class="al-mem-card-title">${esc(M.title)}</span>
            ${M.info ? `<button class="al-mem-info-btn" data-mi="${i}">!</button>` : ''}
          </div>
          ${M.date || M.loc ? `<span class="al-mem-date">${esc(M.date)}${M.date && M.loc && M.loc.place ? ' &middot; ' : ''}${M.loc ? esc(M.loc.place) : ''}</span>` : ''}
          <div class="al-mem-text">${esc(M.text)}</div>
          ${M.info ? `<div class="al-mem-info" id="al-mi-${i}"><span class="al-mem-info-label">About this place</span>${esc(M.info)}</div>` : ''}
        </div>
      </div>`;
    }).join('');
    return `<div class="al-mem-overlay"><div class="al-mem-panel">
      ${header(`<span class="al-mem-counter" id="al-mem-counter">1 / ${order.length}</span>
        <button class="al-map-btn ${mapOpen ? 'active' : ''}" id="al-map-btn" title="Map">
          <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 4L3 6v14l6-2 6 2 6-2V4l-6 2-6-2z"/><path d="M9 4v14M15 6v14"/></svg>
        </button>`)}
      ${mapOpen ? mapHtml(order, MEMORIES, esc) : `<div class="al-mem-scroll" id="al-mem-scroll">${cards}</div><div class="al-mem-hint">swipe</div>`}
    </div></div>`;
  }

  function openLightbox(photoId) {
    closeLightbox();
    if (!photoId) return;
    const lb = document.createElement('div');
    lb.className = 'al-lightbox';
    lb.id = 'al-lightbox';
    lb.innerHTML = '<img alt=""/><button class="al-lb-close" aria-label="Close">&times;</button>';
    lb.addEventListener('click', closeLightbox);
    root.appendChild(lb);
    photos.url(photoId).then((u) => { lb.querySelector('img').src = u; }, closeLightbox);
  }
  function closeLightbox() {
    const lb = root.querySelector('#al-lightbox');
    if (lb) lb.remove();
  }

  // ===========================================================================
  // INIT
  // ===========================================================================
  loadState();
  {
    const t = now();
    const nextIdx = LETTERS.findIndex((L) => L.time > t);
    if (!LETTERS.length) activeDay = 0;
    else if (nextIdx === -1) activeDay = LETTERS[LETTERS.length - 1].day;
    else activeDay = LETTERS[Math.max(0, nextIdx - 1)].day;
  }
  render();
  sendProgress(); // anything opened earlier that never reached the author

  // Re-check the clock whenever the page becomes visible again (tab switch, phone
  // unlock, app resume). Mobile browsers suspend timers in the background, so this
  // is what guarantees a stale page catches up instantly.
  const typing = () => {
    const a = document.activeElement;
    return !!a && a.tagName === 'INPUT' && root.contains(a);
  };
  const idle = () => !memOpen && !holdingNow && !uploadingNow && !typing() && !root.querySelector('#al-lightbox');
  const onVisible = () => {
    if (document.hidden) flushPending();
    else if (idle()) render();
  };
  const onWake = () => { if (idle()) render(); };
  document.addEventListener('visibilitychange', onVisible);
  window.addEventListener('focus', onWake);
  window.addEventListener('pageshow', onWake);
  window.addEventListener('pagehide', flushPending);

  // Background refresh flips letters from sealed to arrived. Skipped while an overlay
  // is open or a hold is in progress, so nothing is yanked out from under the reader.
  const refresh = setInterval(() => { if (idle()) render(); }, 15000);

  return {
    destroy() {
      stopped = true;
      flushPending();
      [refresh, chTicker, revTicker, cdTicker].forEach((t) => t && clearInterval(t));
      document.removeEventListener('visibilitychange', onVisible);
      window.removeEventListener('focus', onWake);
      window.removeEventListener('pageshow', onWake);
      window.removeEventListener('pagehide', flushPending);
    },
  };
}
