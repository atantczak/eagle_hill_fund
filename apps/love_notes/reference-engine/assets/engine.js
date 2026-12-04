
(function(){

  // =================================================================
  // CONFIG — write your 13 letters here.
  //   title: short heading shown after she opens it
  //   body:  the letter itself (line breaks are preserved)
  //   time:  D(year, monthIndex(0-based: Aug=7), day, hour24, minute)
  // =================================================================
  // ---- data injected from chapter.json ----
  const CH = window.__CHAPTER__;
  // Preview mode: add ?preview=1 to the URL to unlock everything.
  const UNLOCK_ALL = /[?&]preview=1/.test(location.search);
  const NAMES = CH.names || {};
  const LETTERS = CH.entries || [];
  const DAY_LABELS = CH.dayLabels || [];
  const SASS = CH.sass || [];
  const ART = window.__ART__ || {};
  const MEMORY_IMAGES = {};
  const MEMORIES = CH.memories || [];
  let GEO_WORLD = [], GEO_STATES = [];

  // =================================================================
  // MEMORY RELEASE SCHEDULE
  // Memories unlock in batches alongside the letters: the first letter
  // opens 20, and the remaining 62 are split evenly across letters 2-12.
  // The assignment is shuffled but seeded, so it is identical on every
  // device and never reshuffles between visits.
  // =================================================================
  const FIRST_BATCH = (CH.memoryRelease && CH.memoryRelease.firstBatch) || 0;
  const MEM_SEED = (CH.memoryRelease && CH.memoryRelease.seed) || 1;

  function seededOrder(n, seed){
    let s = seed >>> 0;
    const rnd = () => {
      s |= 0; s = s + 0x6D2B79F5 | 0;
      let t = Math.imul(s ^ s >>> 15, 1 | s);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
    const arr = Array.from({length:n}, (_,i)=>i);
    for (let i = arr.length - 1; i > 0; i--){
      const j = Math.floor(rnd() * (i + 1));
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }
    return arr;
  }

  // batches[k] = array of memory indices released with LETTERS[k]
  function buildBatches(){
    // anything flagged `newest` is pinned to the final letter
    const pinned = [];
    MEMORIES.forEach((m,i)=>{ if (m.newest) pinned.push(i); });
    const pool = seededOrder(MEMORIES.length, MEM_SEED).filter(i => pinned.indexOf(i) === -1);

    const batches = [];
    batches.push(pool.slice(0, FIRST_BATCH));
    const rest = pool.slice(FIRST_BATCH);
    const slots = LETTERS.length - 1;
    const base = Math.floor(rest.length / slots);
    const extra = rest.length % slots;
    let p = 0;
    for (let k = 0; k < slots; k++){
      const size = base + (k < extra ? 1 : 0);
      batches.push(rest.slice(p, p + size));
      p += size;
    }
    if (pinned.length) batches[batches.length - 1] = batches[batches.length - 1].concat(pinned);
    return batches;
  }
  const MEM_BATCHES = buildBatches();

  // indices visible right now, newest batch first
  function unlockedMemories(){
    const now = Date.now();
    const out = [];
    for (let k = LETTERS.length - 1; k >= 0; k--){
      if (UNLOCK_ALL || now >= LETTERS[k].time) out.push(...MEM_BATCHES[k]);
    }
    return out;
  }
  function newestBatchSize(){
    const now = Date.now();
    for (let k = LETTERS.length - 1; k >= 0; k--){
      if (UNLOCK_ALL || now >= LETTERS[k].time) return MEM_BATCHES[k].length;
    }
    return 0;
  }

  // =================================================================
  // STATE
  // =================================================================
  let openedIds = [];
  let activeDay = 0;
  let memOpen = false;
  let memOrder = [];
  let mapOpen = false;
  let seenMemCount = 0;
  const quizState = {}; // letterId -> picked option id
  const chState = {};   // letterId -> { result:'right'|'wrong'|'timeout', value }
  const chDeadline = {};// letterId -> timestamp when the countdown expires
  const chInput = {};   // letterId -> current typed value
  let chTicker = null;
  const vowState = {};  // letterId -> { index: name guessed }  (index -> guess)
  const revState = {};  // letterId -> { start, done, grade, secs, tries }
  let revTicker = null;
  const formState = {};   // letterId -> { fieldId: value }
  const holdState = {};   // letterId -> true once revealed
  const guessState = {};  // letterId -> { idx: 'revealed' }
  let cdTicker = null;
  let holdingNow = false;   // suppress background re-render while she is holding
  const collapsedIds = new Set();

  // Portable storage: uses the artifact storage API when it exists,
  // falls back to browser localStorage everywhere else (e.g. CloudFront).
  const K = (key) => key + ':' + CH.id;

  const store = {
    async get(key){
      try {
        if (window.storage && window.storage.get){
          const r = await window.storage.get(key);
          if (r && r.value != null) return r.value;
        }
      } catch(e){}
      try { return window.localStorage.getItem(key); } catch(e){ return null; }
    },
    async set(key, value){
      try {
        if (window.storage && window.storage.set) await window.storage.set(key, value);
      } catch(e){}
      try { window.localStorage.setItem(key, value); } catch(e){}
    }
  };

  async function loadState(){
    try {
      const v = await store.get(K('al-opened'));
      if (v) openedIds = JSON.parse(v);
    } catch(e){}
    try {
      const v3 = await store.get(K('al-seen-mem'));
      if (v3) seenMemCount = parseInt(v3, 10) || 0;
    } catch(e){}
    try {
      const v4 = await store.get(K('al-quiz'));
      if (v4){
        const parsed = JSON.parse(v4);
        Object.keys(parsed).forEach(k=>{
          const v = parsed[k];
          quizState[k] = (typeof v === 'string')
            ? { wrong: [], solved: false }   // old format, start fresh
            : v;
        });
      }
    } catch(e){}
    try {
      const v5 = await store.get(K('al-ch'));
      if (v5) Object.assign(chState, JSON.parse(v5));
    } catch(e){}
    try {
      const v6 = await store.get(K('al-vow'));
      if (v6) Object.assign(vowState, JSON.parse(v6));
    } catch(e){}
    try {
      const v7 = await store.get(K('al-rev'));
      if (v7) Object.assign(revState, JSON.parse(v7));
    } catch(e){}
    try { const v8 = await store.get(K('al-form'));   if (v8)  Object.assign(formState, JSON.parse(v8)); } catch(e){}
    try { const v9 = await store.get(K('al-hold'));   if (v9)  Object.assign(holdState, JSON.parse(v9)); } catch(e){}
    try { const v10 = await store.get(K('al-guess')); if (v10) Object.assign(guessState, JSON.parse(v10)); } catch(e){}
  }
  async function saveOpened(){
    await store.set(K('al-opened'), JSON.stringify(openedIds));
  }
  async function resetAll(){
    openedIds = []; seenMemCount = 0;
    Object.keys(quizState).forEach(k=>delete quizState[k]);
    await store.set(K('al-opened'), JSON.stringify([]));
    await store.set(K('al-seen-mem'), '0');
    await store.set(K('al-quiz'), '{}');
    Object.keys(chState).forEach(k=>delete chState[k]);
    Object.keys(chDeadline).forEach(k=>delete chDeadline[k]);
    Object.keys(chInput).forEach(k=>delete chInput[k]);
    await store.set(K('al-ch'), '{}');
    Object.keys(vowState).forEach(k=>delete vowState[k]);
    Object.keys(revState).forEach(k=>delete revState[k]);
    await store.set(K('al-vow'), '{}');
    await store.set(K('al-rev'), '{}');
    [formState, holdState, guessState].forEach(o=>Object.keys(o).forEach(k=>delete o[k]));
    await store.set(K('al-form'), '{}');
    await store.set(K('al-hold'), '{}');
    await store.set(K('al-guess'), '{}');
    // belt and braces: clear anything else this app stored
    try {
      const keys = [];
      for (let i = 0; i < window.localStorage.length; i++){
        const k = window.localStorage.key(i);
        if (k && k.indexOf('al-') === 0 && k.indexOf(':' + CH.id) > 0) keys.push(k);
      }
      keys.forEach(k=> window.localStorage.removeItem(k));
    } catch(e){}
    collapsedIds.clear();
    if (chTicker){ clearInterval(chTicker); chTicker = null; }
    if (revTicker){ clearInterval(revTicker); revTicker = null; }
    memOpen = false; mapOpen = false; activeDay = 0;
    render();
    showSassText('Wiped. Fresh start.');
  }

  function fmtTime(ts){
    const d = new Date(ts);
    let h = d.getHours(); const m = d.getMinutes();
    const ampm = h >= 12 ? 'PM' : 'AM';
    h = h % 12; if (h === 0) h = 12;
    return h + (m ? ':' + String(m).padStart(2,'0') : '') + ' ' + ampm;
  }

  // ---- Monogram: two interlocking A's as minimal line geometry ----
  function markSVG(size){
    return `<svg viewBox="0 0 120 120" width="${size}" height="${size}" xmlns="http://www.w3.org/2000/svg" fill="none">
      <circle cx="60" cy="60" r="55" stroke="rgba(169,155,201,0.35)" stroke-width="1.5"/>
      <path d="M 36 84 L 54 36 L 72 84" stroke="#a99bc9" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M 48 84 L 66 36 L 84 84" stroke="#ece9f1" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round" opacity="0.9"/>
      <line x1="45" y1="66" x2="75" y2="66" stroke="#8b7ab8" stroke-width="3" stroke-linecap="round"/>
    </svg>`;
  }

  function lockIcoSVG(){
    return `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="#9b93ab" stroke-width="1.8">
      <rect x="5" y="11" width="14" height="9" rx="2"/>
      <path d="M8 11V7a4 4 0 0 1 8 0v4"/>
    </svg>`;
  }

  function envIcoSVG(){
    return `<svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="#fff" stroke-width="1.8">
      <rect x="3" y="5" width="18" height="14" rx="3"/>
      <path d="M3 8l9 6 9-6"/>
    </svg>`;
  }

  function letterCard(L){
    const now = Date.now();
    const isOpened = openedIds.indexOf(L.id) !== -1;
    const isAvailable = UNLOCK_ALL || now >= L.time;
    const isExpired = !UNLOCK_ALL && L.expiresAt && now >= L.expiresAt && !isOpened;

    if (isExpired){
      return `<div class="al-env expired">
        <div class="al-lock-ico">${lockIcoSVG()}</div>
        <div>
          <span class="al-locked-time">Gone.</span>
          <span class="al-locked-sub">${escapeHtml(L.expiredNote || 'This one only existed for a little while.')}</span>
        </div>
      </div>`;
    }

    if (!isAvailable){
      return `<div class="al-env locked">
        <div class="al-lock-ico">${lockIcoSVG()}</div>
        <div>
          <span class="al-locked-time">Sealed until ${fmtTime(L.time)}</span>
          <span class="al-locked-sub">${DAY_LABELS[L.day]}</span>
        </div>
      </div>`;
    }
    if (!isOpened){
      const urgent = L.expiresAt && !UNLOCK_ALL;
      return `<div class="al-env unopened ${urgent?'urgent':''}" data-letter="${L.id}">
        <div class="al-mini-mark">${envIcoSVG()}</div>
        <div>
          <span class="al-open-title">${escapeHtml(L.arrivedLabel || 'A letter has arrived')}</span>
          <span class="al-tap-hint">${urgent ? 'Open it before ' + fmtTime(L.expiresAt) : 'Tap to open'}</span>
        </div>
      </div>`;
    }
    const headText = fmtTime(L.time);
    const body = L.body ? escapeHtml(L.body) : '…';
    const isCollapsed = collapsedIds.has(L.id);
    const songHtml = L.song ? `<div class="al-song-wrap">
        <a class="al-song" href="${L.song.url}" target="_blank" rel="noopener" data-song="${L.song.url}">
          <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 18V5l12-2v13"/><circle cx="6" cy="18" r="3"/><circle cx="18" cy="16" r="3"/></svg>
          <span>${escapeHtml(L.song.label || 'Listen')}</span>
        </a>
        <div class="al-song-fallback">
          <span class="al-song-url" id="al-songurl-${L.id}">${escapeHtml(L.song.url.replace(/^https?:\/\//,'').split('?')[0])}</span>
          <button class="al-song-copy" data-copy="${L.song.url}">copy link</button>
        </div>
      </div>` : '';
    const quizHtml = L.quiz ? renderQuiz(L) : '';
    const chHtml = L.challenge ? renderChallenge(L) : '';
    const vowHtml = L.vows ? renderVows(L) : '';
    const revHtml = L.reveal ? renderReveal(L) : '';
    const bulletsHtml = L.bullets ? `<ul class="al-bullets">${L.bullets.map(b=>`<li>${escapeHtml(b)}</li>`).join('')}</ul>` : '';
    const artHtml = (L.art && ART[L.art]) ? `<div class="al-art">${ART[L.art]}</div>` : '';
    const holdHtml = L.hold ? renderHold(L) : '';
    const formHtml = L.form ? renderForm(L) : '';
    const guessHtml = L.guesses ? renderGuesses(L) : '';
    const cdHtml = L.countdown ? renderCountdown(L) : '';
    return `<div class="al-env opened ${isCollapsed?'collapsed':''}" data-toggle="${L.id}">
      <div class="al-opened-head">
        <span class="al-open-title">${headText}</span>
        <svg class="al-chev" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2"><path d="M6 9l6 6 6-6"/></svg>
      </div>
      ${artHtml}
      ${L.body ? `<div class="al-body-text">${body}</div>` : ''}
      ${bulletsHtml}
      ${L.outro ? `<div class="al-body-text al-outro">${escapeHtml(L.outro)}</div>` : ''}
      ${songHtml}
      ${holdHtml}
      ${formHtml}
      ${quizHtml}
      ${vowHtml}
      ${revHtml}
      ${chHtml}
      ${cdHtml}
      ${guessHtml}
      ${renderShare(L)}
    </div>`;
  }

  function render(){
    const root = document.getElementById('al-root');
    const now = Date.now();
    // remember where the memory carousel was, so a re-render doesn't reset it
    let memScrollIdx = null;
    const prevScroller = document.getElementById('al-mem-scroll');
    if (prevScroller && prevScroller.clientWidth){
      memScrollIdx = Math.round(prevScroller.scrollLeft / prevScroller.clientWidth);
    }

    const tabsHtml = DAY_LABELS.map((lbl,i)=>{
      const hasAvailable = LETTERS.some(L=>L.day===i && (UNLOCK_ALL || now>=L.time) && openedIds.indexOf(L.id)===-1);
      return `<button class="al-day-tab ${i===activeDay?'active':''}" data-day="${i}">${lbl.slice(0,3)}${hasAvailable?'<span class="al-dot"></span>':''}</button>`;
    }).join('');

    const dayLetters = LETTERS.filter(L=>L.day===activeDay);
    const lettersHtml = dayLetters.map(L=>letterCard(L)).join('');

    root.innerHTML = `
      <div class="al-hero">
        <div class="al-mark-wrap">${markSVG(96)}</div>
        <h1>${escapeHtml(CH.title || "")}</h1>
        ${CH.subtitle ? `<div class="al-range">${escapeHtml(CH.subtitle)}</div>` : ""}
      </div>
      <div class="al-route">
        <div class="al-days">${tabsHtml}</div>
        <div class="al-day-label">${DAY_LABELS[activeDay]}</div>
        <div class="al-letters">${lettersHtml}</div>
        ${nextUpHtml()}
      </div>
      <div class="al-footer">
        ${escapeHtml(CH.footer || "")}
        ${(UNLOCK_ALL || location.hash === '#reset') ? `<span class="al-reset" id="al-reset-btn">reset preview</span>` : ''}
      </div>
      ${MEMORIES.length ? `<button class="al-fab" id="al-mem-tab">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="M21 15l-5-5L5 21"/></svg>
        Memories
        ${(() => { const u = unlockedMemories().length; const n = u - seenMemCount; return (u > 0 && n > 0) ? `<span class="al-mem-badge">+${n}</span>` : ''; })()}
      </button>` : ''}
      ${memOpen ? memHtml() : ''}
    `;

    document.querySelectorAll('.al-day-tab').forEach(btn=>{
      btn.addEventListener('click', ()=>{ activeDay = parseInt(btn.dataset.day,10); render(); });
    });
    document.querySelectorAll('.al-env.unopened').forEach(el=>{
      el.addEventListener('click', ()=> openLetter(el.dataset.letter));
    });
    document.querySelectorAll('.al-env.locked').forEach(el=>{
      el.addEventListener('click', showSass);
    });
    document.querySelectorAll('.al-quiz-opt').forEach(btn=>{
      btn.addEventListener('click', (e)=>{
        e.stopPropagation();
        const lid = btn.dataset.quiz;
        const L = LETTERS.find(x=>x.id===lid);
        if (!L) return;
        const st = quizState[lid] || (quizState[lid] = { wrong: [], solved: false });
        if (st.solved) return;
        const pick = btn.dataset.opt;
        if (st.wrong.indexOf(pick) !== -1) return;
        const q = L.quiz;
        if (pick === q.correct){
          st.solved = true;
          store.set(K('al-quiz'), JSON.stringify(quizState));
          render();
          emojiBurst(q.burst || 'kiss', 50);
        } else {
          st.wrong.push(pick);
          store.set(K('al-quiz'), JSON.stringify(quizState));
          render();
          const r = q.reactions && q.reactions[pick];
          if (r && r.burst) emojiBurst(r.burst, 34);
        }
      });
    });
    document.querySelectorAll('.al-ch-input').forEach(inp=>{
      inp.addEventListener('click', e=> e.stopPropagation());
      inp.addEventListener('input', e=>{ chInput[inp.dataset.ch] = inp.value; });
      inp.addEventListener('keydown', e=>{
        e.stopPropagation();
        if (e.key === 'Enter'){
          const L = LETTERS.find(x=>x.id===inp.dataset.ch);
          if (L) settleChallenge(L, inp.value, false);
        }
      });
    });
    document.querySelectorAll('.al-ch-go').forEach(btn=>{
      btn.addEventListener('click', e=>{
        e.stopPropagation();
        const L = LETTERS.find(x=>x.id===btn.dataset.chgo);
        const inp = document.getElementById('al-ch-in-' + btn.dataset.chgo);
        if (L) settleChallenge(L, inp ? inp.value : '', false);
      });
    });
    startChallengeTicker();
    wireHold(); wireForm(); wireGuesses(); wireShare(); startCountdownTicker();
    document.querySelectorAll('.al-vow-btn').forEach(btn=>{
      btn.addEventListener('click', e=>{
        e.stopPropagation();
        const lid = btn.dataset.vow, vi = parseInt(btn.dataset.vi,10), who = btn.dataset.who;
        const L = LETTERS.find(x=>x.id===lid); if (!L) return;
        const st = vowState[lid] || (vowState[lid] = {});
        if (st[vi]) return;
        st[vi] = who;
        store.set(K('al-vow'), JSON.stringify(vowState));
        const correct = L.vows.items[vi].a === who;
        render();
        if (correct) fireworks();
      });
    });
    document.querySelectorAll('.al-rev-input').forEach(inp=>{
      inp.addEventListener('click', e=> e.stopPropagation());
      inp.addEventListener('keydown', e=>{
        e.stopPropagation();
        if (e.key === 'Enter'){
          const L = LETTERS.find(x=>x.id===inp.dataset.rev);
          if (L) checkReveal(L, inp.value);
        }
      });
    });
    document.querySelectorAll('[data-revgo]').forEach(btn=>{
      btn.addEventListener('click', e=>{
        e.stopPropagation();
        const L = LETTERS.find(x=>x.id===btn.dataset.revgo);
        const inp = document.getElementById('al-rev-in-' + btn.dataset.revgo);
        if (L) checkReveal(L, inp ? inp.value : '');
      });
    });
    startRevealTicker();
    document.querySelectorAll('.al-song').forEach(a=>{
      a.addEventListener('click', (e)=>{
        e.stopPropagation();
        e.preventDefault();
        const url = a.dataset.song;
        let win = null;
        try { win = window.open(url, '_blank', 'noopener'); } catch(err){}
        if (!win){
          // sandboxed: hand it to the top-level page instead
          try { window.top.location.href = url; }
          catch(err2){
            try { window.location.href = url; } catch(err3){}
          }
        }
      });
    });
    document.querySelectorAll('.al-song-copy').forEach(btn=>{
      btn.addEventListener('click', async (e)=>{
        e.stopPropagation();
        const url = btn.dataset.copy;
        try {
          await navigator.clipboard.writeText(url);
          btn.textContent = 'copied!';
        } catch(err){
          // last resort: select the text so she can long-press copy
          const span = btn.previousElementSibling;
          if (span){
            const r = document.createRange();
            r.selectNodeContents(span);
            const sel = window.getSelection();
            sel.removeAllRanges(); sel.addRange(r);
          }
          btn.textContent = 'select & copy';
        }
        setTimeout(()=>{ btn.textContent = 'copy link'; }, 2200);
      });
    });
    document.querySelectorAll('.al-env.opened').forEach(el=>{
      el.addEventListener('click', ()=>{
        const id = el.dataset.toggle;
        if (collapsedIds.has(id)) collapsedIds.delete(id); else collapsedIds.add(id);
        render();
      });
    });
    const memTab = document.getElementById('al-mem-tab');
    if (memTab) memTab.addEventListener('click', async ()=>{
      memOrder = unlockedMemories();
      memOpen = true;
      seenMemCount = memOrder.length;
      await store.set(K('al-seen-mem'), String(seenMemCount));
      render();
    });
    const resetBtn = document.getElementById('al-reset-btn');
    if (resetBtn) resetBtn.addEventListener('click', (e)=>{
      e.stopPropagation();
      e.preventDefault();
      if (resetBtn.dataset.armed === '1'){
        resetAll();
      } else {
        resetBtn.dataset.armed = '1';
        resetBtn.textContent = 'tap again to wipe everything';
        resetBtn.classList.add('armed');
        setTimeout(()=>{
          if (!resetBtn.isConnected) return;
          resetBtn.dataset.armed = '0';
          resetBtn.textContent = 'reset preview';
          resetBtn.classList.remove('armed');
        }, 4000);
      }
    });

    if (memOpen){
      const memClose = document.getElementById('al-mem-close');
      if (memClose) memClose.addEventListener('click', ()=>{ memOpen = false; mapOpen = false; render(); });
      const mapBtn = document.getElementById('al-map-btn');
      if (mapBtn) mapBtn.addEventListener('click', ()=>{ mapOpen = !mapOpen; render(); });
      initMapGestures();
      document.querySelectorAll('.al-pin').forEach(pin=>{
        pin.addEventListener('click', ()=>{
          const stage = document.getElementById('al-map-stage');
          if (stage && stage._didMove && stage._didMove()) return;
          const idx = memOrder.indexOf(parseInt(pin.dataset.mi, 10));
          mapOpen = false;
          render();
          requestAnimationFrame(()=>{
            const sc = document.getElementById('al-mem-scroll');
            if (sc && idx >= 0){
              sc.scrollLeft = idx * sc.clientWidth;
              const c = document.getElementById('al-mem-counter');
              if (c) c.textContent = (idx+1) + ' / ' + memOrder.length;
            }
          });
        });
      });
      document.querySelectorAll('.al-mem-card img').forEach(im=>{
        im.addEventListener('click', ()=> openLightbox(im.src));
      });
      document.querySelectorAll('.al-mem-info-btn').forEach(btn=>{
        btn.addEventListener('click', (e)=>{
          e.stopPropagation();
          const panel = document.getElementById('al-mi-' + btn.dataset.mi);
          if (panel){
            panel.classList.toggle('open');
            btn.classList.toggle('active');
          }
        });
      });
      const scroller = document.getElementById('al-mem-scroll');
      const counter = document.getElementById('al-mem-counter');
      if (scroller && memScrollIdx){
        scroller.scrollLeft = memScrollIdx * scroller.clientWidth;
        if (counter) counter.textContent = (memScrollIdx + 1) + ' / ' + scroller.children.length;
      }
      if (scroller && counter){
        scroller.addEventListener('scroll', ()=>{
          const idx = Math.round(scroller.scrollLeft / scroller.clientWidth) + 1;
          const total = scroller.children.length;
          counter.textContent = Math.min(Math.max(idx,1), total) + ' / ' + total;
        }, { passive: true });
      }
    }

  }

  function renderQuiz(L){
    const q = L.quiz;
    const st = quizState[L.id] || { wrong: [], solved: false };
    const opts = q.options.map(o=>{
      let cls = '';
      if (st.solved){
        cls = (o.id === q.correct) ? 'right' : 'dim';
      } else if (st.wrong.indexOf(o.id) !== -1){
        cls = 'wrong';           // eliminated, but the answer stays hidden
      }
      const dis = (st.solved || st.wrong.indexOf(o.id) !== -1) ? 'disabled' : '';
      return `<button class="al-quiz-opt ${cls}" data-quiz="${L.id}" data-opt="${o.id}" ${dis}>
        <span class="al-quiz-letter">${o.id}</span>
        <span>${escapeHtml(o.text)}</span>
      </button>`;
    }).join('');
    let feedback = '';
    if (st.solved){
      feedback = `<div class="al-quiz-feedback right">${escapeHtml(q.correctMsg)}</div>`;
    } else if (st.wrong.length){
      const lastWrong = st.wrong[st.wrong.length - 1];
      const react = (q.reactions && q.reactions[lastWrong]) ? q.reactions[lastWrong].msg : q.wrongMsg;
      feedback = `<div class="al-quiz-feedback wrong">${escapeHtml(react)}<br/><span class="al-quiz-again">Guess again.</span></div>`;
    }
    return `<div class="al-quiz">
      <div class="al-quiz-q">${escapeHtml(q.question)}</div>
      <div class="al-quiz-opts">${opts}</div>
      ${feedback}
    </div>`;
  }

  function renderVows(L){
    const st = vowState[L.id] || (vowState[L.id] = {});
    const total = L.vows.items.length;
    const answered = Object.keys(st).length;
    const rightCount = L.vows.items.reduce((n,it,i)=> n + (st[i] === it.a ? 1 : 0), 0);

    const rows = L.vows.items.map((it,i)=>{
      const g = st[i];
      const state = !g ? '' : (g === it.a ? 'right' : 'wrong');
      const btns = (L.vows.names || ['Me','You']).map(who=>{
        let cls = '';
        if (g){
          if (who === it.a) cls = 'is-answer';
          else if (who === g) cls = 'is-miss';
          else cls = 'is-dim';
        }
        return `<button class="al-vow-btn ${cls}" ${g?'disabled':''} data-vow="${L.id}" data-vi="${i}" data-who="${who}">${who}</button>`;
      }).join('');
      return `<div class="al-vow-row ${state}">
        <div class="al-vow-q">&ldquo;${escapeHtml(it.q)}&rdquo;</div>
        <div class="al-vow-btns">${btns}</div>
      </div>`;
    }).join('');

    const score = answered === total
      ? `<div class="al-vow-score">${rightCount} / ${total}</div>` : '';

    return `<div class="al-vows">
      <div class="al-vows-inner">${rows}${score}</div>
    </div>`;
  }

  function gradeFor(L, secs){
    for (const [lim, g] of L.reveal.grades){ if (secs < lim) return g; }
    return L.reveal.failGrade;
  }

  function renderReveal(L){
    const r = L.reveal;
    const st = revState[L.id] || (revState[L.id] = { start: Date.now(), done:false, tries:0, msg:'' });
    if (!st.start) st.start = Date.now();

    if (st.done){
      return `<div class="al-rev">
        <div class="al-rev-frame done"><img src="${r.img}" alt=""/></div>
        <div class="al-rev-result">
          <div class="al-rev-grade">${escapeHtml(st.grade)}</div>
          <div class="al-rev-secs">${st.secs.toFixed(1)}s</div>
        </div>
        <div class="al-rev-answer">${escapeHtml(r.answer)}</div>
      </div>`;
    }

    const el = (Date.now() - st.start) / 1000;
    // zoom from 6x down to 1x over 22 seconds
    const scale = Math.max(1, 6 - (el / 20) * 5);
    return `<div class="al-rev">
      <div class="al-rev-frame"><img id="al-rev-img-${L.id}" src="${r.img}" style="transform:scale(${scale.toFixed(3)})" alt=""/></div>
      <div class="al-rev-timer"><span id="al-rev-t-${L.id}">${el.toFixed(1)}</span>s</div>
      <div class="al-rev-prompt">${escapeHtml(r.prompt)}</div>
      ${st.msg ? `<div class="al-rev-msg">${escapeHtml(st.msg)}</div>` : ''}
      <div class="al-ch-row">
        <input class="al-ch-input al-rev-input" id="al-rev-in-${L.id}" type="text"
               placeholder="Your guess" autocomplete="off" data-rev="${L.id}"/>
        <button class="al-ch-go" data-revgo="${L.id}">Guess</button>
      </div>
    </div>`;
  }

  function checkReveal(L, value){
    const r = L.reveal;
    const st = revState[L.id];
    if (!st || st.done) return;
    const v = String(value||'').toLowerCase();
    const hits = r.needAll.map(group => group.some(w => v.includes(w)));
    st.tries++;
    if (hits.every(Boolean)){
      st.secs = (Date.now() - st.start) / 1000;
      st.grade = gradeFor(L, st.secs);
      st.done = true;
      store.set(K('al-rev'), JSON.stringify(revState));
      if (revTicker){ clearInterval(revTicker); revTicker = null; }
      render();
      emojiBurst(st.grade === 'A' ? 'flowers' : 'leaves', 40);
      fireworks();
    } else {
      st.msg = hits.some(Boolean) ? r.partialMsg : r.wrongMsg;
      render();
    }
  }

  function startRevealTicker(){
    if (revTicker) return;
    revTicker = setInterval(()=>{
      let live = false;
      LETTERS.forEach(L=>{
        if (!L.reveal) return;
        const st = revState[L.id];
        if (!st || st.done) return;
        if (openedIds.indexOf(L.id) === -1) return;
        live = true;
        const el = (Date.now() - st.start)/1000;
        const t = document.getElementById('al-rev-t-' + L.id);
        if (t) t.textContent = el.toFixed(1);
        const im = document.getElementById('al-rev-img-' + L.id);
        if (im){
          const scale = Math.max(1, 6 - (el/20)*5);
          im.style.transform = 'scale(' + scale.toFixed(3) + ')';
        }
      });
      if (!live){ clearInterval(revTicker); revTicker = null; }
    }, 100);
  }

  function nextUpHtml(){
    if (UNLOCK_ALL) return '';
    const now = Date.now();
    const upcoming = LETTERS.filter(L => L.time > now).sort((a,b)=>a.time-b.time)[0];
    if (!upcoming) return '';
    const d = new Date(upcoming.time);
    const sameDay = new Date().toDateString() === d.toDateString();
    const dayName = sameDay ? 'today' : d.toLocaleDateString(undefined, { weekday: 'long' });
    return `<div class="al-nextup"><span class="al-nextup-dot"></span>Next one arrives ${dayName} at ${fmtTime(upcoming.time)}</div>`;
  }

  // ---------------- SHARE ANSWERS (copy / text) ----------------
  function collectAnswers(L){
    const lines = [];

    if (L.form){
      const st = formState[L.id] || {};
      L.form.fields.forEach((fl,i)=>{
        const k = 'f' + i;
        const v = st[k];
        if (v === undefined) return;
        let val;
        if (fl.type === 'text') val = v;
        else if (fl.type === 'multi') val = (v || []).map(j=>fl.options[j]).join(', ');
        else val = fl.options[v];
        if (val !== undefined && String(val).trim() !== '') lines.push(fl.label + ': ' + val);
      });
    }

    if (L.quiz){
      const st = quizState[L.id];
      if (st && (st.solved || (st.wrong||[]).length)){
        const pick = st.solved ? L.quiz.correct : st.wrong[st.wrong.length-1];
        const opt = L.quiz.options.find(o=>o.id===pick);
        lines.push(L.quiz.question);
        lines.push('My answer: ' + (opt ? opt.text : pick) + (st.solved ? ' (got it)' : ' (still guessing)'));
        if ((st.wrong||[]).length) lines.push('Wrong guesses: ' + st.wrong.length);
      }
    }

    if (L.challenge){
      const st = chState[L.id];
      if (st){
        lines.push(L.challenge.lines.join(' '));
        lines.push('My answer: ' + (st.value || '(ran out of time)'));
        lines.push('Result: ' + (st.result === 'right' ? 'correct' : st.result === 'timeout' ? 'timed out' : 'wrong'));
      }
    }

    if (L.vows){
      const st = vowState[L.id] || {};
      const answered = Object.keys(st).length;
      if (answered){
        let right = 0;
        L.vows.items.forEach((it,i)=>{ if (st[i]) { if (st[i] === it.a) right++; lines.push('"' + it.q + '" -> I said ' + st[i] + (st[i]===it.a?' (right)':' (wrong)')); } });
        lines.push('Score: ' + right + ' / ' + L.vows.items.length);
      }
    }

    if (L.reveal){
      const st = revState[L.id];
      if (st && st.done) lines.push('Grade: ' + st.grade + ' in ' + st.secs.toFixed(1) + 's');
    }

    return lines;
  }

  function shareTextFor(L){
    const sh = L.share || {};
    const lines = collectAnswers(L);
    if (!lines.length) return '';
    const head = sh.heading || (L.form && L.form.title) || 'My answers';
    return head + '\n\n' + lines.join('\n');
  }

  function renderShare(L){
    if (L.share === false) return '';
    const hasInput = L.form || L.quiz || L.challenge || L.vows || L.reveal;
    if (!hasInput) return '';
    const txt = shareTextFor(L);
    if (!txt) return '';
    const sh = L.share || {};
    const sms = sh.sms ? `<a class="al-share-sms" href="sms:${sh.sms}${/iPhone|iPad|Mac/.test(navigator.userAgent)?'&':'?'}body=${encodeURIComponent(txt)}">
        <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 11.5a8.4 8.4 0 0 1-8.5 8.5 8.5 8.5 0 0 1-3.8-.9L3 21l1.9-5.7A8.5 8.5 0 1 1 21 11.5z"/></svg>
        Text it to me
      </a>` : '';
    return `<div class="al-share">
      <div class="al-share-note">${escapeHtml(sh.instruction || 'Send me these. I want to read every one.')}</div>
      <pre class="al-share-box" id="al-share-${L.id}">${escapeHtml(txt)}</pre>
      <div class="al-share-row">
        ${sms}
        <button class="al-share-copy" data-share="${L.id}">Copy my answers</button>
      </div>
    </div>`;
  }

  function wireShare(){
    document.querySelectorAll('.al-share-copy').forEach(btn=>{
      btn.addEventListener('click', async e=>{
        e.stopPropagation();
        const L = LETTERS.find(x=>x.id===btn.dataset.share);
        const txt = L ? shareTextFor(L) : '';
        let ok = false;
        try { await navigator.clipboard.writeText(txt); ok = true; } catch(err){}
        if (!ok){
          try {
            const ta = document.createElement('textarea');
            ta.value = txt;
            ta.style.cssText = 'position:fixed;top:0;left:0;opacity:0';
            document.body.appendChild(ta); ta.focus(); ta.select();
            ok = document.execCommand('copy');
            ta.remove();
          } catch(err){}
        }
        if (!ok){
          // last resort: select the visible block so she can long-press copy
          const pre = document.getElementById('al-share-' + btn.dataset.share);
          if (pre){
            const r = document.createRange(); r.selectNodeContents(pre);
            const s = window.getSelection(); s.removeAllRanges(); s.addRange(r);
          }
          btn.textContent = 'Selected — hold to copy';
        } else {
          btn.textContent = 'Copied. Now paste it to me.';
        }
        btn.classList.add('done');
        setTimeout(()=>{ btn.textContent = 'Copy my answers'; btn.classList.remove('done'); }, 3200);
      });
    });
    document.querySelectorAll('.al-share-sms, .al-share-box').forEach(el=>{
      el.addEventListener('click', e=>e.stopPropagation());
    });
  }

  // ---------------- HOLD TO REVEAL ----------------
  function renderHold(L){
    const o = L.hold;
    if (holdState[L.id]){
      return `<div class="al-hold done">
        ${o.caption ? `<div class="al-hold-caption">${escapeHtml(o.caption)}</div>` : ''}
        <div class="al-hold-body">${escapeHtml(o.reveal || '')}</div>
      </div>`;
    }
    return `<div class="al-hold">
      ${o.prompt ? `<div class="al-hold-prompt">${escapeHtml(o.prompt)}</div>` : ''}
      <button class="al-hold-btn" data-hold="${L.id}" data-secs="${o.seconds || 5}" data-burst="${o.burst || 'kiss'}">
        <span class="al-hold-fill"></span>
        <span class="al-hold-label">${escapeHtml(o.button || 'Press and hold')}</span>
      </button>
      <div class="al-hold-count" id="al-hold-c-${L.id}"></div>
    </div>`;
  }

  function wireHold(){
    document.querySelectorAll('.al-hold-btn').forEach(btn=>{
      const lid = btn.dataset.hold;
      const secs = parseFloat(btn.dataset.secs) || 5;
      const burstKind = btn.dataset.burst || 'kiss';
      const fill = btn.querySelector('.al-hold-fill');
      const cnt = document.getElementById('al-hold-c-' + lid);
      let raf = null, start = 0;
      function tick(){
        const el = (Date.now() - start) / 1000;
        const pct = Math.min(100, (el / secs) * 100);
        if (fill) fill.style.width = pct + '%';
        if (cnt) cnt.textContent = Math.max(0, secs - el).toFixed(1);
        if (el >= secs){
          stop(true);
          holdState[lid] = true;
          store.set(K('al-hold'), JSON.stringify(holdState));
          render();
          emojiBurst(burstKind, 44);
          return;
        }
        raf = requestAnimationFrame(tick);
      }
      function begin(e){
        e.preventDefault(); e.stopPropagation();
        if (raf) return;
        start = Date.now();
        holdingNow = true;
        btn.classList.add('holding');
        raf = requestAnimationFrame(tick);
      }
      function stop(done){
        if (raf){ cancelAnimationFrame(raf); raf = null; }
        holdingNow = false;
        btn.classList.remove('holding');
        if (!done){
          if (fill) fill.style.width = '0%';
          if (cnt) cnt.textContent = '';
        }
      }
      btn.addEventListener('pointerdown', e=>{
        // capture the pointer so a little finger drift does not cancel the hold
        try { btn.setPointerCapture(e.pointerId); } catch(err){}
        begin(e);
      });
      btn.addEventListener('pointerup', ()=>stop(false));
      btn.addEventListener('pointercancel', ()=>stop(false));
      btn.addEventListener('contextmenu', e=>e.preventDefault());
      btn.addEventListener('click', e=>e.stopPropagation());
    });
  }

  // ---------------- INTAKE FORM ----------------
  function renderForm(L){
    const f = L.form;
    const st = formState[L.id] || (formState[L.id] = {});
    const fields = f.fields.map((fl,i)=>{
      const key = 'f' + i;
      if (fl.type === 'text'){
        return `<div class="al-ff"><div class="al-ff-q">${escapeHtml(fl.label)}</div>
          <input class="al-ff-text" data-formtext="${L.id}" data-k="${key}" value="${escapeHtml(st[key]||'')}" placeholder="${escapeHtml(fl.placeholder||'')}" autocomplete="off"/></div>`;
      }
      const multi = fl.type === 'multi';
      const chosen = multi ? (st[key] || []) : st[key];
      const isOn = j => multi ? chosen.indexOf(j) !== -1 : chosen === j;
      const opts = fl.options.map((o,j)=>`
        <button class="al-ff-opt ${isOn(j)?'on':''}" data-form="${L.id}" data-k="${key}" data-j="${j}"${multi?' data-multi="1"':''}>
          <span class="al-ff-box">${isOn(j)?'&#10003;':''}</span><span>${escapeHtml(o)}</span>
        </button>`).join('');
      return `<div class="al-ff"><div class="al-ff-q">${escapeHtml(fl.label)}</div><div class="al-ff-opts">${opts}</div></div>`;
    }).join('');
    const complete = Object.keys(st).length >= f.fields.length;
    return `<div class="al-form">
      <div class="al-form-head">
        <div class="al-form-title">${escapeHtml(f.title || 'Intake form')}</div>
        ${f.subtitle ? `<div class="al-form-sub">${escapeHtml(f.subtitle)}</div>` : ''}
      </div>
      ${fields}
      ${complete && f.closing ? `<div class="al-form-done">${escapeHtml(f.closing)}</div>` : ''}
      ${f.footnote ? `<div class="al-form-foot">${escapeHtml(f.footnote)}</div>` : ''}
    </div>`;
  }

  function wireForm(){
    document.querySelectorAll('.al-ff-opt').forEach(btn=>{
      btn.addEventListener('click', e=>{
        e.stopPropagation();
        const lid = btn.dataset.form, k = btn.dataset.k, j = parseInt(btn.dataset.j,10);
        const st = formState[lid] || (formState[lid] = {});
        if (btn.dataset.multi){
          const cur = st[k] || [];
          const at = cur.indexOf(j);
          if (at === -1) cur.push(j); else cur.splice(at,1);
          if (cur.length) st[k] = cur; else delete st[k];
        } else {
          st[k] = j;
        }
        store.set(K('al-form'), JSON.stringify(formState));
        render();
      });
    });
    document.querySelectorAll('.al-ff-text').forEach(inp=>{
      inp.addEventListener('click', e=>e.stopPropagation());
      inp.addEventListener('keydown', e=>e.stopPropagation());
      inp.addEventListener('input', ()=>{
        const lid = inp.dataset.formtext;
        const st = formState[lid] || (formState[lid] = {});
        if (inp.value.trim()) st[inp.dataset.k] = inp.value; else delete st[inp.dataset.k];
        store.set(K('al-form'), JSON.stringify(formState));
        // refresh the share preview in place, without a full re-render (keeps focus)
        const pre = document.getElementById('al-share-' + lid);
        if (pre){
          const L = LETTERS.find(x=>x.id===lid);
          if (L) pre.textContent = shareTextFor(L);
        }
      });
    });
  }

  // ---------------- GUESS THEN REVEAL ----------------
  function renderGuesses(L){
    const st = guessState[L.id] || (guessState[L.id] = {});
    const shown = Object.keys(st).length;
    const rows = L.guesses.items.map((it,i)=>{
      const open = !!st[i];
      return `<div class="al-g ${open?'open':''}">
        <div class="al-g-n">${i+1}</div>
        <div class="al-g-main">
          <div class="al-g-q">${escapeHtml(it.q)}</div>
          ${open ? `<div class="al-g-a">${escapeHtml(it.a)}</div>`
                 : `<button class="al-g-btn" data-guess="${L.id}" data-gi="${i}">${escapeHtml(L.guesses.buttonLabel || 'Guess, then tap')}</button>`}
        </div>
      </div>`;
    }).join('');
    return `<div class="al-guesses">
      ${L.guesses.intro ? `<div class="al-g-intro">${escapeHtml(L.guesses.intro)}</div>` : ''}
      ${rows}
      ${shown === L.guesses.items.length && L.guesses.closing ? `<div class="al-g-closing">${escapeHtml(L.guesses.closing)}</div>` : ''}
    </div>`;
  }

  function wireGuesses(){
    document.querySelectorAll('.al-g-btn').forEach(btn=>{
      btn.addEventListener('click', e=>{
        e.stopPropagation();
        const st = guessState[btn.dataset.guess] || (guessState[btn.dataset.guess] = {});
        st[btn.dataset.gi] = 1;
        store.set(K('al-guess'), JSON.stringify(guessState));
        render();
      });
    });
  }

  // ---------------- COUNTDOWN ----------------
  function cdParts(ms){
    if (ms < 0) ms = 0;
    const s = Math.floor(ms/1000);
    return { d: Math.floor(s/86400), h: Math.floor(s%86400/3600), m: Math.floor(s%3600/60), s: s%60 };
  }
  function renderCountdown(L){
    const c = L.countdown;
    const t = new Date(c.target).getTime();
    const left = t - Date.now();
    const p = cdParts(left);
    return `<div class="al-cd" id="al-cd-${L.id}" data-target="${t}">
      ${c.label ? `<div class="al-cd-label">${escapeHtml(c.label)}</div>` : ''}
      <div class="al-cd-row">
        <div class="al-cd-cell"><b data-u="d">${p.d}</b><i>days</i></div>
        <div class="al-cd-cell"><b data-u="h">${p.h}</b><i>hrs</i></div>
        <div class="al-cd-cell"><b data-u="m">${p.m}</b><i>min</i></div>
        <div class="al-cd-cell"><b data-u="s">${p.s}</b><i>sec</i></div>
      </div>
      ${(left <= 0 ? c.doneNote : c.note) ? `<div class="al-cd-note">${escapeHtml(left <= 0 ? c.doneNote : c.note)}</div>` : ''}
    </div>`;
  }
  function startCountdownTicker(){
    if (cdTicker) return;
    cdTicker = setInterval(()=>{
      const els = document.querySelectorAll('.al-cd');
      if (!els.length){ clearInterval(cdTicker); cdTicker = null; return; }
      els.forEach(el=>{
        const p = cdParts(parseInt(el.dataset.target,10) - Date.now());
        ['d','h','m','s'].forEach(u=>{
          const n = el.querySelector('b[data-u="'+u+'"]');
          if (n) n.textContent = p[u];
        });
      });
    }, 1000);
  }

  function renderChallenge(L){
    const c = L.challenge;
    const st = chState[L.id];

    if (st){
      const cls = st.result === 'right' ? 'right' : 'wrong';
      const msg = st.result === 'right' ? c.rightMsg
                : st.result === 'timeout' ? c.timeoutMsg
                : c.wrongMsg;
      return `<div class="al-ch">
        <div class="al-ch-lines">${c.lines.map(l=>`<div>${escapeHtml(l)}</div>`).join('')}</div>
        ${st.value ? `<div class="al-ch-your">Your answer: <strong>${escapeHtml(st.value)}</strong></div>` : ''}
        <div class="al-ch-verdict ${cls}">${escapeHtml(msg)}</div>
      </div>`;
    }

    // live countdown
    if (!chDeadline[L.id]) chDeadline[L.id] = Date.now() + c.seconds * 1000;
    const left = Math.max(0, Math.ceil((chDeadline[L.id] - Date.now())/1000));
    const pct = Math.max(0, Math.min(100, ((chDeadline[L.id] - Date.now()) / (c.seconds*1000)) * 100));
    const urgent = left <= 3 ? 'urgent' : '';

    return `<div class="al-ch">
      <div class="al-ch-lines">${c.lines.map(l=>`<div>${escapeHtml(l)}</div>`).join('')}</div>
      <div class="al-ch-timer ${urgent}">
        <div class="al-ch-count">${left}</div>
        <div class="al-ch-bar"><div class="al-ch-bar-fill" style="width:${pct}%"></div></div>
      </div>
      <div class="al-ch-row">
        <input class="al-ch-input" id="al-ch-in-${L.id}" type="text" inputmode="decimal"
               placeholder="Your answer" autocomplete="off" value="${escapeHtml(chInput[L.id]||'')}" data-ch="${L.id}"/>
        <button class="al-ch-go" data-chgo="${L.id}">Lock it in</button>
      </div>
    </div>`;
  }

  function normalizeAns(s){
    return String(s||'').toLowerCase().replace(/[\s,]/g,'').replace(/dollars?$/,'').replace(/^\$/,'').replace(/\.00$/,'');
  }

  function settleChallenge(L, value, timedOut){
    if (chState[L.id]) return;
    const c = L.challenge;
    let result;
    if (timedOut) result = 'timeout';
    else {
      const norm = normalizeAns(value);
      const ok = c.accept.some(a => normalizeAns(a) === norm);
      result = ok ? 'right' : 'wrong';
    }
    chState[L.id] = { result, value: timedOut ? '' : value };
    store.set(K('al-ch'), JSON.stringify(chState));
    if (chTicker){ clearInterval(chTicker); chTicker = null; }
    render();
    fireworks();
  }

  function startChallengeTicker(){
    if (chTicker) return;
    chTicker = setInterval(()=>{
      let anyLive = false;
      LETTERS.forEach(L=>{
        if (!L.challenge || chState[L.id]) return;
        if (!chDeadline[L.id]) return;
        if (openedIds.indexOf(L.id) === -1) return;
        if (Date.now() >= chDeadline[L.id]){
          settleChallenge(L, '', true);
        } else {
          anyLive = true;
        }
      });
      if (!anyLive){ clearInterval(chTicker); chTicker = null; return; }
      // repaint just the countdown, no full re-render
      LETTERS.forEach(L=>{
        if (!L.challenge || chState[L.id] || !chDeadline[L.id]) return;
        const wrap = document.querySelector(`[data-toggle="${L.id}"] .al-ch-timer`);
        if (!wrap) return;
        const c = L.challenge;
        const left = Math.max(0, Math.ceil((chDeadline[L.id] - Date.now())/1000));
        const pct = Math.max(0, Math.min(100, ((chDeadline[L.id] - Date.now())/(c.seconds*1000))*100));
        const cnt = wrap.querySelector('.al-ch-count');
        const bar = wrap.querySelector('.al-ch-bar-fill');
        if (cnt) cnt.textContent = left;
        if (bar) bar.style.width = pct + '%';
        wrap.classList.toggle('urgent', left <= 3);
      });
    }, 200);
  }

  function fireworks(){
    const root = document.getElementById('al-root');
    if (!root) return;
    const colors = ['#d8ae6c','#a99bc9','#e86a8f','#6ad8c0','#f0e08a','#8b7ab8','#ff9f6a'];
    const shells = 9;
    for (let s = 0; s < shells; s++){
      setTimeout(()=>{
        const cx = 12 + Math.random()*76;           // vw
        const cy = 18 + Math.random()*45;           // vh
        const color = colors[Math.floor(Math.random()*colors.length)];
        const n = 26;
        for (let i = 0; i < n; i++){
          const p = document.createElement('div');
          p.className = 'al-fw';
          const ang = (Math.PI * 2 * i) / n + Math.random()*0.2;
          const spd = 90 + Math.random()*130;
          p.style.left = cx + 'vw';
          p.style.top = cy + 'vh';
          p.style.background = color;
          p.style.setProperty('--fx', Math.cos(ang)*spd + 'px');
          p.style.setProperty('--fy', Math.sin(ang)*spd + 'px');
          p.style.animationDuration = (0.9 + Math.random()*0.7) + 's';
          root.appendChild(p);
          setTimeout(()=>{ if (p.parentNode) p.remove(); }, 1900);
        }
      }, s * 260);
    }
  }

  const BURSTS = {
    kiss:    ['\u{1F48B}','\u{1F618}','\u{1F49C}','\u{1F48B}','\u{1F618}'],
    flowers: ['\u{1F338}','\u{1F33F}','\u{1F490}','\u{1F337}','\u{1F33C}','\u{1F339}'],
    tears:   ['\u{1F979}','\u{1F495}','\u{1F622}','\u{1F979}'],
    crying:  ['\u{1F62D}','\u{1F979}','\u{1F62D}','\u{1F49B}'],
    leaves:  ['\u{1F343}','\u{1F33F}','\u{1F342}'],
    eggplant:['\u{1F346}','\u{1F924}','\u{1F346}','\u{1F4A6}','\u{1F924}']
  };

  function emojiBurst(kind, count){
    const root = document.getElementById('al-root');
    if (!root) return;
    const set = BURSTS[kind] || BURSTS.kiss;
    const n = count || 46;
    for (let i = 0; i < n; i++){
      const el = document.createElement('div');
      el.className = 'al-kiss';
      el.textContent = set[i % set.length];
      el.style.left = Math.random() * 100 + 'vw';
      el.style.fontSize = (1.3 + Math.random() * 2.4) + 'rem';
      el.style.animationDelay = (Math.random() * 0.7) + 's';
      el.style.animationDuration = (1.6 + Math.random() * 1.6) + 's';
      el.style.setProperty('--drift', (Math.random() * 120 - 60) + 'px');
      el.style.setProperty('--spin', (Math.random() * 720 - 360) + 'deg');
      root.appendChild(el);
      setTimeout(()=>{ if (el.parentNode) el.remove(); }, 3600);
    }
  }

  function kissBurst(){
    const root = document.getElementById('al-root');
    if (!root) return;
    const kisses = ['\u{1F48B}','\u{1F618}','\u{1F49C}','\u{1F48B}','\u{1F618}'];
    for (let i = 0; i < 46; i++){
      const el = document.createElement('div');
      el.className = 'al-kiss';
      el.textContent = kisses[i % kisses.length];
      el.style.left = Math.random() * 100 + 'vw';
      el.style.fontSize = (1.3 + Math.random() * 2.4) + 'rem';
      el.style.animationDelay = (Math.random() * 0.7) + 's';
      el.style.animationDuration = (1.6 + Math.random() * 1.6) + 's';
      el.style.setProperty('--drift', (Math.random() * 120 - 60) + 'px');
      el.style.setProperty('--spin', (Math.random() * 720 - 360) + 'deg');
      root.appendChild(el);
      setTimeout(()=>{ if (el.parentNode) el.remove(); }, 3600);
    }
  }

  function showSassText(text){
    const old = document.querySelector('.al-toast');
    if (old) old.remove();
    const t = document.createElement('div');
    t.className = 'al-toast';
    t.textContent = text;
    const root = document.getElementById('al-root');
    if (root) root.appendChild(t);
    setTimeout(()=>{ if (t.parentNode) t.remove(); }, 2700);
  }

  let lastSassIdx = -1;
  function showSass(){
    const old = document.querySelector('.al-toast');
    if (old) old.remove();
    let idx;
    do { idx = Math.floor(Math.random() * SASS.length); } while (SASS.length > 1 && idx === lastSassIdx);
    lastSassIdx = idx;
    const t = document.createElement('div');
    t.className = 'al-toast';
    t.textContent = SASS[idx];
    document.getElementById('al-root').appendChild(t);
    setTimeout(()=>{ if (t.parentNode) t.remove(); }, 2700);
  }

  function openLetter(id){
    if (openedIds.indexOf(id) === -1){
      openedIds.push(id);
      saveOpened();
    }
    render();
    requestAnimationFrame(()=>{
      const cards = document.querySelectorAll('.al-env.opened');
      if (cards.length) cards[cards.length-1].classList.add('al-revealing');
    });
  }

  function memHtml(){
    const order = memOrder;
    if (!order.length){
      return `<div class="al-mem-overlay">
        <div class="al-mem-panel">
          <div class="al-mem-header">
            <span class="al-mem-title">Memories</span>
            <button class="al-chat-close" id="al-mem-close">&times;</button>
          </div>
          <div class="al-mem-empty">Nothing here yet.<br/><span>Memories arrive with the letters.</span></div>
        </div>
      </div>`;
    }
    const cards = order.map(i=>{
      const M = MEMORIES[i];
      return `<div class="al-mem-card">
        ${M.img ? `<img src="${M.img}" class="${M.fit==='full'?'full':''}" loading="lazy" decoding="async" alt=""/>` : ''}
        <div class="al-mem-body">
          <div class="al-mem-title-row">
            <span class="al-mem-card-title">${escapeHtml(M.title)}</span>
            ${M.info ? `<button class="al-mem-info-btn" data-mi="${i}">!</button>` : ''}
          </div>
          ${M.date ? `<span class="al-mem-date">${escapeHtml(M.date)}${M.loc ? ' &middot; ' + escapeHtml(M.loc.place) : ''}</span>` : ''}
          <div class="al-mem-text">${escapeHtml(M.text)}</div>
          ${M.info ? `<div class="al-mem-info" id="al-mi-${i}"><span class="al-mem-info-label">About this place</span>${escapeHtml(M.info)}</div>` : ''}
        </div>
      </div>`;
    }).join('');
    return `<div class="al-mem-overlay">
      <div class="al-mem-panel">
        <div class="al-mem-header">
          <span class="al-mem-title">Memories</span>
          <span class="al-mem-counter" id="al-mem-counter">${order.length ? '1 / ' + order.length : ''}</span>
          <button class="al-map-btn ${mapOpen?'active':''}" id="al-map-btn" title="Map">
            <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 4L3 6v14l6-2 6 2 6-2V4l-6 2-6-2z"/><path d="M9 4v14M15 6v14"/></svg>
          </button>
          <button class="al-chat-close" id="al-mem-close">&times;</button>
        </div>
        ${mapOpen ? mapHtml(order) : `<div class="al-mem-scroll" id="al-mem-scroll">${cards}</div><div class="al-mem-hint">${order.length ? 'swipe' : ''}</div>`}
      </div>
    </div>`;
  }

  function mapHtml(order){
    const pts = order.map(i=>({i, m: MEMORIES[i]})).filter(o=>o.m.loc);
    if (!pts.length){
      return `<div class="al-mem-empty">No mapped locations yet.<br/><span>More arrive with the letters.</span></div>`;
    }
    // bounds with padding
    let minX = 999, maxX = -999, minY = 999, maxY = -999;
    pts.forEach(p=>{
      const x = p.m.loc.lng, y = -p.m.loc.lat;
      if (x<minX) minX=x; if (x>maxX) maxX=x;
      if (y<minY) minY=y; if (y>maxY) maxY=y;
    });
    let w = maxX-minX, h = maxY-minY;
    const padF = 0.18;
    let pad = Math.max(w, h) * padF + 2;
    minX -= pad; maxX += pad; minY -= pad; maxY += pad;
    w = maxX-minX; h = maxY-minY;
    // keep aspect ~ panel (roughly 3:4 tall on mobile)
    const targetAR = 0.82;
    if (w/h > targetAR){ const nh = w/targetAR; const cy=(minY+maxY)/2; minY=cy-nh/2; maxY=cy+nh/2; h=nh; }
    else { const nw = h*targetAR; const cx=(minX+maxX)/2; minX=cx-nw/2; maxX=cx+nw/2; w=nw; }

    const world = GEO_WORLD.map(d=>`<path d="${d}"/>`).join('');
    const states = GEO_STATES.map(d=>`<path d="${d}"/>`).join('');
    const dotR = Math.max(w, h) * 0.012;
    const dots = pts.map(p=>{
      const x = p.m.loc.lng, y = -p.m.loc.lat;
      return `<g class="al-pin" data-mi="${p.i}">
        <circle cx="${x}" cy="${y}" r="${dotR*2.4}" fill="transparent"/>
        <circle cx="${x}" cy="${y}" r="${dotR*1.9}" class="al-pin-halo"/>
        <circle cx="${x}" cy="${y}" r="${dotR}" class="al-pin-dot"/>
      </g>`;
    }).join('');

    const places = {};
    pts.forEach(p=>{ places[p.m.loc.place] = (places[p.m.loc.place]||0)+1; });
    const placeCount = Object.keys(places).length;

    return `<div class="al-map-wrap">
      <div class="al-map-stage" id="al-map-stage">
        <svg class="al-map-svg" id="al-map-svg"
             data-bx="${minX}" data-by="${minY}" data-bw="${w}" data-bh="${h}"
             viewBox="${minX} ${minY} ${w} ${h}" preserveAspectRatio="xMidYMid meet">
          <g class="al-geo-world" vector-effect="non-scaling-stroke">${world}</g>
          <g class="al-geo-states" vector-effect="non-scaling-stroke">${states}</g>
          <g class="al-pins" id="al-pins">${dots}</g>
        </svg>
        <button class="al-map-reset" id="al-map-reset" title="Reset view">
          <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 4v5h5"/></svg>
        </button>
      </div>
      <div class="al-map-foot">${pts.length} memories &middot; ${placeCount} places &middot; pinch to zoom</div>
    </div>`;
  }

  // --- pinch-zoom + pan for the map -------------------------------
  function initMapGestures(){
    const svg = document.getElementById('al-map-svg');
    const stage = document.getElementById('al-map-stage');
    if (!svg || !stage) return;

    const base = {
      x: parseFloat(svg.dataset.bx), y: parseFloat(svg.dataset.by),
      w: parseFloat(svg.dataset.bw), h: parseFloat(svg.dataset.bh)
    };
    let view = { ...base };
    const MIN_W = base.w / 40;   // max zoom in
    const MAX_W = base.w * 1.6;  // slight zoom out past the fit

    function apply(){
      svg.setAttribute('viewBox', `${view.x} ${view.y} ${view.w} ${view.h}`);
      // keep pins a constant on-screen size as we zoom
      const k = view.w / base.w;
      const pins = document.getElementById('al-pins');
      if (pins) pins.style.setProperty('--pinScale', k);
      document.querySelectorAll('.al-pin').forEach(g=>{
        g.setAttribute('transform', '');
        const cx = parseFloat(g.querySelector('.al-pin-dot').getAttribute('cx'));
        const cy = parseFloat(g.querySelector('.al-pin-dot').getAttribute('cy'));
        g.setAttribute('transform', `translate(${cx} ${cy}) scale(${k}) translate(${-cx} ${-cy})`);
      });
    }

    function clamp(){
      view.w = Math.min(MAX_W, Math.max(MIN_W, view.w));
      view.h = view.w * (base.h / base.w);
      // don't let it wander too far off the data
      const maxOffX = base.w * 0.9, maxOffY = base.h * 0.9;
      const cx = view.x + view.w/2, cy = view.y + view.h/2;
      const bcx = base.x + base.w/2, bcy = base.y + base.h/2;
      if (cx < bcx - maxOffX) view.x = bcx - maxOffX - view.w/2;
      if (cx > bcx + maxOffX) view.x = bcx + maxOffX - view.w/2;
      if (cy < bcy - maxOffY) view.y = bcy - maxOffY - view.h/2;
      if (cy > bcy + maxOffY) view.y = bcy + maxOffY - view.h/2;
    }

    // convert a client point to svg-user coords
    function toUser(clientX, clientY){
      const r = svg.getBoundingClientRect();
      // account for preserveAspectRatio letterboxing
      const scale = Math.min(r.width / view.w, r.height / view.h);
      const dw = r.width - view.w * scale, dh = r.height - view.h * scale;
      const px = (clientX - r.left - dw/2) / scale;
      const py = (clientY - r.top - dh/2) / scale;
      return { x: view.x + px, y: view.y + py };
    }

    function zoomAt(clientX, clientY, factor){
      const p = toUser(clientX, clientY);
      const nw = view.w * factor;
      const ratio = nw / view.w;
      view.x = p.x - (p.x - view.x) * ratio;
      view.y = p.y - (p.y - view.y) * ratio;
      view.w = nw;
      clamp(); apply();
    }

    let pointers = new Map();
    let lastDist = 0, lastMid = null, moved = false;

    stage.addEventListener('pointerdown', e=>{
      stage.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, {x:e.clientX, y:e.clientY});
      moved = false;
      if (pointers.size === 1){ lastMid = {x:e.clientX, y:e.clientY}; }
    });

    stage.addEventListener('pointermove', e=>{
      if (!pointers.has(e.pointerId)) return;
      pointers.set(e.pointerId, {x:e.clientX, y:e.clientY});
      const pts = [...pointers.values()];

      if (pts.length === 2){
        e.preventDefault();
        moved = true;
        const dx = pts[0].x - pts[1].x, dy = pts[0].y - pts[1].y;
        const dist = Math.hypot(dx, dy);
        const mid = {x:(pts[0].x+pts[1].x)/2, y:(pts[0].y+pts[1].y)/2};
        if (lastDist){
          zoomAt(mid.x, mid.y, lastDist / dist);
          if (lastMid){
            const r = svg.getBoundingClientRect();
            const scale = Math.min(r.width / view.w, r.height / view.h);
            view.x -= (mid.x - lastMid.x) / scale;
            view.y -= (mid.y - lastMid.y) / scale;
            clamp(); apply();
          }
        }
        lastDist = dist; lastMid = mid;
      } else if (pts.length === 1 && lastMid){
        const r = svg.getBoundingClientRect();
        const scale = Math.min(r.width / view.w, r.height / view.h);
        const ddx = pts[0].x - lastMid.x, ddy = pts[0].y - lastMid.y;
        if (Math.abs(ddx) > 3 || Math.abs(ddy) > 3){
          moved = true;
          e.preventDefault();
          view.x -= ddx / scale;
          view.y -= ddy / scale;
          clamp(); apply();
          lastMid = {x:pts[0].x, y:pts[0].y};
        }
      }
    }, { passive: false });

    function up(e){
      pointers.delete(e.pointerId);
      if (pointers.size < 2) lastDist = 0;
      if (pointers.size === 0) lastMid = null;
      else lastMid = [...pointers.values()][0];
    }
    stage.addEventListener('pointerup', up);
    stage.addEventListener('pointercancel', up);
    stage.addEventListener('pointerleave', up);

    // trackpad / mouse wheel
    stage.addEventListener('wheel', e=>{
      e.preventDefault();
      zoomAt(e.clientX, e.clientY, e.deltaY > 0 ? 1.12 : 0.89);
    }, { passive: false });

    // double-tap / dblclick to zoom in
    stage.addEventListener('dblclick', e=>{ zoomAt(e.clientX, e.clientY, 0.5); });

    const reset = document.getElementById('al-map-reset');
    if (reset) reset.addEventListener('click', (e)=>{
      e.stopPropagation();
      view = { ...base }; apply();
    });

    // expose so pin taps can ignore drags
    stage._didMove = ()=>moved;
    apply();
  }

  function escapeHtml(s){
    const d = document.createElement('div');
    d.textContent = s;
    return d.innerHTML;
  }

  function openLightbox(src){
    closeLightbox();
    const lb = document.createElement('div');
    lb.className = 'al-lightbox';
    lb.id = 'al-lightbox';
    lb.innerHTML = '<img src="' + src + '" alt=""/><button class="al-lb-close">&times;</button>';
    lb.addEventListener('click', closeLightbox);
    document.getElementById('al-root').appendChild(lb);
  }
  function closeLightbox(){
    const lb = document.getElementById('al-lightbox');
    if (lb) lb.remove();
  }

  // =================================================================
  // INIT
  // =================================================================
  async function loadGeo(){
    if (GEO_WORLD.length) return;
    try {
      const r = await fetch('assets/geo.json');
      const g = await r.json();
      GEO_WORLD = g.world; GEO_STATES = g.states;
    } catch(e){ GEO_WORLD = []; GEO_STATES = []; }
  }

  (async function init(){
    await loadGeo();
    await loadState();
    const now = Date.now();
    const nowIdx = LETTERS.findIndex(L => L.time > now);
    if (nowIdx === -1) activeDay = 4;
    else activeDay = Math.max(0, LETTERS[Math.max(0,nowIdx-1)].day);
    render();

    // Re-check the clock whenever the page becomes visible again (tab switch,
    // phone unlock, app resume). Mobile browsers suspend timers in the
    // background, so this is what guarantees a stale page catches up instantly.
    document.addEventListener('visibilitychange', ()=>{
      if (!document.hidden && !memOpen && !holdingNow) render();
    });
    window.addEventListener('focus', ()=>{ if (!memOpen && !holdingNow) render(); });
    window.addEventListener('pageshow', ()=>{ if (!memOpen && !holdingNow) render(); });

    // Background refresh flips letters from sealed -> arrived. Skip it while an
    // overlay is open so the memory carousel / chat never get yanked out from
    // under her mid-swipe; it resumes as soon as she closes them.
    setInterval(()=>{
      if (memOpen || holdingNow) return;
      if (document.getElementById('al-lightbox')) return;
      render();
    }, 15000);
  })();

})();
