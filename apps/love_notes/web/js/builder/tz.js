// Scheduling. Every time in a book is stored as epoch milliseconds, and is picked
// as a date, a clock time and an explicit IANA time zone. The result is always
// shown back in both the author's and the reader's zone before it is saved:
// time zone mistakes were the most common error in the original project.

import { h, replace } from '../dom.js';

const FALLBACK_ZONES = [
  'America/New_York', 'America/Chicago', 'America/Denver', 'America/Phoenix', 'America/Los_Angeles',
  'America/Anchorage', 'Pacific/Honolulu', 'America/Toronto', 'America/Vancouver', 'America/Mexico_City',
  'America/Aruba', 'America/Puerto_Rico', 'America/Sao_Paulo', 'Europe/London', 'Europe/Dublin',
  'Europe/Paris', 'Europe/Berlin', 'Europe/Madrid', 'Europe/Rome', 'Europe/Athens', 'Africa/Johannesburg',
  'Asia/Dubai', 'Asia/Kolkata', 'Asia/Singapore', 'Asia/Hong_Kong', 'Asia/Tokyo', 'Australia/Sydney',
  'Pacific/Auckland', 'UTC',
];

let zoneCache = null;
export function zones() {
  if (!zoneCache) {
    let list = [];
    try {
      list = Intl.supportedValuesOf('timeZone');
    } catch {
      /* older browsers */
    }
    zoneCache = list.length ? list : FALLBACK_ZONES;
    if (!zoneCache.includes('UTC')) zoneCache = [...zoneCache, 'UTC'];
  }
  return zoneCache;
}

export function localZone() {
  try {
    return Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC';
  } catch {
    return 'UTC';
  }
}

export function validZone(tz) {
  if (!tz) return false;
  try {
    new Intl.DateTimeFormat('en-US', { timeZone: tz });
    return true;
  } catch {
    return false;
  }
}

function parts(ms, tz) {
  const fmt = new Intl.DateTimeFormat('en-US', {
    timeZone: tz, hourCycle: 'h23',
    year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', second: '2-digit',
  });
  const out = {};
  for (const p of fmt.formatToParts(new Date(ms))) out[p.type] = p.value;
  return out;
}

// Offset of `tz` from UTC at instant `ms`, in milliseconds.
function offsetAt(ms, tz) {
  const p = parts(ms, tz);
  const asUtc = Date.UTC(+p.year, +p.month - 1, +p.day, +p.hour % 24, +p.minute, +p.second);
  return asUtc - Math.floor(ms / 1000) * 1000;
}

// "2026-12-06", "18:00" on the wall clock in `tz` -> epoch ms (null if incomplete).
export function wallToEpoch(date, time, tz) {
  const d = /^(\d{4})-(\d{2})-(\d{2})$/.exec(date || '');
  const t = /^(\d{2}):(\d{2})/.exec(time || '');
  if (!d || !t) return null;
  const guess = Date.UTC(+d[1], +d[2] - 1, +d[3], +t[1], +t[2]);
  let ms = guess - offsetAt(guess, tz);
  const again = guess - offsetAt(ms, tz); // settle across a daylight-saving change
  if (again !== ms) ms = again;
  return ms;
}

export function epochToWall(ms, tz) {
  const p = parts(ms, tz);
  return { date: `${p.year}-${p.month}-${p.day}`, time: `${String(+p.hour % 24).padStart(2, '0')}:${p.minute}` };
}

// "Sun, Dec 6, 6:00 PM AST"
export function describe(ms, tz) {
  return new Intl.DateTimeFormat(undefined, {
    timeZone: tz, weekday: 'short', month: 'short', day: 'numeric', year: 'numeric',
    hour: 'numeric', minute: '2-digit', timeZoneName: 'short',
  }).format(new Date(ms));
}

export function shortTime(ms, tz) {
  return new Intl.DateTimeFormat(undefined, {
    timeZone: tz, weekday: 'short', month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit',
  }).format(new Date(ms));
}

const pretty = (tz) => tz.replace(/_/g, ' ');

function zoneSelect(value, onChange, { sameLabel } = {}) {
  const sel = h('select', { onchange: () => onChange(sel.value) });
  if (sameLabel) sel.appendChild(h('option', { value: '' }, sameLabel));
  const list = zones().includes(value) || !value ? zones() : [value, ...zones()];
  for (const z of list) sel.appendChild(h('option', { value: z }, pretty(z)));
  sel.value = value || '';
  return sel;
}

// A date + time + zone picker bound to one epoch value.
//   prefs: { tz, readerTz } shared by the chapter (mutated when the zones change)
//   onChange(ms | null), onPrefs() when the chapter's zones were changed
export function timeField({ label, value, prefs, onChange, onPrefs, optional = false, hint = '' }) {
  if (!validZone(prefs.tz)) prefs.tz = localZone();
  if (prefs.readerTz && !validZone(prefs.readerTz)) prefs.readerTz = '';
  let ms = typeof value === 'number' ? value : null;
  const wall = ms === null ? { date: '', time: '' } : epochToWall(ms, prefs.tz);

  const date = h('input', { type: 'date', value: wall.date, 'aria-label': label + ' date' });
  const time = h('input', { type: 'time', value: wall.time, 'aria-label': label + ' time' });
  const result = h('div', { class: 'when-result', role: 'status' });

  const show = () => {
    if (ms === null) {
      replace(result, optional ? 'Not set.' : 'Pick a date and a time.');
      return;
    }
    const readerTz = prefs.readerTz || prefs.tz;
    replace(
      result,
      h('span', { class: 'tzline' }, h('span', { class: 'label' }, 'Your time: '), h('b', {}, describe(ms, prefs.tz))),
      h('span', { class: 'tzline' },
        h('span', { class: 'label' }, readerTz === prefs.tz ? 'Reader (same zone): ' : 'Reader’s time: '),
        h('b', {}, describe(ms, readerTz))),
    );
  };
  const recompute = () => {
    const next = wallToEpoch(date.value, time.value, prefs.tz);
    if (next === null && !(optional && !date.value && !time.value)) {
      show();
      return; // incomplete: keep the last good value
    }
    ms = next;
    show();
    onChange(ms);
  };
  date.addEventListener('change', recompute);
  time.addEventListener('change', recompute);

  const zone = zoneSelect(prefs.tz, (tz) => {
    prefs.tz = tz;
    if (onPrefs) onPrefs();
    recompute(); // the wall-clock time stays; the instant moves with the zone
  });
  const reader = zoneSelect(prefs.readerTz, (tz) => {
    prefs.readerTz = tz;
    if (onPrefs) onPrefs();
    show();
  }, { sameLabel: 'Same as mine' });

  const clear = optional
    ? h('button', { class: 'btn small ghost', type: 'button', onclick: () => {
        date.value = ''; time.value = ''; ms = null; show(); onChange(null);
      } }, 'Clear')
    : null;

  show();
  return h('div', { class: 'when' },
    h('div', { class: 'f-label' }, label),
    h('div', { class: 'grid2' }, date, time),
    h('div', { class: 'grid2', style: 'margin-top:.6rem' },
      h('label', { class: 'f', style: 'margin:0' }, h('span', {}, 'Time zone these are in'), zone),
      h('label', { class: 'f', style: 'margin:0' }, h('span', {}, 'Reader will be in a different time zone'), reader)),
    result,
    hint ? h('div', { class: 'hint' }, hint) : null,
    clear,
  );
}
