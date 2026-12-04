// The monogram at the top of the hub and of every chapter: two initials from the
// book index, or a neutral mark when none are set.

import { esc } from '../util.js';

const RING = '<circle cx="60" cy="60" r="55" stroke="rgba(169,155,201,0.35)" stroke-width="1.5"/>';

export function markSVG(size, initials) {
  const letters = (initials || []).map((s) => Array.from(String(s || '').trim())[0] || '').filter(Boolean);
  const open = `<svg viewBox="0 0 120 120" width="${size}" height="${size}" xmlns="http://www.w3.org/2000/svg" fill="none" aria-hidden="true">${RING}`;
  if (letters.length === 2) {
    // Initials are text nodes, escaped: no author-supplied markup is ever rendered.
    const text = (x, fill, ch) =>
      `<text x="${x}" y="77" text-anchor="middle" font-family="'Space Grotesk',sans-serif" font-size="50" font-weight="500" fill="${fill}">${esc(ch.toUpperCase())}</text>`;
    return `${open}${text(44, '#a99bc9', letters[0])}${text(76, '#ece9f1', letters[1])}
      <line x1="38" y1="90" x2="82" y2="90" stroke="#8b7ab8" stroke-width="2.5" stroke-linecap="round"/></svg>`;
  }
  // Neutral: two interlocking rings.
  return `${open}
    <circle cx="50" cy="60" r="19" stroke="#a99bc9" stroke-width="3.5"/>
    <circle cx="70" cy="60" r="19" stroke="#ece9f1" stroke-width="3.5" opacity="0.9"/></svg>`;
}
