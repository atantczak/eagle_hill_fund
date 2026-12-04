// Celebration effects: fireworks and falling emoji. Pure decoration.

const COLORS = ['#d8ae6c', '#a99bc9', '#e86a8f', '#6ad8c0', '#f0e08a', '#8b7ab8', '#ff9f6a'];

export const BURSTS = {
  kiss: ['\u{1F48B}', '\u{1F618}', '\u{1F49C}', '\u{1F48B}', '\u{1F618}'],
  flowers: ['\u{1F338}', '\u{1F33F}', '\u{1F490}', '\u{1F337}', '\u{1F33C}', '\u{1F339}'],
  tears: ['\u{1F979}', '\u{1F495}', '\u{1F622}', '\u{1F979}'],
  crying: ['\u{1F62D}', '\u{1F979}', '\u{1F62D}', '\u{1F49B}'],
  leaves: ['\u{1F343}', '\u{1F33F}', '\u{1F342}'],
};

export function fireworks(root) {
  if (!root) return;
  const shells = 9;
  for (let s = 0; s < shells; s++) {
    setTimeout(() => {
      const cx = 12 + Math.random() * 76; // vw
      const cy = 18 + Math.random() * 45; // vh
      const color = COLORS[Math.floor(Math.random() * COLORS.length)];
      const n = 26;
      for (let i = 0; i < n; i++) {
        const p = document.createElement('div');
        p.className = 'al-fw';
        const ang = (Math.PI * 2 * i) / n + Math.random() * 0.2;
        const spd = 90 + Math.random() * 130;
        p.style.left = cx + 'vw';
        p.style.top = cy + 'vh';
        p.style.background = color;
        p.style.setProperty('--fx', Math.cos(ang) * spd + 'px');
        p.style.setProperty('--fy', Math.sin(ang) * spd + 'px');
        p.style.animationDuration = 0.9 + Math.random() * 0.7 + 's';
        root.appendChild(p);
        setTimeout(() => p.remove(), 1900);
      }
    }, s * 260);
  }
}

export function emojiBurst(root, kind, count) {
  if (!root) return;
  const set = BURSTS[kind] || BURSTS.kiss;
  const n = count || 46;
  for (let i = 0; i < n; i++) {
    const el = document.createElement('div');
    el.className = 'al-kiss';
    el.textContent = set[i % set.length];
    el.style.left = Math.random() * 100 + 'vw';
    el.style.fontSize = 1.3 + Math.random() * 2.4 + 'rem';
    el.style.animationDelay = Math.random() * 0.7 + 's';
    el.style.animationDuration = 1.6 + Math.random() * 1.6 + 's';
    el.style.setProperty('--drift', Math.random() * 120 - 60 + 'px');
    el.style.setProperty('--spin', Math.random() * 720 - 360 + 'deg');
    root.appendChild(el);
    setTimeout(() => el.remove(), 3600);
  }
}
