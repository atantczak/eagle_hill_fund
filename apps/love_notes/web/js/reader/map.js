// The memories map: an SVG of the world with a pin per photo that has a place,
// plus pinch-zoom and pan. The outline data (geo.json) is only fetched the first
// time the map is opened.

let geo = null;
let geoJob = null;

export function geoLoaded() {
  return geo !== null;
}

export function loadGeo() {
  if (geo) return Promise.resolve(geo);
  if (!geoJob) {
    geoJob = fetch('assets/geo.json')
      .then((r) => r.json())
      .then((g) => {
        geo = { world: g.world || [], states: g.states || [] };
        return geo;
      })
      .catch(() => {
        geo = { world: [], states: [] };
        return geo;
      });
  }
  return geoJob;
}

// `order` is the list of visible memory indices; `memories` the chapter's memories.
export function mapHtml(order, memories, esc) {
  const pts = order.map((i) => ({ i, m: memories[i] })).filter((o) => o.m.loc);
  if (!pts.length) {
    return `<div class="al-mem-empty">No mapped locations yet.<br/><span>More arrive with the letters.</span></div>`;
  }
  if (!geo) return `<div class="al-mem-empty">Loading the map…</div>`;

  // bounds with padding
  let minX = 999, maxX = -999, minY = 999, maxY = -999;
  pts.forEach((p) => {
    const x = p.m.loc.lng, y = -p.m.loc.lat;
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  });
  let w = maxX - minX, h = maxY - minY;
  const pad = Math.max(w, h) * 0.18 + 2;
  minX -= pad; maxX += pad; minY -= pad; maxY += pad;
  w = maxX - minX; h = maxY - minY;
  // keep aspect close to the panel (roughly 3:4 tall on mobile)
  const targetAR = 0.82;
  if (w / h > targetAR) {
    const nh = w / targetAR, cy = (minY + maxY) / 2;
    minY = cy - nh / 2; maxY = cy + nh / 2; h = nh;
  } else {
    const nw = h * targetAR, cx = (minX + maxX) / 2;
    minX = cx - nw / 2; maxX = cx + nw / 2; w = nw;
  }

  const world = geo.world.map((d) => `<path d="${esc(d)}"/>`).join('');
  const states = geo.states.map((d) => `<path d="${esc(d)}"/>`).join('');
  const dotR = Math.max(w, h) * 0.012;
  const dots = pts
    .map((p) => {
      const x = p.m.loc.lng, y = -p.m.loc.lat;
      return `<g class="al-pin" data-mi="${p.i}">
        <circle cx="${x}" cy="${y}" r="${dotR * 2.4}" fill="transparent"/>
        <circle cx="${x}" cy="${y}" r="${dotR * 1.9}" class="al-pin-halo"/>
        <circle cx="${x}" cy="${y}" r="${dotR}" class="al-pin-dot"/>
      </g>`;
    })
    .join('');

  const placeCount = new Set(pts.map((p) => p.m.loc.place)).size;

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

// Pinch-zoom and pan. Sets stage._didMove so a pin tap can ignore a drag.
export function initMapGestures(root) {
  const svg = root.querySelector('#al-map-svg');
  const stage = root.querySelector('#al-map-stage');
  if (!svg || !stage) return;

  const base = {
    x: parseFloat(svg.dataset.bx), y: parseFloat(svg.dataset.by),
    w: parseFloat(svg.dataset.bw), h: parseFloat(svg.dataset.bh),
  };
  let view = { ...base };
  const MIN_W = base.w / 40; // max zoom in
  const MAX_W = base.w * 1.6; // slight zoom out past the fit

  function apply() {
    svg.setAttribute('viewBox', `${view.x} ${view.y} ${view.w} ${view.h}`);
    // keep pins a constant on-screen size as we zoom
    const k = view.w / base.w;
    root.querySelectorAll('.al-pin').forEach((g) => {
      const dot = g.querySelector('.al-pin-dot');
      const cx = parseFloat(dot.getAttribute('cx'));
      const cy = parseFloat(dot.getAttribute('cy'));
      g.setAttribute('transform', `translate(${cx} ${cy}) scale(${k}) translate(${-cx} ${-cy})`);
    });
  }

  function clamp() {
    view.w = Math.min(MAX_W, Math.max(MIN_W, view.w));
    view.h = view.w * (base.h / base.w);
    // don't let it wander too far off the data
    const maxOffX = base.w * 0.9, maxOffY = base.h * 0.9;
    const cx = view.x + view.w / 2, cy = view.y + view.h / 2;
    const bcx = base.x + base.w / 2, bcy = base.y + base.h / 2;
    if (cx < bcx - maxOffX) view.x = bcx - maxOffX - view.w / 2;
    if (cx > bcx + maxOffX) view.x = bcx + maxOffX - view.w / 2;
    if (cy < bcy - maxOffY) view.y = bcy - maxOffY - view.h / 2;
    if (cy > bcy + maxOffY) view.y = bcy + maxOffY - view.h / 2;
  }

  const fit = () => {
    const r = svg.getBoundingClientRect();
    return { r, scale: Math.min(r.width / view.w, r.height / view.h) };
  };

  // client point -> svg user coords, allowing for preserveAspectRatio letterboxing
  function toUser(clientX, clientY) {
    const { r, scale } = fit();
    const dw = r.width - view.w * scale, dh = r.height - view.h * scale;
    return {
      x: view.x + (clientX - r.left - dw / 2) / scale,
      y: view.y + (clientY - r.top - dh / 2) / scale,
    };
  }

  function zoomAt(clientX, clientY, factor) {
    const p = toUser(clientX, clientY);
    const nw = view.w * factor;
    const ratio = nw / view.w;
    view.x = p.x - (p.x - view.x) * ratio;
    view.y = p.y - (p.y - view.y) * ratio;
    view.w = nw;
    clamp();
    apply();
  }

  const pointers = new Map();
  let lastDist = 0, lastMid = null, moved = false;

  stage.addEventListener('pointerdown', (e) => {
    try { stage.setPointerCapture(e.pointerId); } catch { /* synthetic pointer */ }
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    moved = false;
    if (pointers.size === 1) lastMid = { x: e.clientX, y: e.clientY };
  });

  stage.addEventListener('pointermove', (e) => {
    if (!pointers.has(e.pointerId)) return;
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    const pts = [...pointers.values()];
    if (pts.length === 2) {
      e.preventDefault();
      moved = true;
      const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
      const mid = { x: (pts[0].x + pts[1].x) / 2, y: (pts[0].y + pts[1].y) / 2 };
      if (lastDist) {
        zoomAt(mid.x, mid.y, lastDist / dist);
        if (lastMid) {
          const { scale } = fit();
          view.x -= (mid.x - lastMid.x) / scale;
          view.y -= (mid.y - lastMid.y) / scale;
          clamp();
          apply();
        }
      }
      lastDist = dist;
      lastMid = mid;
    } else if (pts.length === 1 && lastMid) {
      const { scale } = fit();
      const ddx = pts[0].x - lastMid.x, ddy = pts[0].y - lastMid.y;
      if (Math.abs(ddx) > 3 || Math.abs(ddy) > 3) {
        moved = true;
        e.preventDefault();
        view.x -= ddx / scale;
        view.y -= ddy / scale;
        clamp();
        apply();
        lastMid = { x: pts[0].x, y: pts[0].y };
      }
    }
  }, { passive: false });

  function up(e) {
    pointers.delete(e.pointerId);
    if (pointers.size < 2) lastDist = 0;
    lastMid = pointers.size === 0 ? null : [...pointers.values()][0];
  }
  stage.addEventListener('pointerup', up);
  stage.addEventListener('pointercancel', up);
  stage.addEventListener('pointerleave', up);

  // trackpad / mouse wheel
  stage.addEventListener('wheel', (e) => {
    e.preventDefault();
    zoomAt(e.clientX, e.clientY, e.deltaY > 0 ? 1.12 : 0.89);
  }, { passive: false });

  // double-tap / dblclick to zoom in
  stage.addEventListener('dblclick', (e) => zoomAt(e.clientX, e.clientY, 0.5));

  const reset = root.querySelector('#al-map-reset');
  if (reset) reset.addEventListener('click', (e) => {
    e.stopPropagation();
    view = { ...base };
    apply();
  });

  stage._didMove = () => moved;
  apply();
}
