// Memories tab: multi-file upload through the photo pipeline, then a caption card
// per photo. Photos are resized, stripped of metadata and encrypted before upload;
// a capture date and GPS position found in the original are used to prefill the
// (encrypted) caption fields.

import { confirmButton, h, replace } from '../dom.js';
import { pool } from '../photos.js';
import { area, checkbox, number, text } from './forms.js';

const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
const exifDate = (d) => (d ? `${MONTHS[d.month - 1] || ''} ${d.day}, ${d.year}`.trim() : '');

export function renderMemories(app, data, changed) {
  const root = h('div');
  const uploads = h('div');
  const list = h('div');

  const input = h('input', {
    type: 'file', accept: 'image/*', multiple: true, hidden: true,
    onchange: async () => {
      const files = Array.from(input.files);
      input.value = '';
      if (!files.length) return;
      const rowsUi = files.map((f) => {
        const bar = h('i');
        const label = h('span', {}, f.name.slice(0, 28));
        const row = h('div', { class: 'upload-item' }, label, h('div', { class: 'bar' }, bar));
        uploads.appendChild(row);
        return { row, bar, label };
      });
      // At most three at a time; each retries on its own.
      await pool(files, 3, async (file, i) => {
        const ui = rowsUi[i];
        try {
          const { id, exif } = await app.addPhoto(file, (p) => (ui.bar.style.width = Math.round(p * 100) + '%'));
          const memory = { title: '', date: exifDate(exif.date), text: '', photo: id };
          if (exif.lat !== null) memory.loc = { lat: exif.lat, lng: exif.lng, place: '' };
          data.memories.push(memory);
          changed(); // save the chapter once the photo is safely stored
          ui.row.remove();
          draw();
        } catch (err) {
          ui.row.classList.add('failed');
          const quota = err.code === 'quota_exceeded' || err.code === 'photo_limit';
          ui.label.textContent = `${file.name.slice(0, 20)}: ${quota ? err.message : err.message || 'failed'}`;
          ui.row.appendChild(h('button', { class: 'btn small ghost', type: 'button', onclick: () => ui.row.remove() }, 'Dismiss'));
        }
      });
    },
  });

  const draw = () => {
    replace(list, data.memories.length
      ? data.memories.map((m, i) => card(m, i))
      : h('div', { class: 'empty' }, 'No memories yet. Add photos and they will arrive in batches alongside your letters.'));
    app.photos.observe(list);
  };

  const card = (m, i) => {
    const loc = { place: m.loc?.place || '', lat: m.loc?.lat ?? '', lng: m.loc?.lng ?? '' };
    const syncLoc = () => {
      const lat = parseFloat(loc.lat), lng = parseFloat(loc.lng);
      if (Number.isFinite(lat) && Number.isFinite(lng) && Math.abs(lat) <= 90 && Math.abs(lng) <= 180) {
        m.loc = { lat, lng, place: loc.place.trim() };
      } else delete m.loc;
      changed();
    };
    const move = (delta) => {
      const j = i + delta;
      if (j < 0 || j >= data.memories.length) return;
      [data.memories[i], data.memories[j]] = [data.memories[j], data.memories[i]];
      changed();
      draw();
    };
    return h('div', { class: 'mem' },
      h('div', {},
        m.photo ? h('img', { alt: '', dataset: { photo: m.photo }, src: app.photos.cached(m.photo) || undefined }) : h('div', { class: 'thumb' }),
        h('div', { class: 'tools' },
          h('button', { class: 'icon-btn', type: 'button', title: 'Earlier', disabled: i === 0, onclick: () => move(-1) }, '↑'),
          h('button', { class: 'icon-btn', type: 'button', title: 'Later', disabled: i === data.memories.length - 1, onclick: () => move(1) }, '↓'))),
      h('div', {},
        text(m, 'title', changed, { label: 'Title', max: 120 }),
        text(m, 'date', changed, { label: 'Date', placeholder: 'August 29, 2026', max: 60 }),
        area(m, 'text', changed, { label: 'Caption', rows: 2, max: 2000 }),
        h('details', {},
          h('summary', { class: 'muted small' }, 'Place and more'),
          text(loc, 'place', syncLoc, { label: 'Place name', placeholder: 'Anacortes, WA', max: 120 }),
          h('div', { class: 'grid2' },
            text(loc, 'lat', syncLoc, { label: 'Latitude', placeholder: '48.5126', max: 12 }),
            text(loc, 'lng', syncLoc, { label: 'Longitude', placeholder: '-122.6127', max: 12 })),
          h('div', { class: 'hint' }, 'With a latitude and longitude the photo gets a pin on the map. They are filled in when the photo carried a location.'),
          area(m, 'info', changed, { label: 'About this place (behind the ! button)', rows: 2, max: 2000 }),
          checkbox(m, 'newest', changed, 'Hold this one back until the final entry')),
        confirmButton('Remove', 'Tap again to remove', () => {
          app.removePhoto(m.photo);
          data.memories.splice(i, 1);
          changed();
          draw();
        })));
  };

  draw();
  replace(root,
    h('section', { class: 'panel' },
      h('h3', {}, 'Photos'),
      h('p', {}, 'Each photo is resized, stripped of its metadata and encrypted on this device before it is uploaded.'),
      h('button', { class: 'btn primary block', type: 'button', onclick: () => input.click() }, '+ Add photos'),
      input, uploads),
    h('section', { class: 'panel' },
      h('h3', {}, 'Timed release'),
      number(data.memoryRelease, 'firstBatch', changed, {
        label: 'How many arrive with the first entry', min: 0, max: 500,
        hint: 'The rest are spread evenly across the later entries, in a shuffled order that is the same on every device.',
      })),
    list);
  return root;
}
