// Small form controls bound directly to a plain object: typing mutates
// obj[key] and calls changed(), which is what schedules the autosave.

import { h } from '../dom.js';

export function field(label, control, hint) {
  return h('label', { class: 'f' }, h('span', {}, label), control, hint ? h('small', {}, hint) : null);
}

export function text(obj, key, changed, { label, hint, placeholder = '', max = 2000, type = 'text', oninput } = {}) {
  const input = h('input', {
    type, value: obj[key] ?? '', placeholder, maxLength: max, autocomplete: 'off',
    oninput: () => {
      obj[key] = input.value;
      if (oninput) oninput(input.value);
      changed();
    },
  });
  return label ? field(label, input, hint) : input;
}

export function area(obj, key, changed, { label, hint, placeholder = '', rows = 4, max = 20000 } = {}) {
  const input = h('textarea', {
    rows, placeholder, maxLength: max, value: obj[key] ?? '',
    oninput: () => {
      obj[key] = input.value;
      changed();
    },
  });
  return label ? field(label, input, hint) : input;
}

// An array of strings edited as one item per line.
export function lines(obj, key, changed, { label, hint, placeholder = '', rows = 3 } = {}) {
  const input = h('textarea', {
    rows, placeholder, value: (obj[key] || []).join('\n'),
    oninput: () => {
      obj[key] = input.value.split('\n').map((s) => s.trim()).filter(Boolean);
      changed();
    },
  });
  return label ? field(label, input, hint) : input;
}

export function number(obj, key, changed, { label, hint, min = 0, max = 100000, step = 1 } = {}) {
  const input = h('input', {
    type: 'number', min, max, step, inputMode: 'decimal', value: obj[key] ?? '',
    oninput: () => {
      const v = parseFloat(input.value);
      if (Number.isFinite(v)) {
        obj[key] = Math.min(max, Math.max(min, v));
        changed();
      }
    },
  });
  return label ? field(label, input, hint) : input;
}

// options: [[value, label], ...]
export function select(obj, key, changed, options, { label, hint, onchange } = {}) {
  const sel = h('select', {
    onchange: () => {
      obj[key] = sel.value;
      if (onchange) onchange(sel.value);
      changed();
    },
  }, options.map(([value, text_]) => h('option', { value }, text_)));
  sel.value = obj[key] ?? '';
  return label ? field(label, sel, hint) : sel;
}

export function checkbox(obj, key, changed, labelText) {
  const box = h('input', {
    type: 'checkbox', checked: !!obj[key],
    onchange: () => {
      obj[key] = box.checked;
      changed();
    },
  });
  return h('label', { class: 'check' }, box, h('span', {}, labelText));
}

// A reorderable list of objects. renderRow(item, index, rerender) -> nodes.
export function rows(items, changed, { renderRow, newItem, addLabel = 'Add', itemLabel = 'Item', min = 0, max = 50 }) {
  const wrap = h('div', { class: 'rows' });
  const draw = () => {
    wrap.textContent = '';
    items.forEach((item, i) => {
      const move = (delta) => {
        const j = i + delta;
        if (j < 0 || j >= items.length) return;
        [items[i], items[j]] = [items[j], items[i]];
        changed();
        draw();
      };
      wrap.appendChild(
        h('div', { class: 'r' },
          h('div', { class: 'r-head' },
            h('span', {}, `${itemLabel} ${i + 1}`),
            h('button', { class: 'icon-btn', type: 'button', title: 'Move up', disabled: i === 0, onclick: () => move(-1) }, '↑'),
            h('button', { class: 'icon-btn', type: 'button', title: 'Move down', disabled: i === items.length - 1, onclick: () => move(1) }, '↓'),
            h('button', {
              class: 'icon-btn', type: 'button', title: 'Remove', disabled: items.length <= min,
              onclick: () => {
                items.splice(i, 1);
                changed();
                draw();
              },
            }, '×')),
          renderRow(item, i, draw)),
      );
    });
    if (items.length < max) {
      wrap.appendChild(
        h('button', {
          class: 'btn small', type: 'button',
          onclick: () => {
            items.push(newItem());
            changed();
            draw();
          },
        }, '+ ' + addLabel),
      );
    }
  };
  draw();
  return wrap;
}
