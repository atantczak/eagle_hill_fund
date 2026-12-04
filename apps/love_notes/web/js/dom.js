// h('div', { class: 'x', onclick: fn }, child, 'text', [more]) -> element.
// Text children become text nodes, so nothing passed here is ever parsed as HTML.

export function h(tag, props, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
    else if (k === 'class') el.className = v;
    else if (k === 'dataset') Object.assign(el.dataset, v);
    else if (k in el && k !== 'list' && k !== 'form') el[k] = v;
    else el.setAttribute(k, v === true ? '' : v);
  }
  append(el, kids);
  return el;
}

export function append(el, kids) {
  for (const kid of kids.flat(Infinity)) {
    if (kid === null || kid === undefined || kid === false) continue;
    el.appendChild(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return el;
}

export function replace(el, ...kids) {
  el.textContent = '';
  return append(el, kids);
}

let toastTimer = null;
export function toast(text, ms = 2600) {
  document.querySelector('.toast')?.remove();
  const t = h('div', { class: 'toast', role: 'status' }, text);
  document.body.appendChild(t);
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.remove(), ms);
}

// A destructive button that needs a second tap within four seconds.
export function confirmButton(label, armedLabel, action, cls = 'btn small bad') {
  let timer = null;
  const btn = h('button', {
    class: cls, type: 'button',
    onclick: () => {
      if (btn.dataset.armed === '1') {
        clearTimeout(timer);
        btn.dataset.armed = '0';
        btn.textContent = label;
        action();
        return;
      }
      btn.dataset.armed = '1';
      btn.textContent = armedLabel;
      timer = setTimeout(() => {
        btn.dataset.armed = '0';
        btn.textContent = label;
      }, 4000);
    },
  }, label);
  return btn;
}
