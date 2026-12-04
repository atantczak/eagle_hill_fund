// Landing page: open a pasted link, or resume the book this device remembers.

import { formatSecret, parseSecret } from './crypto.js';
import { storedSecret } from './session.js';
import { $ } from './util.js';

const view = storedSecret('view');
const edit = storedSecret('edit');
if (view || edit) {
  $('#resume').hidden = false;
  if (view) {
    $('#resume-read').hidden = false;
    $('#resume-read').href = 'read#' + formatSecret('view', view.bytes);
  }
  if (edit) {
    $('#resume-edit').hidden = false;
    $('#resume-edit').href = 'edit#' + formatSecret('edit', edit.bytes);
  }
}

function openLink() {
  const raw = $('#link').value.trim();
  const at = raw.indexOf('#');
  const secret = parseSecret(at === -1 ? raw : raw.slice(at));
  const err = $('#link-error');
  if (!secret) {
    err.hidden = false;
    err.textContent = 'That does not look like a complete link. Copy all of it, including everything after the # sign.';
    return;
  }
  // Only the secret is taken from what was pasted; the destination is always this site.
  location.href = (secret.role === 'edit' ? 'edit#' : 'read#') + formatSecret(secret.role, secret.bytes);
}

$('#open').addEventListener('click', openLink);
$('#link').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') openLink();
});
