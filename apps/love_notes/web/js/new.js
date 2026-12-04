// Create flow (/new): invite code -> new secrets in this browser -> two links.

import * as api from './api.js';
import { deriveFromEdit, formatSecret, newEditSecret } from './crypto.js';
import { linkFor, rememberSecret } from './session.js';
import { emptyIndex, saveIndex } from './store.js';
import { $, copyText } from './util.js';

const invite = $('#invite');
const adult = $('#adult');
const create = $('#create');
const error = $('#create-error');

const ready = () => {
  create.disabled = !(adult.checked && invite.value.trim().length >= 4);
};
invite.addEventListener('input', ready);
adult.addEventListener('change', ready);

const MESSAGES = {
  invite_invalid: 'That invite code is not valid or has been used up.',
  rate_limited: 'Too many attempts from this connection. Try again in an hour.',
  network: 'Could not reach the server. Check your connection and try again.',
};

create.addEventListener('click', async () => {
  create.disabled = true;
  create.textContent = 'Creating…';
  error.hidden = true;
  try {
    // The secret is made here and never leaves this browser.
    const E = newEditSecret();
    const keys = await deriveFromEdit(E);
    await api.createBook(keys, invite.value);
    // Write an empty index straight away so the book exists for both links.
    await saveIndex(keys, emptyIndex(), 0);
    rememberSecret({ role: 'edit', bytes: E });
    showLinks(keys);
  } catch (err) {
    error.hidden = false;
    error.textContent = MESSAGES[err.code] || 'Something went wrong. Try again.';
    create.textContent = 'Create my book';
    ready();
  }
});

function showLinks(keys) {
  const editLink = linkFor('edit', keys.E);
  const readLink = linkFor('view', keys.V);
  $('#step-invite').hidden = true;
  $('#step-links').hidden = false;
  $('#edit-link').textContent = editLink;
  $('#read-link').textContent = readLink;

  const wire = (btn, text, label) =>
    btn.addEventListener('click', async () => {
      btn.textContent = (await copyText(text)) ? 'Copied' : 'Select the link above and copy it';
      setTimeout(() => (btn.textContent = label), 2400);
    });
  wire($('#copy-edit'), editLink, 'Copy edit link');
  wire($('#copy-read'), readLink, 'Copy reader link');

  // mailto: opens the author's own mail app; nothing goes through this site.
  const body =
    `My Love Notes links.\n\nEDIT LINK (keep private; this is the only key):\n${editLink}\n\n` +
    `READER LINK (send to my partner):\n${readLink}\n\nThere is no password reset. If the edit link is lost, the book cannot be recovered.`;
  $('#mail').href = 'mailto:?subject=' + encodeURIComponent('My Love Notes links') + '&body=' + encodeURIComponent(body);

  const go = $('#continue');
  go.href = 'edit#' + formatSecret('edit', keys.E);
  const gate = () => go.setAttribute('aria-disabled', $('#ack').checked ? 'false' : 'true');
  $('#ack').addEventListener('change', gate);
  go.addEventListener('click', (e) => {
    if (!$('#ack').checked) {
      e.preventDefault();
      $('#ack').focus();
      $('#warning').scrollIntoView({ block: 'center' });
    }
  });
  window.scrollTo(0, 0);
}
