// The whole product, end to end, on a phone-sized browser against the local stack:
// an author creates and builds a book through the UI; a reader opens it in a
// separate browser context; then the security properties are checked from outside.
// (SPEC section 15, acceptance criteria 1 to 8.)
import { expect, test } from '@playwright/test';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const fixtures = join(dirname(fileURLToPath(import.meta.url)), 'fixtures');
const photo = (n) => join(fixtures, `photo${n}.jpg`);

// Strings typed into the book. None of them may ever appear in stored bytes.
const SECRET = {
  title: 'For Sam PLAINTEXT-TITLE',
  chapter: 'Aruba PLAINTEXT-CHAPTER',
  letter: 'PLAINTEXT-LETTER written in the builder',
  quizQ: 'PLAINTEXT-QUIZ where was our first date?',
  caption: 'PLAINTEXT-CAPTION on the first photo',
  place: 'PLAINTEXT-PLACE Seattle',
  hold: 'PLAINTEXT-HOLD revealed text',
  sealed: 'PLAINTEXT-SEALED until later',
  answer: 'PLAINTEXT-ANSWER typed by the reader',
  ask: 'PLAINTEXT-ASK send me a photo of you blowing a kiss',
};

test.describe.configure({ mode: 'serial' });

let authorCtx, author, readerCtx, reader;
let editLink, readLink, sid, chapterId;
const requests = []; // every request either browser makes

function watch(context) {
  context.on('request', (r) => requests.push({ url: r.url(), method: r.method() }));
}

const saved = (page) => expect(page.locator('#status')).toHaveText('Saved', { timeout: 20_000 });

test.beforeAll(async ({ browser }, testInfo) => {
  const use = testInfo.project.use;
  const options = {
    viewport: use.viewport, userAgent: use.userAgent, deviceScaleFactor: use.deviceScaleFactor,
    isMobile: use.isMobile, hasTouch: use.hasTouch, baseURL: use.baseURL,
  };
  authorCtx = await browser.newContext(options);
  readerCtx = await browser.newContext(options);
  watch(authorCtx);
  watch(readerCtx);
  author = await authorCtx.newPage();
  reader = await readerCtx.newPage();
  for (const page of [author, reader]) {
    page.on('pageerror', (e) => { throw new Error('page error: ' + e.message); });
    page.on('console', (m) => {
      // CSP violations surface here; a missing object (403) is expected in places.
      if (m.type() === 'error' && /Content Security Policy|Refused to/i.test(m.text())) {
        throw new Error('CSP violation: ' + m.text());
      }
    });
  }
});

test.afterAll(async () => {
  await authorCtx?.close();
  await readerCtx?.close();
});

test('create flow: invite code, two links, the warning must be acknowledged', async () => {
  await author.goto('/new');
  await expect(author.locator('#create')).toBeDisabled();
  await author.fill('#invite', 'WRONG-CODE-0000');
  await author.check('#adult');
  await author.click('#create');
  await expect(author.locator('#create-error')).toContainText('not valid');

  await author.fill('#invite', 'dev-invite'); // case and hyphens do not matter
  await author.click('#create');
  await expect(author.locator('#step-links')).toBeVisible();
  editLink = (await author.locator('#edit-link').textContent()).trim();
  readLink = (await author.locator('#read-link').textContent()).trim();
  expect(editLink).toMatch(/\/edit#e\.[A-Za-z0-9_-]{43}$/);
  expect(readLink).toMatch(/\/read#v\.[A-Za-z0-9_-]{43}$/);
  await expect(author.locator('#warning')).toContainText('There is no password reset');
  expect(await author.locator('#mail').getAttribute('href')).toMatch(/^mailto:\?subject=/);

  // Continuing is blocked until the warning is acknowledged.
  await expect(author.locator('#continue')).toHaveAttribute('aria-disabled', 'true');
  await author.locator('#continue').click({ force: true });
  await expect(author).toHaveURL(/\/new$/);
  await author.check('#ack');
  await author.click('#continue');
  await expect(author).toHaveURL(/\/edit/);
  await expect(author.locator('.tab.active')).toHaveText('Book');
});

test('builder: book details, a chapter, an entry with a quiz, three photos', async () => {
  // Book
  await author.getByLabel('Title', { exact: true }).fill(SECRET.title);
  await author.getByLabel('Your initial').fill('M');
  await author.getByLabel('Their initial').fill('S');
  await expect(author.locator('.linkbox').first()).toHaveText(readLink);
  await saved(author);

  // Chapter
  await author.click('.tab[data-tab="chapters"]');
  await author.getByRole('button', { name: '+ New chapter' }).click();
  await author.getByLabel('Title', { exact: true }).fill(SECRET.chapter);
  await saved(author);
  chapterId = new URL(author.url()).searchParams.get('c');
  expect(chapterId).toMatch(/^[A-Za-z0-9_-]{12}$/);

  // Memories: real files through the real pipeline (resize, strip, encrypt, presigned upload).
  await author.click('.subtab:has-text("Memories")');
  await author.locator('input[type=file][multiple]').setInputFiles([photo(1), photo(2), photo(3), join(fixtures, 'not-a-photo.jpg')]);
  await expect(author.locator('.mem')).toHaveCount(3, { timeout: 30_000 });
  await expect(author.locator('.upload-item.failed')).toContainText('Convert this photo to JPEG');
  // The photo that carried EXIF had its date and position read before the metadata was discarded.
  let withExif = null;
  for (let i = 0; i < 3; i++) {
    const card = author.locator('.mem').nth(i);
    if ((await card.getByLabel('Date').inputValue()) === 'July 4, 2021') withExif = card;
  }
  expect(withExif, 'one photo carried an EXIF date').not.toBeNull();
  await withExif.locator('summary').click();
  await expect(withExif.getByLabel('Latitude')).toHaveValue('47.6062');
  await expect(withExif.getByLabel('Longitude')).toHaveValue('-122.3321');
  await withExif.getByLabel('Caption').fill(SECRET.caption);
  await withExif.getByLabel('Place name').fill(SECRET.place);
  await withExif.getByLabel('Title', { exact: true }).fill('First photo');
  await author.getByLabel('How many arrive with the first entry').fill('2');
  await saved(author);

  // An entry, typed by hand, with a quiz added through the module form.
  await author.click('.subtab:has-text("Entries")');
  await author.getByRole('button', { name: '+ Add entry' }).first().click();
  await author.locator('input[type=date]').first().fill('2026-01-02');
  await author.locator('input[type=time]').first().fill('09:00');
  await author.locator('input[type=time]').first().blur();
  // Both zones are shown before anything is saved.
  await expect(author.locator('.when-result').first()).toContainText('Your time');
  await expect(author.locator('.when-result').first()).toContainText('Reader');
  await author.getByLabel('Letter').fill(SECRET.letter);
  const quiz = author.locator('details.module').filter({ hasText: 'Multiple choice' });
  await quiz.locator('summary').click();
  await quiz.getByText('Add multiple choice').click();
  await quiz.getByLabel('Question').fill(SECRET.quizQ);
  const choices = quiz.locator('.rows .r');
  await choices.nth(0).getByLabel('Text', { exact: true }).fill('The coffee place');
  await choices.nth(1).getByLabel('Text', { exact: true }).fill('The taco truck');
  await choices.nth(1).getByLabel('This is the right answer').check();
  await choices.nth(0).getByLabel('What to say if they pick this').fill('That was the second date.');
  await quiz.getByLabel('When they get it right').fill('Correct.');
  await quiz.getByLabel('When they get it wrong').fill('Nope.');
  await saved(author);
  await author.getByRole('button', { name: 'Done', exact: true }).click();
  await expect(author.locator('.list-item .chip', { hasText: 'Multiple choice' })).toHaveCount(1);
});

test('builder: the rest of the modules, one entry each, and a sealed entry', async () => {
  // Added through the app's own store module (same encryption, same API) rather than
  // forty more form fills; the forms themselves are exercised above and by the idea test.
  await author.goto(editLink);
  await saved(author);
  sid = await author.evaluate(async ({ chapterId, SECRET }) => {
    const [session, store] = await Promise.all([import('/js/session.js'), import('/js/store.js')]);
    const { keys } = await session.openSession('edit');
    const { chapter, rev } = await store.loadChapter(keys, chapterId);
    const photoId = chapter.memories[0].photo;
    const t = Date.parse('2026-01-02T15:00:00Z');
    const at = (h) => t + h * 3600000;
    chapter.entries.push(
      { id: 'hold', day: 0, time: at(1), hold: { prompt: 'Hold it.', button: 'Press and hold', seconds: 1, caption: 'One second', reveal: SECRET.hold, burst: 'kiss' } },
      { id: 'chal', day: 0, time: at(2), challenge: { lines: ['A bat and a ball cost $1.10.', 'How much is the ball?'], seconds: 30, accept: ['0.05', '5 cents'], rightMsg: 'Fine. You win.', wrongMsg: 'I WIN', timeoutMsg: 'TIME' } },
      { id: 'vows', day: 0, time: at(3), vows: { names: ['Mike', 'Sam'], items: [{ q: 'I will drive.', a: 'Mike' }, { q: 'We are not lost.', a: 'Sam' }] } },
      { id: 'form', day: 0, time: at(4), form: { title: 'A short form', subtitle: '', fields: [
        { label: 'Pick one', type: 'single', options: ['Option one', 'Option two'] },
        { label: 'Pick any', type: 'multi', options: ['A', 'B', 'C'] },
        { label: 'Anything else?', type: 'text', placeholder: 'Type here' }], closing: 'Form complete.', footnote: '' } },
      { id: 'rev', day: 0, time: at(5), reveal: { photo: photoId, prompt: 'What is this?', grades: [[20, 'A'], [30, 'B']], failGrade: 'F', needAll: [['purple', 'gradient']], partialMsg: 'Warm.', wrongMsg: 'No.', answer: 'A gradient.' } },
      { id: 'guess', day: 0, time: at(6), guesses: { buttonLabel: 'Tap', items: [{ q: 'What do I notice first?', a: 'Your laugh.' }], closing: 'See you soon.' },
        countdown: { target: Date.parse('2099-01-01T00:00:00Z'), label: 'Until the next one', note: 'Counting.' } },
      { id: 'art', day: 0, time: at(7), art: 'family-globe', body: 'A drawing.', bullets: ['one', 'two'], outro: 'Closing line.',
        photoAsk: { prompt: SECRET.ask, button: 'Send the kiss', thanks: 'Caught it.' } },
      { id: 'gone', day: 0, time: at(8), expiresAt: at(9), expiredNote: 'You missed this one.', body: 'never seen' },
      // Sealed for another hour from now.
      { id: 'sealed', day: 0, time: Date.now() + 3600000, body: SECRET.sealed },
    );
    await store.saveChapter(keys, chapter, rev);
    return keys.sid;
  }, { chapterId, SECRET });
  expect(sid).toMatch(/^[A-Za-z0-9_-]{22}$/);

  await author.goto(editLink.replace('/edit', `/edit?c=${chapterId}`));
  await expect(author.locator('.list-item')).toHaveCount(10);
  for (const name of ['Hold to reveal', 'Timed challenge', 'Who said it', 'Form', 'Photo reveal', 'Guess then reveal', 'Countdown', 'Drawing', 'Expires', 'Photo request']) {
    await expect(author.locator('.chip', { hasText: name }).first()).toBeVisible();
  }
});

test('idea library: filter, then add a pre-filled entry to the chapter', async () => {
  await author.click('.tab[data-tab="ideas"]');
  await expect(author.locator('.idea')).toHaveCount(43);
  await author.click('.filter:has-text("Flirty")');
  const flirty = await author.locator('.idea').count();
  expect(flirty).toBeGreaterThan(3);
  expect(flirty).toBeLessThan(43);
  await author.click('.filter:has-text("Hold to reveal")');
  await author.locator('.idea[data-idea="hold-it"] button').click();
  // Lands in the entry editor with placeholder copy to rewrite.
  await expect(author.locator('.crumb h2')).toHaveText('Entry');
  const hold = author.locator('details.module').filter({ hasText: 'Hold to reveal' });
  await expect(hold.locator('summary .on')).toHaveText('On');
  await hold.locator('summary').click();
  await expect(hold.getByLabel('What appears when it opens')).toHaveValue(/Placeholder: rewrite/);
  // Not wanted in this book: delete it again (two taps).
  await author.locator('.crumb button', { hasText: 'Delete' }).click();
  await author.locator('.crumb button', { hasText: 'Tap again to delete' }).click();
  await expect(author.locator('.list-item')).toHaveCount(10);
  await saved(author);
});

test('reader: a fresh browser opens the link and every module works', async () => {
  await reader.clock.install(); // real time for now; advanced later to test unlocking
  await reader.goto(readLink);
  await expect(reader.locator('.hub h1')).toHaveText(SECRET.title);
  await expect(reader.locator('.hub .mark text')).toHaveText(['M', 'S']);
  await reader.click('.hub .card');
  await expect(reader.locator('.al-hero h1')).toHaveText(SECRET.chapter);

  const cards = reader.locator('.al-letters > .al-env');
  await expect(cards).toHaveCount(10);
  await expect(reader.locator('.al-env.locked')).toHaveCount(1); // sealed for another hour
  await expect(reader.locator('.al-env.expired')).toContainText('You missed this one.');
  await expect(reader.locator('.al-nextup')).toContainText('Next one arrives today');
  await expect(reader.locator('body')).not.toContainText(SECRET.sealed);

  // Tapping the sealed card only gets sass.
  await reader.locator('.al-env.locked').click();
  await expect(reader.locator('.al-toast')).toBeVisible();

  // Open everything that has arrived. Opening re-renders, so always take the first unopened.
  const unopened = reader.locator('.al-env.unopened');
  await expect(unopened).toHaveCount(8);
  for (let i = 0; i < 8; i++) await unopened.first().click();
  await expect(reader.locator('.al-env.opened')).toHaveCount(8);
  const entry = (id) => reader.locator(`.al-env.opened[data-toggle="${id}"]`);

  // Text + multiple choice (built by hand in the builder)
  await expect(reader.locator('.al-body-text').first()).toHaveText(SECRET.letter);
  const quiz = reader.locator('.al-quiz');
  await expect(quiz.locator('.al-quiz-q')).toHaveText(SECRET.quizQ);
  await quiz.locator('.al-quiz-opt', { hasText: 'The coffee place' }).click();
  await expect(quiz.locator('.al-quiz-feedback')).toContainText('That was the second date.');
  await expect(quiz.locator('.al-quiz-opt.right')).toHaveCount(0); // the answer is not given away
  await quiz.locator('.al-quiz-opt', { hasText: 'The taco truck' }).click();
  await expect(quiz.locator('.al-quiz-feedback.right')).toHaveText('Correct.');

  // Hold to reveal
  const holdBtn = entry('hold').locator('.al-hold-btn');
  await holdBtn.dispatchEvent('pointerdown', { pointerId: 1, bubbles: true });
  await expect(entry('hold').locator('.al-hold-body')).toHaveText(SECRET.hold, { timeout: 5000 });

  // Timed challenge
  await entry('chal').locator('.al-ch-input').fill('$0.05');
  await entry('chal').locator('.al-ch-go').click();
  await expect(entry('chal').locator('.al-ch-verdict.right')).toHaveText('Fine. You win.');

  // Who said it
  await entry('vows').locator('.al-vow-row').nth(0).locator('.al-vow-btn', { hasText: 'Mike' }).click();
  await entry('vows').locator('.al-vow-row').nth(1).locator('.al-vow-btn', { hasText: 'Mike' }).click();
  await expect(entry('vows').locator('.al-vow-score')).toHaveText('1 / 2');

  // Form
  await entry('form').locator('.al-ff-opt', { hasText: 'Option two' }).click();
  await entry('form').locator('.al-ff-opt', { hasText: /^\s*B\s*$/ }).click();
  await entry('form').locator('.al-ff-text').fill(SECRET.answer);
  await entry('form').locator('.al-ff-text').blur();
  await expect(entry('form').locator('.al-share-box')).toContainText('Anything else?: ' + SECRET.answer);
  await expect(entry('form').locator('.al-form-done')).toHaveText('Form complete.');
  await entry('form').locator('[data-send]').click();
  await expect(entry('form').locator('[data-send]')).toHaveText('Sent');

  // Photo reveal: the photo is decrypted in the browser and shown from a blob URL
  const revImg = entry('rev').locator('.al-rev-frame img');
  await expect(revImg).toHaveAttribute('src', /^blob:/);
  await entry('rev').locator('.al-rev-input').fill('no idea');
  await entry('rev').locator('[data-revgo]').click();
  await expect(entry('rev').locator('.al-rev-msg')).toHaveText('No.');
  await entry('rev').locator('.al-rev-input').fill('a purple thing');
  await entry('rev').locator('[data-revgo]').click();
  await expect(entry('rev').locator('.al-rev-grade')).toHaveText(/^[AB]$/);
  await expect(entry('rev').locator('.al-rev-answer')).toHaveText('A gradient.');

  // Guess then reveal + countdown
  await entry('guess').locator('.al-g-btn').click();
  await expect(entry('guess').locator('.al-g-a')).toHaveText('Your laugh.');
  await expect(entry('guess').locator('.al-g-closing')).toHaveText('See you soon.');
  await expect(entry('guess').locator('.al-cd-cell')).toHaveCount(4);
  expect(Number(await entry('guess').locator('.al-cd b[data-u="d"]').textContent())).toBeGreaterThan(20000);

  // Drawing from the built-in library, bullets, outro
  await expect(entry('art').locator('.al-art svg')).toBeVisible();
  await expect(entry('art').locator('.al-bullets li')).toHaveText(['one', 'two']);
  await expect(entry('art').locator('.al-outro')).toHaveText('Closing line.');

  // Photo request: the reader sends a photo back; it is encrypted here and shown from a blob URL
  const ask = entry('art').locator('.al-pa');
  await expect(ask.locator('.al-pa-prompt')).toHaveText(SECRET.ask);
  await expect(ask.locator('.al-pa-btn')).toHaveText('Send the kiss');
  await ask.locator('[data-photoask]').setInputFiles(join(fixtures, 'not-a-photo.jpg'));
  await expect(ask.locator('.al-pa-err')).toContainText('Convert this photo to JPEG');
  await ask.locator('[data-photoask]').setInputFiles(photo(2));
  await expect(ask.locator('.al-pa-photo img')).toHaveAttribute('src', /^blob:/, { timeout: 30_000 });
  await expect(ask.locator('.al-pa-thanks')).toHaveText('Caught it.');
  await expect(ask.locator('.al-pa-btn')).toHaveText('Send a different one');

  // Memories: every photo is released (all but the sealed entry have arrived), decrypted lazily
  await reader.click('#al-mem-tab');
  const mem = reader.locator('.al-mem-card');
  const count = await mem.count();
  expect(count).toBeGreaterThanOrEqual(2);
  await expect(mem.first().locator('img')).toHaveAttribute('src', /^blob:/);
  expect(await mem.first().locator('img').evaluate((img) => img.decode().then(() => img.naturalWidth))).toBeGreaterThan(100);
  // The uploaded image was resized to at most 1600 px and carries no metadata.
  const stripped = await reader.evaluate(async (chapterId) => {
    const [session, store, api, crypto] = await Promise.all([
      import('/js/session.js'), import('/js/store.js'), import('/js/api.js'), import('/js/crypto.js'),
    ]);
    const { keys } = await session.openSession('read');
    const { chapter } = await store.loadChapter(keys, chapterId);
    const out = [];
    for (const m of chapter.memories) {
      const res = await api.fetchData(keys.sid, 'p/' + m.photo);
      const bytes = new Uint8Array(await crypto.open(keys.key, 'p/' + m.photo, res.bytes));
      const bitmap = await createImageBitmap(new Blob([bytes], { type: 'image/jpeg' }));
      const text = new TextDecoder('latin1').decode(bytes);
      out.push({ w: bitmap.width, h: bitmap.height, exif: text.includes('Exif'), jpeg: bytes[0] === 0xff && bytes[1] === 0xd8 });
    }
    return out;
  }, chapterId);
  expect(stripped.length).toBe(3);
  for (const p of stripped) {
    expect(p.jpeg).toBe(true);
    expect(p.exif).toBe(false);
    expect(Math.max(p.w, p.h)).toBeLessThanOrEqual(1600);
  }
  // Map: loaded on demand, one pin for the photo that had a position
  expect(requests.some((r) => r.url.endsWith('/assets/geo.json'))).toBe(false);
  await reader.click('#al-map-btn');
  await expect(reader.locator('.al-map-svg .al-geo-world path').first()).toBeAttached();
  expect(requests.some((r) => r.url.endsWith('/assets/geo.json'))).toBe(true);
  await reader.click('#al-mem-close');
});

test('reader: a sealed entry unlocks when its time comes, without a reload', async () => {
  await expect(reader.locator('.al-env.locked')).toHaveCount(1);
  await reader.clock.fastForward('01:01:00');
  await expect(reader.locator('.al-env.locked')).toHaveCount(0);
  await reader.locator('.al-env.unopened').click();
  await expect(reader.locator('.al-env.opened[data-toggle="sealed"] .al-body-text')).toHaveText(SECRET.sealed);
  // The background refresh did not wipe the answers already given.
  await expect(reader.locator('.al-env.opened[data-toggle="form"] .al-ff-text')).toHaveValue(SECRET.answer);
});

test('preview mode is honoured only with an edit secret', async () => {
  const page = await readerCtx.newPage();
  // A reader adding ?preview=1 to their link gets nothing extra.
  await page.goto(readLink.replace('/read', `/read?c=${chapterId}&preview=1`));
  await expect(page.locator('.al-env.expired')).toHaveCount(1);
  await expect(page.locator('#al-reset-btn')).toHaveCount(0);
  await page.close();
  // The author's preview unlocks everything and shows the reset control.
  const preview = await authorCtx.newPage();
  await preview.goto(editLink.replace('/edit', `/read?c=${chapterId}&preview=1`));
  await expect(preview.locator('.al-env.locked')).toHaveCount(0);
  await expect(preview.locator('.al-env.expired')).toHaveCount(0);
  await expect(preview.locator('#al-reset-btn')).toBeVisible();
  await expect(preview.locator('.al-preview-note')).toBeVisible();
  // The author cannot answer their own photo request.
  await preview.locator('.al-env.unopened').first().waitFor();
  for (let n = await preview.locator('.al-env.unopened').count(); n > 0; n--) await preview.locator('.al-env.unopened').first().click();
  await expect(preview.locator('.al-pa-note')).toBeVisible();
  await expect(preview.locator('[data-photoask]')).toHaveCount(0);
  await preview.close();
});

test('answers: the author sees progress and the reader’s answers, decrypted', async () => {
  // Progress is debounced by five seconds and flushed when the page is hidden.
  await reader.clock.fastForward('00:00:10');
  await expect.poll(async () => {
    await author.goto(editLink.replace('/edit', '/edit?tab=answers'));
    const section = author.locator(`section[data-chapter="${chapterId}"]`);
    await expect(section).toBeVisible();
    return section.locator('.progress').textContent();
  }, { timeout: 30_000 }).toMatch(/Opened 9 of 10, last at /);
  const section = author.locator(`section[data-chapter="${chapterId}"]`);
  await expect(section.locator('.answer', { hasText: 'A short form' })).toContainText('Anything else?: ' + SECRET.answer);
  await expect(section.locator('.answer', { hasText: 'A short form' })).toContainText('Pick one: Option two');
  // Sent automatically when each one completed:
  await expect(section.locator('.answer', { hasText: SECRET.quizQ })).toContainText('(got it)');
  await expect(section.locator('.answer', { hasText: 'Result: correct' })).toBeVisible();
  await expect(section.locator('.answer', { hasText: 'Score: 1 / 2' })).toBeVisible();
  await expect(section.locator('.answer', { hasText: /Grade: [AB] in/ })).toBeVisible();
  // The photo the reader sent back, decrypted in the author's browser.
  const reply = section.locator('.answer', { hasText: 'Photo: sent' }).locator('.answer-photo img');
  await expect(reply).toHaveAttribute('src', /^blob:/, { timeout: 20_000 });
  expect(await reply.evaluate((img) => img.decode().then(() => img.naturalWidth))).toBeGreaterThan(100);
});

test('a reader cannot use any author route', async () => {
  const results = await reader.evaluate(async ({ sid, chapterId }) => {
    const [session, crypto] = await Promise.all([import('/js/session.js'), import('/js/crypto.js')]);
    const { keys } = await session.openSession('read');
    const view = crypto.authHeader(keys);
    const forged = view.replace('Bearer v.', 'Bearer e.'); // the view token dressed as an edit token
    const body = new Uint8Array(64); body.set([76, 78, 49]);
    const call = async (method, path, auth, extra = {}) =>
      (await fetch(path, { method, headers: { Authorization: auth, ...extra.headers }, body: extra.body })).status;
    const out = { role: keys.role, hasEdit: 'tEdit' in keys || 'E' in keys, statuses: [] };
    for (const auth of [view, forged]) {
      out.statuses.push(
        await call('PUT', `/api/books/${sid}/index`, auth, { headers: { 'If-Rev': '1' }, body }),
        await call('PUT', `/api/books/${sid}/chapters/${chapterId}`, auth, { headers: { 'If-Rev': '1' }, body }),
        await call('DELETE', `/api/books/${sid}/chapters/${chapterId}`, auth),
        await call('POST', `/api/books/${sid}/photos`, auth, { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ photoId: 'photo0000001', size: 1000 }) }),
        await call('DELETE', `/api/books/${sid}/photos/photo0000001`, auth),
        await call('GET', `/api/books/${sid}/responses`, auth),
        await call('DELETE', `/api/books/${sid}`, auth),
      );
    }
    return out;
  }, { sid, chapterId });
  expect(results.role).toBe('view');
  expect(results.hasEdit).toBe(false);
  expect(results.statuses).toEqual(Array(14).fill(404));
  // And the builder refuses a reader link outright.
  const page = await readerCtx.newPage();
  await page.goto(readLink.replace('/read', '/edit'));
  await expect(page.locator('#fatal')).toContainText('This is a reader link');
  await page.close();
});

test('stored bytes contain none of the plaintext', async () => {
  const dump = await author.evaluate(async ({ sid, chapterId }) => {
    const [session, api, crypto] = await Promise.all([import('/js/session.js'), import('/js/api.js'), import('/js/crypto.js')]);
    const { keys } = await session.openSession('edit');
    const { items } = await api.listResponses(keys);
    const index = await (await import('/js/store.js')).loadChapter(keys, chapterId);
    const reply = await (await import('/js/store.js')).loadResponse(keys, chapterId, 'art');
    const rels = ['index', 'c/' + chapterId, ...items.map((i) => i.key), ...index.chapter.memories.map((m) => 'p/' + m.photo), 'p/' + reply.photo];
    const out = [];
    for (const rel of rels) {
      const res = await fetch(`/d/${sid}/${rel}.enc`, { cache: 'no-store' });
      const bytes = new Uint8Array(await res.arrayBuffer());
      out.push({
        rel, status: res.status, size: bytes.length, cache: res.headers.get('cache-control'),
        magic: new TextDecoder().decode(bytes.subarray(0, 3)),
        text: new TextDecoder('latin1').decode(bytes),
        // The secrets themselves must not be in storage either.
        hasKey: new TextDecoder('latin1').decode(bytes).includes(crypto.b64u(keys.V)),
      });
    }
    return out;
  }, { sid, chapterId });
  expect(dump.length).toBeGreaterThanOrEqual(2 + 6 + 3 + 1); // index, chapter, answers + progress, photos
  for (const obj of dump) {
    expect(obj.status, obj.rel).toBe(200);
    expect(obj.magic, obj.rel).toBe('LN1');
    expect(obj.hasKey, obj.rel).toBe(false);
    for (const [name, plain] of Object.entries(SECRET)) {
      expect(obj.text.includes(plain), `${name} found in ${obj.rel}`).toBe(false);
      expect(obj.text.includes('PLAINTEXT'), `plaintext marker in ${obj.rel}`).toBe(false);
    }
    expect(obj.text.includes('JFIF') || obj.text.includes('Exif'), `image header in ${obj.rel}`).toBe(false);
    expect(obj.cache, obj.rel).toBe(obj.rel.startsWith('p/') ? 'public, max-age=2592000, immutable' : 'no-cache');
  }
});

test('a second book cannot read or change the first', async ({ browser }, testInfo) => {
  const ctx = await browser.newContext({ baseURL: testInfo.project.use.baseURL });
  watch(ctx);
  const other = await ctx.newPage();
  await other.goto('/new');
  await other.fill('#invite', 'DEV-INVITE');
  await other.check('#adult');
  await other.click('#create');
  await expect(other.locator('#step-links')).toBeVisible();
  const result = await other.evaluate(async ({ sid, chapterId }) => {
    const [session, crypto, api, store] = await Promise.all([
      import('/js/session.js'), import('/js/crypto.js'), import('/js/api.js'), import('/js/store.js'),
    ]);
    const { keys } = await session.openSession('edit'); // the second book's own keys
    const out = { sameSid: keys.sid === sid, decrypted: [], api: [] };
    // Even handed the first book's storage id, its objects do not decrypt...
    for (const rel of ['index', 'c/' + chapterId]) {
      const res = await api.fetchData(sid, rel, { fresh: true });
      try { await crypto.open(keys.key, rel, res.bytes); out.decrypted.push(rel); } catch { /* expected */ }
    }
    // ...and its tokens open nothing on the first book.
    const body = new Uint8Array(64); body.set([76, 78, 49]);
    for (const [method, path] of [['PUT', `/api/books/${sid}/index`], ['GET', `/api/books/${sid}/responses`],
      ['PUT', `/api/books/${sid}/responses/${chapterId}/form`], ['DELETE', `/api/books/${sid}`]]) {
      for (const auth of [crypto.authHeader(keys, 'edit'), crypto.authHeader(keys, 'view')]) {
        const res = await fetch(path, { method, headers: { Authorization: auth, 'If-Rev': '1' }, body: method === 'PUT' ? body : undefined });
        out.api.push(res.status);
      }
    }
    // Nothing lists books or objects.
    out.listing = [(await fetch('/d/')).status, (await fetch(`/d/${sid}/`)).status, (await fetch('/api/books')).status];
    out.ownIndex = (await store.loadIndex(keys)) !== null;
    return out;
  }, { sid, chapterId });
  expect(result.sameSid).toBe(false);
  expect(result.decrypted).toEqual([]);
  expect(result.api).toEqual(Array(8).fill(404));
  expect(result.listing).toEqual([403, 403, 405]);
  expect(result.ownIndex).toBe(true);
  await ctx.close();
});

test('an edit made in another tab is not overwritten', async () => {
  await author.goto(editLink.replace('/edit', '/edit?tab=book'));
  const second = await authorCtx.newPage();
  await second.goto(editLink.replace('/edit', '/edit?tab=book'));
  await second.getByLabel('Subtitle').fill('changed in the second tab');
  await saved(second);
  await author.getByLabel('Subtitle').fill('changed in the first tab, too late');
  await expect(author.locator('#notice')).toContainText('changed in another tab');
  await expect(author.getByLabel('Subtitle')).toHaveValue('changed in the second tab');
  await second.close();
});

test('no request leaves the app origin except the photo upload', async ({ baseURL }) => {
  const origin = new URL(baseURL).origin;
  const foreign = requests.filter((r) => !r.url.startsWith(origin + '/') && !r.url.startsWith('blob:') && !r.url.startsWith('data:'));
  // The only foreign requests are presigned POSTs of ciphertext to the storage host:
  // three photos from the author and one sent back by the reader.
  expect(foreign.length).toBe(4);
  const hosts = new Set(foreign.map((r) => new URL(r.url).origin));
  expect(hosts.size).toBe(1);
  expect(foreign.every((r) => r.method === 'POST')).toBe(true);
  // The secret is never in a path or query string.
  const secrets = [editLink.split('#')[1].slice(2), readLink.split('#')[1].slice(2)];
  for (const r of requests) for (const s of secrets) expect(r.url.includes(s), r.url).toBe(false);
  // Sanity: reads go straight to /d/; the only API reads are the author's answer listing
  // (and this suite's own probe of /api/books).
  expect(requests.some((r) => r.url.includes(`/d/${sid}/index.enc`))).toBe(true);
  expect(requests.filter((r) => r.url.includes('/api/') && r.method === 'GET' && !r.url.endsWith('/responses') && !r.url.endsWith('/api/books')).length).toBe(0);
});

test('deleting the book removes everything, for both links', async () => {
  const urls = await author.evaluate(async ({ sid, chapterId }) => {
    const [session, api, store] = await Promise.all([import('/js/session.js'), import('/js/api.js'), import('/js/store.js')]);
    const { keys } = await session.openSession('edit');
    const { items } = await api.listResponses(keys);
    const { chapter } = await store.loadChapter(keys, chapterId);
    const reply = await store.loadResponse(keys, chapterId, 'art');
    return ['index', 'c/' + chapterId, ...items.map((i) => i.key), ...chapter.memories.map((m) => 'p/' + m.photo), 'p/' + reply.photo]
      .map((rel) => `/d/${sid}/${rel}.enc`);
  }, { sid, chapterId });
  expect(urls.length).toBeGreaterThanOrEqual(12);

  await author.goto(editLink.replace('/edit', '/edit?tab=book'));
  const del = author.locator('button', { hasText: 'Delete this book forever' });
  await expect(del).toBeDisabled();
  await author.getByLabel('Type DELETE to confirm').fill('DELETE');
  await del.click();
  await expect(author.locator('#view')).toContainText('Book deleted');

  const statuses = await author.evaluate(
    async (list) => Promise.all(list.map(async (u) => (await fetch(u, { cache: 'no-store' })).status)), urls);
  for (const s of statuses) expect([403, 404]).toContain(s);

  await reader.goto(readLink);
  await expect(reader.locator('.boot')).toContainText('There is nothing at this link');
  await author.goto(editLink);
  await expect(author.locator('#fatal')).toContainText('There is no book at this link');
});
