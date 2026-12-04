// The plaintext model and the scheduling maths, without a browser.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { describe, epochToWall, wallToEpoch } from '../../web/js/builder/tz.js';
import { normalizeChapter, normalizeIndex } from '../../web/js/store.js';
import { esc } from '../../web/js/util.js';

test('wall-clock times convert in the chosen zone, across daylight saving', () => {
  // Aruba has no daylight saving: always UTC-4.
  assert.equal(wallToEpoch('2026-12-06', '18:00', 'America/Aruba'), Date.parse('2026-12-06T18:00:00-04:00'));
  // New York: EST in December, EDT in July.
  assert.equal(wallToEpoch('2026-12-06', '18:00', 'America/New_York'), Date.parse('2026-12-06T18:00:00-05:00'));
  assert.equal(wallToEpoch('2026-07-04', '09:30', 'America/New_York'), Date.parse('2026-07-04T09:30:00-04:00'));
  // The morning after the clocks go back (Nov 1, 2026) and forward (Mar 8, 2026).
  assert.equal(wallToEpoch('2026-11-01', '08:00', 'America/New_York'), Date.parse('2026-11-01T08:00:00-05:00'));
  assert.equal(wallToEpoch('2026-03-08', '08:00', 'America/New_York'), Date.parse('2026-03-08T08:00:00-04:00'));
  assert.equal(wallToEpoch('2026-06-01', '00:00', 'Asia/Kolkata'), Date.parse('2026-06-01T00:00:00+05:30'));
  assert.equal(wallToEpoch('', '18:00', 'UTC'), null);
  assert.equal(wallToEpoch('2026-12-06', '', 'UTC'), null);
});

test('epoch -> wall clock -> epoch round-trips in several zones', () => {
  const ms = Date.parse('2026-12-06T22:00:00Z');
  for (const tz of ['America/New_York', 'America/Aruba', 'Europe/London', 'Asia/Tokyo', 'Australia/Sydney', 'UTC']) {
    const wall = epochToWall(ms, tz);
    assert.equal(wallToEpoch(wall.date, wall.time, tz), ms, tz);
  }
  assert.deepEqual(epochToWall(ms, 'America/Aruba'), { date: '2026-12-06', time: '18:00' });
  assert.deepEqual(epochToWall(Date.parse('2026-12-06T05:00:00Z'), 'America/New_York'), { date: '2026-12-06', time: '00:00' });
  assert.match(describe(ms, 'America/New_York'), /5:00/);
});

test('esc covers element and attribute contexts', () => {
  assert.equal(esc(`<img src=x onerror="a('b')">&`), '&lt;img src=x onerror=&quot;a(&#39;b&#39;)&quot;&gt;&amp;');
  assert.equal(esc(null), '');
  assert.equal(esc(7), '7');
});

test('normalizeChapter keeps a well-formed chapter intact', () => {
  const src = {
    title: 'Trip', dayLabels: ['Fri', 'Sat'], sass: ['No.'], memoryRelease: { firstBatch: 2, seed: 9 },
    entries: [
      { id: 'b', day: 1, time: 2000, quiz: { question: 'Q', options: [{ id: 'A', text: 'a' }, { id: 'B', text: 'b' }], correct: 'B', reactions: { A: { msg: 'no', burst: 'tears' } } } },
      { id: 'a', day: 0, time: 1000, body: 'hello', countdown: { target: '2099-01-01T00:00:00Z', label: 'L' } },
    ],
    memories: [{ title: 'M', photo: 'photo0000001', loc: { lat: 12.5, lng: -70, place: 'Aruba' }, newest: true }],
    builder: { tz: 'America/New_York', readerTz: 'America/Aruba' },
  };
  const ch = normalizeChapter(src, 'chapter00001');
  assert.equal(ch.id, 'chapter00001');
  assert.deepEqual(ch.entries.map((e) => e.id), ['a', 'b'], 'sorted by time');
  assert.equal(ch.entries[0].countdown.target, Date.parse('2099-01-01T00:00:00Z'));
  assert.equal(ch.entries[1].quiz.reactions.A.burst, 'tears');
  assert.deepEqual(ch.memories[0].loc, { lat: 12.5, lng: -70, place: 'Aruba' });
  assert.deepEqual(ch.builder, { tz: 'America/New_York', readerTz: 'America/Aruba' });
  assert.deepEqual(normalizeChapter(ch, 'chapter00001'), ch, 'idempotent');
});

test('normalizeChapter drops or neutralises anything that could break rendering', () => {
  const ch = normalizeChapter({
    title: { not: 'a string' },
    dayLabels: 'nope',
    entries: [
      { id: 'ok', day: 99, time: 5 },
      { id: 'bad id"><script>', day: 0, time: 5 },
      { id: 'dup', day: 0, time: 6 }, { id: 'dup', day: 0, time: 7 },
      { id: '_progress', day: 0, time: 8 },
      { id: 'notime', day: 0 },
      { id: 'mods', day: 0, time: 9, quiz: { options: 'x' }, vows: { items: [] }, reveal: { photo: '../../etc' },
        form: { fields: [{ label: 'L', type: 'weird', options: 'no' }] }, countdown: { target: 'never' },
        hold: { seconds: 1e9, burst: '<b>' }, art: 7, share: { sms: 'javascript:alert(1) +1 (555) 010-9999' } },
      null, 'string',
    ],
    memories: [{ photo: 'x"onerror=', loc: { lat: 'a', lng: 2 } }, 5],
  }, 'chapter00001');
  assert.deepEqual(ch.dayLabels, ['Day one']);
  assert.deepEqual(ch.entries.map((e) => e.id), ['ok', 'dup', 'mods']);
  assert.equal(ch.entries[0].day, 0, 'day clamped to the tabs that exist');
  const mods = ch.entries[2];
  assert.equal(mods.quiz, undefined);
  assert.equal(mods.vows, undefined);
  assert.equal(mods.reveal, undefined, 'a reveal needs a real photo id');
  assert.equal(mods.countdown, undefined);
  assert.deepEqual(mods.form.fields, [{ label: 'L', type: 'text', options: [], placeholder: '' }]);
  assert.equal(mods.hold.seconds, 120);
  assert.equal(mods.hold.burst, undefined);
  assert.equal(mods.share.sms, undefined, 'only a plain phone number survives');
  assert.equal(normalizeChapter({ entries: [{ id: 'a', time: 1, share: { sms: '+1 (555) 010-9999' } }] }, 'chapter00001').entries[0].share.sms, '+15550109999');
  assert.equal(ch.memories[0].photo, null);
  assert.equal(ch.memories[0].loc, undefined);
  assert.equal(typeof ch.title, 'string');
});

test('normalizeIndex keeps only valid chapters and single-character initials', () => {
  const idx = normalizeIndex({
    title: 'For Sam', initials: ['Mike', 'S', 'X'],
    chapters: [{ id: 'chapter00001', title: 'A', live: '2026-12-01T00:00:00Z', coverPhoto: 'bad' }, { id: 'no' }, null],
  });
  assert.deepEqual(idx.initials, ['M', 'S']);
  assert.equal(idx.chapters.length, 1);
  assert.equal(idx.chapters[0].live, Date.parse('2026-12-01T00:00:00Z'));
  assert.equal(idx.chapters[0].coverPhoto, null);
});

test('stripJpegMetadata removes EXIF, XMP, IPTC and comments, and keeps the image', async () => {
  const { stripJpegMetadata } = await import('../../web/js/photos.js');
  const seg = (marker, payload) => {
    const body = typeof payload === 'string' ? Array.from(payload, (ch) => ch.charCodeAt(0)) : payload;
    const len = body.length + 2;
    return [0xff, marker, len >> 8, len & 0xff, ...body];
  };
  const scan = [0xff, 0xda, 0x00, 0x02, 1, 2, 3, 0xff, 0xe1, 9, 0xff, 0xd9]; // image data may contain marker-like bytes
  const jpeg = new Uint8Array([
    0xff, 0xd8,
    ...seg(0xe0, 'JFIF\0\x01\x01'),
    ...seg(0xe1, 'Exif\0\0GPS 47.6062'),
    ...seg(0xe1, 'http://ns.adobe.com/xap/1.0/\0<x/>'),
    ...seg(0xe2, 'ICC_PROFILE\0\x01\x01data'),
    ...seg(0xe2, 'MPF\0other'),
    ...seg(0xed, 'Photoshop 3.0\0IPTC'),
    ...seg(0xee, 'Adobe\0d'),
    ...seg(0xfe, 'a comment'),
    ...seg(0xdb, [0, 1, 2, 3]),
    ...scan,
  ]);
  const out = stripJpegMetadata(jpeg);
  const text = Buffer.from(out).toString('latin1');
  for (const gone of ['Exif', 'GPS', 'adobe.com', 'MPF', 'Photoshop', 'a comment']) assert.equal(text.includes(gone), false, gone);
  for (const kept of ['JFIF', 'ICC_PROFILE', 'Adobe']) assert.equal(text.includes(kept), true, kept);
  assert.deepEqual(Array.from(out.subarray(out.length - scan.length - 8)), [...seg(0xdb, [0, 1, 2, 3]), ...scan]);
  assert.deepEqual(stripJpegMetadata(out), out, 'idempotent');
  const notJpeg = new Uint8Array([1, 2, 3, 4, 5]);
  assert.equal(stripJpegMetadata(notJpeg), notJpeg);
});
