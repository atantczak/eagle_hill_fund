# Chapter schema (reference engine)

This documents the JSON the reference engine renders. In the new app the same
structure is produced by the builder and stored encrypted; see SPEC.md.

Everything lives in `/chapters/<id>/`. Nothing else needs to change except one
line in `chapters/index.json`.

## 1. Make the folder

    chapters/weekend/
      chapter.json
      img/            (optional photos)

## 2. Write chapter.json

```json
{
  "id": "weekend",
  "title": "Weekend",
  "subtitle": "three nights",
  "footer": "For you",
  "dayLabels": ["Friday", "Saturday", "Sunday"],
  "sass": ["Not yet.", "Patience."],
  "memoryRelease": { "firstBatch": 4, "seed": 12345 },
  "entries": [ ... ],
  "memories": [ ... ]
}
```

`dayLabels` are the tabs. `sass` are the toasts shown when she taps something
sealed. `memoryRelease` controls how photos drip out (omit `memories` entirely
if the chapter has none: the Memories button disappears).

## 3. Entries (the cards on each day tab)

Every entry needs `id`, `day` (index into dayLabels), and `time` (epoch ms).
Get the time with: `new Date('2026-11-14T18:00:00-05:00').getTime()`

Then add any of these modules. Mix freely in one entry.

**Text**
```json
{ "id":"A1", "day":0, "time":1778000000000,
  "title":"Friday", "body":"Line one.\n\nLine two.", "outro":"Closing line." }
```

**Bullets**
```json
{ "bullets":["first","second","- indented sub-point"] }
```

**Multiple choice**: wrong answers never reveal the right one; she keeps guessing.
```json
{ "quiz": {
    "question":"Which one?",
    "options":[{"id":"A","text":"..."},{"id":"B","text":"..."}],
    "correct":"B",
    "correctMsg":"Right.",
    "wrongMsg":"Nope. Again.",
    "burst":"kiss",
    "reactions": { "A": { "msg":"custom line for A", "burst":"tears" } }
} }
```
`burst` options: `kiss`, `flowers`, `tears`, `crying`, `leaves`.

**Timed free response**
```json
{ "challenge": {
    "lines":["Question line 1","Question line 2"],
    "seconds":15,
    "accept":["5","$5","five"],
    "rightMsg":"...", "wrongMsg":"...", "timeoutMsg":"..."
} }
```

**Who-said-it**
```json
{ "vows": { "names":["Me","You"], "items":[ {"q":"a quote","a":"Me"}, {"q":"another","a":"You"} ] } }
```

**Photo reveal**: image zooms out from the center while a clock runs.
```json
{ "reveal": {
    "img":"img/mystery.webp",
    "prompt":"What was the occasion?",
    "grades":[[20,"A"],[30,"B"],[40,"C"],[50,"D"]],
    "failGrade":"F",
    "needAll":[["ferry","boat"],["wedding","married"]],
    "partialMsg":"Warm.", "wrongMsg":"No.",
    "answer":"The real answer."
} }
```
`needAll` is a list of groups; she must hit at least one word from every group.

**Drawing**
```json
{ "art":"family-globe" }
```
Art lives in `assets/art.json` as raw SVG. Add more keys there.

## 4. Memories (optional)

```json
{ "title":"Rooftop", "date":"August 29, 2026", "text":"caption",
  "img":"img/rooftop.webp",
  "loc": { "lat":48.5126, "lng":-122.6127, "place":"Anacortes, WA" },
  "info":"Longer blurb behind the ! button.",
  "newest": true }
```
`loc` puts it on the map. `newest: true` pins it to the final entry's batch.

## 5. Register it

In `chapters/index.json`:

```json
{ "id":"weekend", "title":"Weekend", "date":"2026",
  "blurb":"One line for the hub card.",
  "cover":"chapters/weekend/img/cover.webp",
  "live":"2026-11-14T08:00:00-05:00" }
```

`live` hides the chapter from the hub until that moment. Omit for always visible.

## Preview mode

Add `?preview=1` to any URL to unlock everything and show the reset button:

    /index.html?preview=1
    /chapter.html?c=anniversary&preview=1

## Image prep

Keep photos ~1400px wide, WebP, quality 88:

    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(src))
    im.thumbnail((1400, 1400))
    im.convert('RGB').save('out.webp', quality=88, method=6)

---

## New module types (added for the Aruba chapter)

**Hold to reveal**: she must press and hold for N seconds before the text appears.
```json
{ "hold": {
    "prompt":"Shown above the button.",
    "button":"Press and hold",
    "seconds":5,
    "caption":"Five seconds",
    "reveal":"The text that appears after she holds it."
} }
```

**Intake form**: a fillable checklist. Answers persist.
```json
{ "form": {
    "title":"...", "subtitle":"...",
    "fields":[
      { "label":"Pick one", "type":"single", "options":["a","b"] },
      { "label":"Pick many", "type":"multi",  "options":["a","b"] },
      { "label":"Free text", "type":"text", "placeholder":"..." }
    ],
    "closing":"Shown once every field is answered.",
    "footnote":"Small italic line at the bottom."
} }
```

**Guess then reveal**: she guesses, taps, sees your real answer.
```json
{ "guesses": {
    "intro":"Rules.",
    "buttonLabel":"Guessed it? Tap.",
    "items":[ {"q":"question","a":"your answer"} ],
    "closing":"Shown after all are revealed."
} }
```

**Countdown**: live ticking clock to a moment.
```json
{ "countdown": {
    "target":"2026-12-06T18:00:00-04:00",
    "label":"Until you land",
    "note":"Shown under the clock.",
    "doneNote":"Shown once it hits zero."
} }
```

**Expiring entry**: add to any entry. Unopened after `expiresAt`, it is gone for good.
```json
{ "expiresAt": 1765000000000,
  "expiredNote":"You were out too late.",
  "arrivedLabel":"Open this one now" }
```
An entry with `expiresAt` renders red and pulsing while it is live.

**arrivedLabel**: overrides "A letter has arrived" on any sealed-but-available card.

A "Next one arrives Friday at 11:45 AM" line now shows automatically under each
day's cards. A chapter with no `memories` hides the Memories button entirely.

**Share answers**: appears automatically on any entry with a `form`, `quiz`,
`challenge`, `vows`, or `reveal`, once she has answered something. Compiles her
answers into plain text with a copy button so she can paste them into a text.

```json
{ "share": {
    "heading":"Theoretical Intake Form: my answers",
    "instruction":"Line shown above the text block.",
    "sms":"+15551234567"
} }
```
`sms` is optional. With a number, a "Text it to me" button opens Messages with
the answers already typed and addressed. Without it, only the copy button shows.
Set `"share": false` on an entry to suppress it.
