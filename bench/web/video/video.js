'use strict';
// Upload, tap, wait, save. The computer that serves this page does the work, or the phone itself
// when phone-video.js is on the page (the phone-only build).
const local = window.PhoneVideo;
const link = window.PhoneLink;   // shares the design and the video with the camera page
const $ = id => document.getElementById(id);
// The phone's camera page keeps the key from the QR code under the same name.
const key = new URLSearchParams(location.hash.slice(1)).get('key') || localStorage.getItem('visualizeit_server_key') || '';
if (key) localStorage.setItem('visualizeit_server_key', key);
const bearer = `Bearer ${key || 'local'}`;
if (location.hash.includes('key=')) history.replaceState(null, '', location.pathname);

let job = null;          // what the server says about the video
let upload = null;       // the running XMLHttpRequest
let picture = null;      // the shown moment
let spot = null;         // {x, y, frame, outline}
let design = 'sample';
let own = null;          // the user's picture
let preview = null;     // the chosen moment with the design really on the object
let asked = 0;           // the newest outline request, so that late answers are dropped
let loading = 0;         // the same for the shown moment

const show = name => {
  for (const id of ['pick', 'send', 'place', 'work', 'finish']) $(id).hidden = id !== name;
  $('restart').hidden = name === 'pick' || name === 'send' || name === 'work';
  if (name !== 'finish') $('result').pause();
  scrollTo(0, 0);
};
const problem = text => { $('problem').hidden = !text; $('problem').textContent = text || ''; };
const bar = (id, share) => { $(id).style.transform = `scaleX(${share})`; };

async function call(path, body, picture) {
  if (local) return local.call(path, body);
  let answer;
  try {
    answer = await fetch('/api/video' + path, body && {
      method: 'POST', headers: {Authorization: bearer, 'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  } catch {
    throw Object.assign(new Error('The computer cannot be reached. Check that VisualizeIT is still running and on the same network.'), {offline: true});
  }
  if (answer.ok && picture) return answer.blob();
  const data = await answer.json().catch(() => ({}));
  if (!answer.ok) throw Object.assign(new Error(data.error || 'Something went wrong. Try again.'), {code: answer.status});
  return data;
}

// ------------------------------------------------------------------- upload

$('video').addEventListener('change', event => {
  const file = event.target.files[0];
  event.target.value = '';
  if (!file) return;
  if (local) return openHere(file);
  problem('');
  show('send');
  bar('sent', 0);
  $('sentNote').textContent = 'Starting';
  const request = upload = new XMLHttpRequest();
  request.open('POST', '/api/video');
  request.setRequestHeader('Authorization', bearer);
  request.setRequestHeader('Content-Type', 'application/octet-stream');
  request.upload.onprogress = e => {
    if (!e.lengthComputable) return;
    bar('sent', e.loaded / e.total);
    const mb = n => (n / 1048576).toFixed(n < 10485760 ? 1 : 0);
    $('sentNote').textContent = e.loaded < e.total ? `${mb(e.loaded)} of ${mb(e.total)} MB` : 'Opening the video';
  };
  const fail = text => { upload = null; show('pick'); problem(text); };
  request.onload = () => {
    let data = {};
    try { data = JSON.parse(request.responseText); } catch { /* explained below */ }
    if (request.status !== 201) return fail(data.error || 'The upload failed. Try again.');
    upload = null;
    open(data);
  };
  request.onerror = () => fail('The upload stopped. Check the connection and try again.');
  request.onabort = () => { upload = null; show('pick'); };
  request.send(file);
});
$('cancelSend').onclick = () => upload && upload.abort();

/** Open a video on the phone itself, and put the design back where `place` says it was. */
async function openHere(file, place) {
  problem('');
  show('send');
  bar('sent', 0);
  $('sending').textContent = 'Opening';
  $('cancelSend').hidden = true;
  // Kept for when the person leaves to make a design and comes back.
  if (!place) link?.saveVideo(file);
  try { open(await local.open(file, text => { $('sentNote').textContent = text; }), place); }
  catch (error) { link?.dropVideo(); $('continue').hidden = true; show('pick'); problem(error.message); }
}

function open(data, place) {
  job = data;
  spot = early = picture = null;
  $('finding').hidden = true;
  $('moment').max = job.frames - 1;
  // A place from the camera page has a time, one from here a frame.
  const at = place?.spot;
  $('moment').value = at ? at.frame ?? Math.round(at.time * job.frames / job.seconds) : 0;
  if (place) { $('scale').value = place.scale ?? 80; $('rotate').value = place.rotate ?? 0; early = at && {x: at.x, y: at.y}; }
  moved = place?.moved || [0, 0];
  for (const id in read) level($(id));
  show('place');
  ready();
  frame();
  getReady();
}

// The computer starts on the camera path right after the upload. Say how far it is.
async function getReady() {
  const mine = job.id;
  while (job && job.id === mine && !job.solved && !job.unsolvable && !$('place').hidden) {
    ready();
    await new Promise(r => setTimeout(r, 1000));
    if (!job || job.id !== mine || $('place').hidden) return;
    try { job = await call(`/${mine}`); } catch { /* the next try or button will tell */ }
  }
  ready();
  renew();
}

// ---------------------------------------------------------- moment and object

let shown = 0, early = null;   // the moment on screen, and a tap made before there was one
let moved = [0, 0];   // how far the design was dragged from the middle in the camera page, in percent
async function frame() {
  const turn = ++loading, n = +$('moment').value;
  const image = new Image();
  try {
    image.src = local ? await local.frame(n) : `/api/video/${job.id}/frame?n=${n}`;
    await image.decode(); } catch {
    if (turn !== loading) return;
    early = null; $('finding').hidden = true;
    problem('This moment could not be loaded. Move the slider a little.');
    return;
  }
  if (turn !== loading) return;
  picture = image; shown = n;
  $('view').dataset.frame = n;
  draw();
  if (early) { const at = early; early = null; tap(at); }
}
let slow;
$('moment').addEventListener('input', () => {
  // A finished tap stays: the design is shown at every other moment too.
  if (!spot || !spot.outline) { spot = early = null; asked++; $('finding').hidden = true; }
  ready(); renew();
  clearTimeout(slow);
  slow = setTimeout(frame, 120);
});

$('view').addEventListener('click', event => {
  const box = $('view').getBoundingClientRect();
  const at = {x: Math.min(.9999, Math.max(0, (event.clientX - box.left) / box.width)),
              y: Math.min(.9999, Math.max(0, (event.clientY - box.top) / box.height))};
  moved = [0, 0];
  if (picture) return tap(at);
  early = at;
  $('finding').hidden = false;
});

// The tap belongs to the picture it was made on, even while the slider's next one is loading.
async function tap(point) {
  const turn = ++asked, at = {...point, frame: shown};
  spot = {...at, outline: null}; preview = null;
  problem('');
  $('finding').hidden = false;
  ready(); draw();
  try {
    const found = await call(`/${job.id}/outline`, at);
    if (turn !== asked) return;
    spot.outline = found.outline;
  } catch (error) {
    if (turn !== asked) return;
    spot = null;
    problem(error.message);
  }
  $('finding').hidden = true;
  ready(); draw(); renew();
  if (local && spot) { job.solved = false; getReady(); }
  remember();
}

/** Keep where the design is, so that it is still there after a visit to the camera page. */
function remember() {
  const at = spot || early && {...early, frame: +$('moment').value};
  return link?.savePlace({spot: at && {x: at.x, y: at.y, frame: at.frame}, scale: +$('scale').value, rotate: +$('rotate').value, moved});
}

function ready() {
  const ok = spot && spot.outline && (design !== 'own' || own);
  $('start').disabled = !ok;
  $('start').textContent = ok ? 'Make the video' : spot && !spot.outline ? 'Finding the object' : 'Tap the object first';
  $('placeTitle').textContent = preview ? 'Adjust the design' : 'Tap the object';
  $('state').textContent = !job ? '' : job.unsolvable || (!job.solved ? `Exact preview: ${Math.round(job.done * 100)}%`
    : busy && !preview ? 'Placing the design' : preview && !local ? 'Shading is added in the video' : '');
}

function draw() {
  if (!picture) return;
  const view = $('view'), g = view.getContext('2d'), w = view.width = picture.naturalWidth, h = view.height = picture.naturalHeight;
  g.drawImage(preview || picture, 0, 0, w, h);
  if (preview) return;
  if (!spot || spot.frame !== +$('moment').value) return;
  if (!spot.outline) {
    g.fillStyle = '#ff9e70'; g.beginPath(); g.arc(spot.x * w, spot.y * h, w / 60, 0, 7); g.fill();
    return;
  }
  const line = new Path2D(), xs = spot.outline.map(p => p[0] * w), ys = spot.outline.map(p => p[1] * h);
  xs.forEach((x, i) => line.lineTo(x, ys[i])); line.closePath();
  g.lineWidth = Math.max(3, w / 200); g.strokeStyle = '#ff9e70'; g.lineJoin = 'round'; g.stroke(line);
}

// Ask for the real placement, one request at a time, always ending with the newest settings.
let busy = false, stale = false;
async function renew() {
  if (!spot || !spot.outline || !job || !(job.solved || local) || (design === 'own' && !own)) return;
  if (busy) { stale = true; return; }
  busy = true;
  const turn = asked;
  ready();
  try {
    const image = new Image(), url = URL.createObjectURL(await call(`/${job.id}/preview`, {...wish(), show: +$('moment').value}, true));
    image.src = url;
    await image.decode();
    URL.revokeObjectURL(url);
    if (turn === asked) { preview = image; problem(''); draw(); }
  } catch (error) { if (turn === asked) { preview = null; draw(); problem(error.message); } }
  busy = false;
  if (stale) { stale = false; renew(); } else ready();
}
// The filled part of each slider and the value beside it.
const read = {
  moment: v => { const s = v * (job ? job.seconds / job.frames : 0); return `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`; },
  scale: v => `${v}%`, rotate: v => `${v}°`};
function level(slider) {
  slider.style.setProperty('--at', `${100 * (slider.value - slider.min) / Math.max(1, slider.max - slider.min)}%`);
  slider.nextElementSibling.textContent = read[slider.id](+slider.value);
}
for (const id in read) { $(id).addEventListener('input', () => level($(id))); level($(id)); }
$('scale').addEventListener('input', renew);
$('rotate').addEventListener('input', renew);
for (const id of ['scale', 'rotate']) $(id).addEventListener('change', remember);

// ------------------------------------------------------------------- design

function choose(name) {
  design = name;
  for (const b of document.querySelectorAll('#designs [data-design]')) b.setAttribute('aria-pressed', b.dataset.design === name);
  $('ownLabel').classList.toggle('on', name === 'own');
  ready(); renew();
}
$('designs').addEventListener('click', event => {
  const button = event.target.closest('[data-design]');
  if (button) choose(button.dataset.design);
});
$('own').addEventListener('change', async event => {
  const file = event.target.files[0];
  event.target.value = '';
  if (!file) return;
  const image = new Image();
  image.src = URL.createObjectURL(file);
  try { await image.decode(); } catch { return problem('That picture could not be opened. Use a PNG, JPEG or WebP.'); }
  problem('');
  own = image; ownBytes = png(image);
  $('ownPicture').src = image.src; $('ownPicture').hidden = false; $('ownGlyph').hidden = true;
  choose('own');
  link?.saveDesign({name: file.name, blob: await (await fetch('data:image/png;base64,' + ownBytes)).blob()});
});
const png = art => {
  const s = Math.min(1, 1600 / Math.max(art.naturalWidth, art.naturalHeight)), c = document.createElement('canvas');
  c.width = Math.max(1, Math.round(art.naturalWidth * s)); c.height = Math.max(1, Math.round(art.naturalHeight * s));
  c.getContext('2d').drawImage(art, 0, 0, c.width, c.height);
  return c.toDataURL('image/png').split(',')[1];
};
function badge(size) {
  const c = document.createElement('canvas'), g = c.getContext('2d');
  c.width = c.height = size; g.scale(size / 100, size / 100);
  g.beginPath(); g.arc(50, 50, 46, 0, 7); g.fillStyle = '#ff9e70'; g.fill();
  g.lineWidth = 5; g.strokeStyle = '#26130a'; g.stroke();
  g.beginPath();
  for (let i = 0; i < 10; i++) {
    const r = i % 2 ? 13 : 32, a = i * Math.PI / 5 - Math.PI / 2;
    g.lineTo(50 + r * Math.cos(a), 52 + r * Math.sin(a));
  }
  g.closePath(); g.fillStyle = '#fff9f2'; g.fill(); g.lineWidth = 3; g.lineJoin = 'round'; g.stroke();
  return c;
}
$('sample').getContext('2d').drawImage(badge(96), 0, 0);

// --------------------------------------------------------------- make and save

const sample = badge(800).toDataURL('image/png').split(',')[1];
let ownBytes = '';
function wish() {
  const body = {x: spot.x, y: spot.y, frame: spot.frame, scale: $('scale').value / 100, rotate: +$('rotate').value};
  if (local) body.moved = moved;
  if (design === 'studio') body.design = 'studio';
  else body.design_b64 = design === 'own' ? ownBytes : sample;
  return body;
}
$('start').onclick = async () => {
  problem('');
  $('start').disabled = true;
  try {
    job = await call(`/${job.id}/start`, wish());
    follow();
  } catch (error) { problem(error.message); ready(); }
};

async function follow() {
  show('work');
  $('stop').disabled = false;
  let missed = 0;
  for (;;) {
    bar('done', job.done);
    $('step').textContent = job.step || 'Starting';
    if (job.state === 'done') return finish();
    if (job.state === 'failed') { show('place'); getReady(); return problem(job.error); }
    if (job.state === 'ready') { show('place'); return getReady(); }
    await new Promise(r => setTimeout(r, 1000));
    try { job = await call(`/${job.id}`); missed = 0; problem(''); } catch (error) {
      // Phones drop the connection when they sleep, so keep trying for a while.
      if (error.code === 404 || ++missed > 60) { show('pick'); return problem(error.message); }
      if (missed > 3) problem('Reconnecting to the computer.');
    }
  }
}
$('stop').onclick = () => { $('stop').disabled = true; call(`/${job.id}/stop`, {}).catch(() => {}); };

const resultUrl = () => local ? local.result() : `/api/video/${job.id}/result?v=${job.version}`;
function finish() {
  problem('');
  $('result').src = resultUrl();
  $('warning').hidden = !job.warning;
  $('warning').textContent = job.warning || '';
  show('finish');
  $('result').play().catch(() => {});
}
$('save').onclick = async () => {
  const url = resultUrl();
  // On phones the share sheet can save straight to Photos.
  if (matchMedia('(pointer:coarse)').matches && navigator.canShare) {
    $('save').disabled = true; $('save').textContent = 'Getting the video';
    try {
      const file = new File([await (await fetch(url)).blob()], 'visualizeit.mp4', {type: 'video/mp4'});
      if (navigator.canShare({files: [file]})) { await navigator.share({files: [file]}); return; }
    } catch (error) {
      if (error.name === 'AbortError') return;      // closed the share sheet
    } finally { $('save').disabled = false; $('save').textContent = 'Save video'; }
  }
  const link = document.createElement('a');
  link.href = local ? url : url + '&download'; link.download = 'visualizeit.mp4'; link.click();
};
$('again').onclick = () => { show('place'); ready(); draw(); getReady(); };
$('restart').onclick = () => { asked++; loading++; if (job) call(`/${job.id}/stop`, {}).catch(() => {}); job = spot = picture = preview = null; problem(''); $('result').removeAttribute('src'); link?.dropVideo(); if (local) $('continue').hidden = true; show('pick'); };

call('').then(async about => {
  $('limits').textContent = `Up to ${about.max_seconds} seconds.`;
  const mine = document.querySelector('[data-design=studio]');
  mine.hidden = !about.studio_design;
  if (!local) return;
  $('wait').textContent = 'Keep this page open. Nothing leaves your phone.';
  mine.textContent = 'My design';
  if (about.studio_design) { document.querySelector('[data-design=sample]').hidden = true; choose('studio'); }
  $('create').onclick = async event => { event.preventDefault(); await remember(); location.assign('./#design'); };
  const kept = await link.video();
  if (!kept || job) return;
  $('continue').onclick = () => openHere(kept.file, kept.place);
  $('continue').hidden = false;
  if (location.hash === '#continue') { history.replaceState(null, '', location.pathname); $('continue').onclick(); }
}).catch(error => problem(error.message));
