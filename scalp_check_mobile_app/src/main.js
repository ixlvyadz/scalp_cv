import '@fontsource/inter/400.css';
import '@fontsource/inter/500.css';
import '@fontsource/inter/600.css';
import '@fontsource/inter/700.css';
import './styles.css';
import { icon, logo, CHECK, WARN, HAIR_MARK } from './icons.js';
import { APP, CONDITIONS, conditionByKey, conditionForLabel, samplePhoto } from './content.js';
import { loadModel, predict, info } from './model.js';
import { checkQuality, lookedMap, drawOverlay } from './analysis.js';

const app = document.getElementById('app');
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const out100 = (p) => Math.round(p * 100);
const smallCheck = (s = 14) => CHECK.replace('width="16" height="16"', `width="${s}" height="${s}"`);

// Last scan (kept in memory only; never saved).
const state = { photo: null, quality: null, result: null, overlay: null, busy: false, error: null, view: 'photo', tab: 'about', looking: 0 };
const reset = () => Object.assign(state, { photo: null, quality: null, result: null, overlay: null, busy: false, error: null, view: 'photo', tab: 'about', looking: 0 });

const NOTE = 'This is a guide only, not a medical diagnosis.';

// Condition groups (used by the Learn filters and the condition page).
const GROUPS = { loss: 'Hair loss', itch: 'Itchy or flaky', inf: 'Infection' };
const GROUP_OF = {
  alopecia_areata: 'loss', male_pattern_baldness: 'loss', telogen_effluvium: 'loss',
  contact_dermatitis: 'itch', psoriasis: 'itch', seborrheic_dermatitis: 'itch', lichen_planus: 'itch',
  folliculitis: 'inf', tinea_capitis: 'inf', head_lice: 'inf',
};
const groupName = (key) => GROUPS[GROUP_OF[key]] || '';

// ---------- Shared pieces ----------
// Bottom bar: Home · Learn · (raised Scan) · Guide · About
function tabbar(active) {
  const t = (n, i, h) => {
    const on = n === active;
    return `<button class="tab" data-go="${h}"${on ? ' aria-current="page"' : ''}><span class="pillbg">${icon(i, 22, on ? '#0F6E7A' : '#4F6670')}</span>${n}</button>`;
  };
  return `<nav class="tabbar" aria-label="Main">${t('Home', 'home', '#/home')}${t('Learn', 'book', '#/learn')}
    <button class="tab fab" data-go="#/scan" data-reset aria-label="Scan"><span class="ring">${icon('cam', 26, '#fff')}</span><span class="fab-l">Scan</span></button>
    ${t('Guide', 'guide', '#/guide')}${t('About', 'info', '#/about')}</nav>`;
}

function innerHeader(title, sub, back) {
  return `<header class="hdr hdr-inner">${HAIR_MARK}<div class="row">
    <button class="back" aria-label="Back" data-back="${back}">${icon('back', 22, '#fff')}</button>
    <div><h1 class="t" style="margin:0">${esc(title)}</h1><div class="s">${esc(sub)}</div></div></div></header>`;
}

function tabHeader(title, sub, extra = '') {
  return `<header class="hdr hdr-tab">${HAIR_MARK}<div><h1 class="t" style="margin:0">${esc(title)}</h1><div class="s">${esc(sub)}</div>${extra}</div></header>`;
}

// A screen: scrolling body + either the tab bar or a sticky action bar.
function page(body, { tab = null, actions = '', cls = '' } = {}) {
  app.innerHTML = `<main class="screen ${cls}" id="scroll">${body}</main>${actions ? `<div class="actionbar">${actions}</div>` : ''}${tab ? tabbar(tab) : ''}`;
  app.querySelector('#scroll').scrollTop = 0;
}

function accordion(items) {
  return items.map(([q, a, open, cls = ''], i) => `
    <button class="acc-q ${cls}" aria-expanded="${!!open}" aria-controls="ac${i}"><span>${q}</span>${icon('down', 20, cls === 'warn' ? '#7A5200' : '#4F6670')}</button>
    <div class="acc-a" id="ac${i}"${open ? '' : ' hidden'}>${a}</div>`).join('');
}
function wireAccordion() {
  app.querySelectorAll('.acc-q').forEach((b) => (b.onclick = () => {
    const open = b.getAttribute('aria-expanded') === 'true';
    b.setAttribute('aria-expanded', String(!open));
    document.getElementById(b.getAttribute('aria-controls')).hidden = open;
  }));
}

// ---------- Home ----------
function Home() {
  const chips = ['alopecia_areata', 'psoriasis', 'folliculitis', 'head_lice', 'tinea_capitis'].map((k) => conditionByKey(k));
  page(`
    <header class="hdr hdr-home">${HAIR_MARK}
      <div class="home-top"><div class="brand">${logo('#fff', '#0F6E7A', 30)}Scalp Check</div>
        <button class="hbtn" data-go="#/guide" aria-label="Guide">${icon('help', 20, '#fff')}</button></div>
      <div class="hello">${greeting()}</div>
      <h1 class="home-title">How is your scalp today?</h1>
    </header>
    <div class="home-body">
      <section class="card lift scan-card">
        <div class="top"><div class="tile48">${icon('scan', 26)}</div>
          <div><div class="t">Check your scalp</div><div class="d">One close photo. Results in seconds.</div></div></div>
        <button class="btn" data-go="#/scan" data-reset style="margin-top:14px">${icon('cam', 20, '#fff')}Start a scan</button>
        <div class="meta"><span>${icon('lock', 14, '#4F6670')}Never saved</span><span>${icon('clock', 14, '#4F6670')}About 1 minute</span></div>
      </section>
      <section>
        <h2 class="h17">How it works</h2>
        <div class="steps3">
          ${[['cam', 'Take a photo'], ['spark', 'The app checks it'], ['doc', 'See what it may be']].map(([i, t], k) => `
            <div class="card step"><div class="circ34">${icon(i, 18)}</div><div class="sn">STEP ${k + 1}</div><div class="st">${t}</div></div>`).join('')}
        </div>
      </section>
      <section>
        <div class="sec-row"><h2 class="h17" style="margin:0">What we can look at</h2><button class="link" data-go="#/learn">See all 10</button></div>
        <div class="chips">${chips.map((c) => `<button class="chip" data-go="#/learn/${c.key}">${esc(c.name)}</button>`).join('')}<button class="chip" data-go="#/learn">+ 5 more</button></div>
      </section>
      <div class="amber-box">${NOTE}</div>
    </div>`, { tab: 'Home' });
}
function greeting() {
  const h = new Date().getHours();
  return h < 12 ? 'Good morning,' : h < 18 ? 'Good afternoon,' : 'Good evening,';
}

// ---------- Live camera ----------
function qualityPills(q) {
  if (!q) return `<span class="pill tip">Clear</span><span class="pill tip">Bright</span><span class="pill tip">Get close</span>`;
  const p = (ok, yes, no) => ok ? `<span class="pill">${smallCheck()}${yes}</span>` : `<span class="pill warn">${WARN}${no}</span>`;
  return p(q.clear, 'Clear', 'Blurry') + p(q.bright, 'Bright', 'Too dark') + `<span class="pill tip">Get close</span>`;
}

const cam = { stream: null, facing: 'environment', timer: null, failed: false };

function stopCamera() {
  clearInterval(cam.timer); cam.timer = null;
  cam.stream?.getTracks().forEach((t) => t.stop());
  cam.stream = null;
}

async function startCamera() {
  stopCamera();
  const video = app.querySelector('#live');
  if (!video) return;
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('Camera not supported');
    cam.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: cam.facing }, width: { ideal: 1920 }, height: { ideal: 1080 } }, audio: false,
    });
    if (!app.querySelector('#live')) return stopCamera(); // user left the screen meanwhile
    video.srcObject = cam.stream;
    video.classList.toggle('mirror', cam.facing === 'user');
    await video.play().catch(() => {});
    cam.failed = false;
    app.querySelector('#camoff')?.setAttribute('hidden', '');
    // Live photo checks: update the Clear / Bright pills while aiming.
    cam.timer = setInterval(() => {
      if (!video.videoWidth) return;
      const pills = app.querySelector('#qpills');
      if (pills) pills.innerHTML = qualityPills(checkQuality(video));
    }, 800);
  } catch (e) {
    cam.failed = true;
    app.querySelector('#camoff')?.removeAttribute('hidden');
  }
}

function grabFrame() {
  const v = app.querySelector('#live');
  if (!v || !v.videoWidth) return null;
  const c = document.createElement('canvas');
  c.width = v.videoWidth; c.height = v.videoHeight;
  const ctx = c.getContext('2d');
  if (cam.facing === 'user') { ctx.translate(c.width, 0); ctx.scale(-1, 1); }
  ctx.drawImage(v, 0, 0);
  return c;
}

// Full-screen camera, like the phone's own camera app.
function Scan() {
  const live = !state.photo;
  app.innerHTML = `
    <main class="cam" id="scroll">
      ${live
        ? `<video id="live" autoplay playsinline muted aria-label="Camera view"></video>
           <div class="camoff" id="camoff" hidden>${icon('cam', 40, 'rgba(255,255,255,.85)')}<span>Camera not available.<br>Tap “Gallery” to choose a photo.</span></div>`
        : `<img class="shot" src="${state.photo.toDataURL('image/jpeg', 0.9)}" alt="Your photo">${state.busy ? `<div class="busy"><div class="spinner"></div>Looking at your photo…</div>` : ''}`}
      <div class="cam-shade"></div>
      <div class="cam-ui">
        <div class="cam-top">
          <button class="cbtn" data-back="#/home" aria-label="Close">${icon('x', 22, '#fff')}</button>
          <div class="cam-title">New scan</div>
          <button class="cbtn" data-go="#/guide" aria-label="Photo tips">${icon('help', 22, '#fff')}</button>
        </div>
        <div class="pills center-row" id="qpills">${qualityPills(state.quality)}</div>
        <div class="guide-box"><i class="k k1"></i><i class="k k2"></i><i class="k k3"></i><i class="k k4"></i></div>
        <div class="cam-hint">Fill the frame with the area.<span>Part the hair and hold steady.</span></div>
        ${state.error ? `<div class="err cam-err">${esc(state.error)}</div>` : ''}
        <div class="cam-bottom">
          <button class="side" id="pick" ${state.busy ? 'disabled' : ''}><span class="sq">${icon('img', 24, '#fff')}</span>Gallery</button>
          <button class="shutter" id="take" aria-label="Take photo" ${state.busy ? 'disabled' : ''}><span></span></button>
          <button class="side" id="flip" ${live ? '' : 'disabled'}><span class="sq round">${icon('flip', 24, '#fff')}</span>Flip</button>
        </div>
      </div>
      <input type="file" id="fcam" accept="image/*" capture="environment" hidden>
      <input type="file" id="fgal" accept="image/*" hidden>
    </main>`;
  const fcam = app.querySelector('#fcam'), gal = app.querySelector('#fgal');
  app.querySelector('#take').onclick = () => {
    const shot = live && !cam.failed ? grabFrame() : null;
    if (shot) { stopCamera(); analyse(shot); } else fcam.click(); // fall back to the phone's camera app
  };
  app.querySelector('#pick').onclick = () => gal.click();
  fcam.onchange = gal.onchange = (e) => { if (e.target.files?.[0]) { stopCamera(); analyse(e.target.files[0]); } };
  app.querySelector('#flip').onclick = () => { cam.facing = cam.facing === 'user' ? 'environment' : 'user'; startCamera(); };
  if (live) startCamera();
}

async function analyse(file) {
  state.error = null; state.overlay = null; state.result = null; state.view = 'photo'; state.tab = 'about';
  state.busy = true;
  try {
    await loadModel();
    const bmp = file instanceof HTMLCanvasElement
      ? file
      : await createImageBitmap(file, { imageOrientation: 'from-image' }).catch(() => createImageBitmap(file));
    const res = await predict(bmp);
    bmp.close?.();
    state.photo = res.canvas;
    state.quality = checkQuality(res.canvas);
    Scan(); // show the photo with the "looking" overlay
    await new Promise((r) => setTimeout(r, 500));
    state.result = res;
    state.busy = false;
    location.hash = '#/result';
  } catch (e) {
    console.error(e);
    state.busy = false;
    state.photo = null;
    state.error = 'Sorry, the app could not check this photo. Please try another photo. (' + (e.message || e) + ')';
    Scan();
  }
}

// ---------- Result ----------
function Result() {
  const r = state.result;
  if (!r) return (location.hash = '#/scan');
  if (r.isScalp === false) return Sheet('notscalp');
  if (!r.sure) return Sheet('notsure');
  const best = conditionForLabel(r.top[0].label);
  const others = r.top.slice(1).map((t) => ({ c: conditionForLabel(t.label), p: t.p })).filter((o) => out100(o.p) >= 1);
  const pct = out100(r.top[0].p);
  const looked = state.view === 'looked';
  const img = looked && state.overlay ? state.overlay : state.photo;
  const tabBody = {
    about: `<div class="para">${esc(best.resultWhat || best.what)}</div>${best.good ? `<div class="good" style="margin-top:10px"><b>Good to know:</b> ${esc(best.good)}</div>` : ''}`,
    signs: `<div class="dot-list">${(best.resultSigns || best.signs).map((s) => `<div class="dl">${esc(s)}</div>`).join('')}</div>`,
    next: `<div class="dot-list">${best.doctor.map((s) => `<div class="dl amber">See a skin doctor if: ${esc(s.charAt(0).toLowerCase() + s.slice(1))}</div>`).join('')}</div>
      <div class="note" style="margin-top:12px">${icon('info', 20)}<span>Please show this result to a skin doctor for a proper check. ${NOTE}</span></div>`,
  };
  page(`
    ${innerHeader('Your result', 'Here is what we found', '#/home')}
    <div class="body g10">
      <div class="res-photo">
        <img src="${img.toDataURL('image/jpeg', 0.92)}" alt="${looked ? 'Your photo with the areas the app looked at highlighted' : 'Your photo'}">
        ${looked && state.overlay ? `<span class="ptag">Bright = looked more</span>` : ''}
        ${looked && !state.overlay ? `<div class="busy"><div class="spinner"></div><span id="lkp">Finding where we looked… ${state.looking}%</span></div>` : ''}
      </div>
      <div class="seg" role="tablist" aria-label="Photo view">
        <button role="tab" data-view="photo" aria-selected="${!looked}">Your photo</button>
        <button role="tab" data-view="looked" aria-selected="${looked}">Where we looked</button>
      </div>
      ${looked ? `<div class="legend"><span>Looked less</span><div class="ramp"></div><span>Looked more</span></div>` : ''}
      <section class="card">
        <div class="row-sb"><div class="lab">Most likely</div><span class="pill">${smallCheck(14)}Fairly sure</span></div>
        <h2 class="res-name">${esc(best.name)}</h2>
        <div style="font-size:14px;color:var(--slate)">${esc(best.short)}</div>
        <div class="sure-row"><b>How sure are we?</b><span>${pct} out of 100</span></div>
        <div class="meter" role="meter" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct}" aria-label="How sure"><div style="width:${pct}%"></div></div>
      </section>
      <div class="seg" role="tablist" aria-label="Details">
        ${[['about', 'About'], ['signs', 'Signs'], ['next', 'Next steps']].map(([k, n]) => `<button role="tab" data-tab="${k}" aria-selected="${state.tab === k}">${n}</button>`).join('')}
      </div>
      <section class="card">${tabBody[state.tab]}</section>
      ${others.length ? `<section class="card"><div class="lab">Other possibilities</div>
        <div class="bars">${others.map(({ c, p }) => `<div><div class="bar-top"><span>${esc(c.name)}</span><span>${out100(p)} / 100</span></div><div class="track"><div style="width:${out100(p)}%"></div></div></div>`).join('')}</div>
      </section>` : ''}
    </div>`, {
    actions: `<button class="btn alt" data-go="#/scan" data-reset>Scan again</button><button class="btn" data-go="#/learn/${best.key}" style="flex:1.3">Read more</button>`,
  });
  app.querySelectorAll('[data-view]').forEach((b) => (b.onclick = () => { state.view = b.dataset.view; keepScroll(Result); if (state.view === 'looked') makeOverlay(); }));
  app.querySelectorAll('[data-tab]').forEach((b) => (b.onclick = () => { state.tab = b.dataset.tab; keepScroll(Result); }));
}
function keepScroll(fn) {
  const y = app.querySelector('#scroll')?.scrollTop || 0;
  fn();
  const s = app.querySelector('#scroll'); if (s) s.scrollTop = y;
}

let overlayJob = null;
async function makeOverlay() {
  const r = state.result;
  if (!r || state.overlay || overlayJob) return;
  const top = r.top[0];
  overlayJob = lookedMap(r.data, top.index, top.p, (f) => {
    state.looking = Math.round(f * 100);
    const el = document.getElementById('lkp');
    if (el) el.textContent = `Finding where we looked… ${state.looking}%`;
  });
  try {
    const map = await overlayJob;
    if (state.result === r) state.overlay = drawOverlay(state.photo, map);
  } catch (e) {
    console.error(e);
  } finally {
    overlayJob = null;
  }
  if (location.hash === '#/result' && state.view === 'looked') keepScroll(Result);
}

// "We are not sure" and "Not a scalp photo": a sheet over the photo.
function Sheet(kind) {
  const q = state.quality || {};
  let title, text, ic, reasons;
  if (kind === 'notscalp') {
    title = 'This doesn’t look like a scalp photo';
    text = 'Scalp Check only works on close photos of the scalp or hair.';
    ic = icon('scan', 32, '#7A5200');
    reasons = [[CHECK, 'Part the hair so the skin is visible'], [CHECK, 'Hold the phone close to the area'], [CHECK, 'Use natural light']];
  } else {
    title = 'We are not sure';
    text = 'We can’t give a reliable answer from this photo.';
    ic = icon('info', 32, '#7A5200');
    const r = [];
    if (q.bright === false) r.push('The photo is too dark');
    if (q.clear === false) r.push('The area is blurry or too far away');
    if (!r.length) r.push('The photo is too dark or blurry', 'The area is too far away');
    r.push('It may be something we do not cover');
    reasons = r.map((t) => [WARN, t]);
  }
  app.innerHTML = `
    <main class="sheet-screen" id="scroll">
      <div class="sheet-bg" style="background-image:url('${state.photo.toDataURL('image/jpeg', 0.8)}')"></div>
      <button class="cbtn sheet-back" data-back="#/home" aria-label="Close">${icon('x', 22, '#fff')}</button>
      <section class="sheet" role="dialog" aria-labelledby="sht">
        <div class="grab"></div>
        <div class="ns-ic">${ic}</div>
        <h2 id="sht">${title}</h2>
        <p>${text}</p>
        <div class="reasons-box"><div class="lab">${kind === 'notscalp' ? 'Tips for a good photo' : 'Likely reasons'}</div>
          ${reasons.map(([i, t]) => `<div class="rs">${i}${esc(t)}</div>`).join('')}</div>
        <button class="btn" data-go="#/scan" data-reset>${icon('cam', 20, '#fff')}Retake photo</button>
        <button class="btn alt" data-go="#/scan" data-reset data-open="gallery">Choose another photo</button>
        <div class="center small">If you are worried, please see a skin doctor.</div>
      </section>
    </main>`;
}

// ---------- Learn ----------
const learnState = { q: '', f: 'all' };
function Learn() {
  page(`
    ${tabHeader('Learn', '10 conditions the app can look at', `
      <label class="search">${icon('search', 18, '#4F6670')}<input id="lq" type="search" placeholder="Search a condition or sign" value="${esc(learnState.q)}" aria-label="Search conditions"></label>`)}
    <div class="body">
      <div class="chips nowrap" role="group" aria-label="Filter">
        ${[['all', 'All'], ['loss', 'Hair loss'], ['itch', 'Itchy or flaky'], ['inf', 'Infection']].map(([k, n]) => `<button class="chip" data-f="${k}" aria-pressed="${learnState.f === k}">${n}</button>`).join('')}
      </div>
      <div class="grid2" id="lgrid"></div>
    </div>`, { tab: 'Learn' });
  const draw = () => {
    const q = learnState.q.trim().toLowerCase();
    const list = CONDITIONS.filter((c) => (learnState.f === 'all' || GROUP_OF[c.key] === learnState.f)
      && (!q || [c.name, c.short, c.subtitle, ...(c.signs || [])].join(' ').toLowerCase().includes(q)));
    app.querySelector('#lgrid').innerHTML = list.length ? list.map((c) => `
      <button class="ccard" data-go="#/learn/${c.key}">
        <span class="cph" style="background-image:url('${samplePhoto(c.key)}')"></span>
        <span class="cn">${esc(c.name)}</span><span class="cg">${esc(groupName(c.key))}</span></button>`).join('')
      : `<div class="small" style="grid-column:1/-1;padding:12px 2px">No condition matches “${esc(learnState.q)}”.</div>`;
  };
  draw();
  app.querySelector('#lq').oninput = (e) => {
    learnState.q = e.target.value;
    if (learnState.q.trim() && learnState.f !== 'all') { // search all ten while typing
      learnState.f = 'all';
      app.querySelectorAll('[data-f]').forEach((x) => x.setAttribute('aria-pressed', String(x.dataset.f === 'all')));
    }
    draw();
  };
  app.querySelectorAll('[data-f]').forEach((b) => (b.onclick = () => {
    learnState.f = b.dataset.f;
    app.querySelectorAll('[data-f]').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
    draw();
  }));
}

function Condition(key) {
  const c = conditionByKey(key);
  if (!c) return (location.hash = '#/learn');
  const look = c.lookalike && conditionByKey(c.lookalike.key);
  page(`
    <div class="hero" style="background-image:url('${samplePhoto(c.key)}')" role="img" aria-label="Sample photo of ${esc(c.name)}">
      <button class="cbtn hero-back" data-back="#/learn" aria-label="Back">${icon('back', 22, '#fff')}</button>
      <span class="ptag" style="left:auto;right:14px;top:auto;bottom:30px">Sample photo</span>
    </div>
    <div class="body sheet-body">
      <div><span class="gpill">${esc(groupName(c.key) || c.subtitle)}</span></div>
      <h1 class="c-name">${esc(c.name)}</h1>
      <div class="c-short">${esc(c.short)}</div>
      <div class="pills">${c.facts.map((f) => `<span class="pill">${smallCheck(14)}${esc(f)}</span>`).join('')}</div>
      <section class="card acc">${accordion([
        ['What it is', `<div class="para">${esc(c.what)}</div>`, true],
        ['Common signs', `<div class="dot-list">${c.signs.map((s) => `<div class="dl">${esc(s)}</div>`).join('')}</div>`],
        ...(look ? [['Can look like', `<button class="lk" data-go="#/learn/${look.key}"><div><div class="n">${esc(look.name)}</div><div class="d">${esc(c.lookalike.text)}</div></div>${icon('next', 20, '#4F6670')}</button>`]] : []),
        [`${WARN}<span>When to see a skin doctor</span>`, `<div class="dot-list">${c.doctor.map((s) => `<div class="dl amber">${esc(s)}</div>`).join('')}</div>`, false, 'warn'],
      ])}</section>
      ${c.good ? `<div class="good"><b>Good to know:</b> ${esc(c.good)}</div>` : ''}
      <div class="tiny">${esc(c.source || 'General information for learning.')} This is a guide, not a diagnosis.</div>
    </div>`, { actions: `<button class="btn" data-go="#/scan" data-reset>${icon('cam', 20, '#fff')}Scan my scalp</button>` });
  wireAccordion();
}

// ---------- Guide ----------
const FAQ = () => [
  ['Is this a diagnosis?', 'No. Scalp Check is a guide for learning and for deciding when to see a doctor. Only a skin doctor can diagnose.'],
  ['How accurate is it?', APP.accuracyOutOf100 == null
    ? 'We are still testing. We test it on photos it has never seen before.'
    : `In our tests, it named the condition correctly in about <b>${APP.accuracyOutOf100} out of 100</b> photos. We tested it on photos it had never seen before.`],
  ['How does Scalp Check work?', 'You take a close photo of the area. The app compares it with thousands of example photos it learned from, and tells you which of ten conditions it looks most like.'],
  ['What happens to my photo?', 'Your photo is used only to give you a result, right here on your phone. It is not saved or sent anywhere.'],
  ['What if my problem is not one of the ten?', 'The app only knows these ten conditions, so it may still pick the closest one. A result is never a final answer. If you are worried, please see a skin doctor.'],
];

function Guide() {
  page(`
    ${tabHeader('Guide', 'Better photos and what results mean')}
    <div class="body">
      <section class="card"><div class="lab">Taking a good photo</div>
        <div class="tips4">${[['sun', 'Natural light'], ['scan', 'Fill the frame'], ['hand', 'Part the hair'], ['cam', 'Hold steady']].map(([i, t]) => `
          <div class="tip4"><span class="circ30">${icon(i, 17)}</span>${t}</div>`).join('')}</div></section>
      <section class="card"><div class="lab">Your result can be</div>
        <div class="kinds">
          <div class="kind"><span class="pill">Fairly sure</span><span>We show the condition it looks most like, and how sure we are.</span></div>
          <div class="kind"><span class="pill warn">Not sure</span><span>The photo was unclear, so we don’t guess. Try another photo.</span></div>
        </div></section>
      <section class="card acc"><div class="lab" style="padding-top:2px">Common questions</div>${accordion(FAQ().map(([q, a]) => [q, `<div class="para muted">${a}</div>`]))}</section>
    </div>`, { tab: 'Guide' });
  wireAccordion();
}

// ---------- About ----------
function About() {
  page(`
    <header class="hdr hdr-about">${HAIR_MARK}
      <div class="ab-logo">${logo('#fff', '#0F6E7A', 56)}</div>
      <h1>Scalp Check</h1><div class="s">A photo guide for ten scalp conditions</div>
    </header>
    <div class="body about-body">
      <section class="card lift"><div class="lab">What is Scalp Check?</div>
        <div class="para" style="margin-top:8px">A simple application that analyzes photos of the scalp or hair and identifies which of ten common conditions the image most closely resembles. It highlights the areas that contributed to the result and indicates when the available information is not sufficient for a confident assessment. The application is intended only to provide general guidance and does not serve as a formal or official medical diagnosis. Users should consult a qualified healthcare professional for proper evaluation and diagnosis.</div></section>
      <section class="card irow"><div class="circ40">${icon('lock', 22)}</div><div><div class="t">Private by design</div><div class="s">Works offline. Photos are never saved or sent.</div></div></section>
      <section class="card"><div class="lab">Meet the team</div>
        <div class="team">${APP.team.map((m) => `<div class="prof">
          <div class="av photo" role="img" aria-label="Photo of ${esc(m.name)}">${icon('user', 26)}<span style="background-image:url('${m.photo}')"></span></div>
          <div class="n">${esc(m.name)}</div><div class="role">${esc(m.title)}</div><div class="small">${esc(m.role)}</div></div>`).join('')}</div>
      </section>
      <div class="amber-box">Scalp Check is a school project and a guide only. It cannot diagnose. Please see a dermatologist for any concern.</div>
    </div>`, { tab: 'About' });
}

// Hidden check screen for the team (#/check): shows what the app read from the model files.
async function Check() {
  page(`${innerHeader('Model check', 'For the team only', '#/about')}<div class="body"><div class="card" id="ck">Loading…</div></div>`, { tab: 'About' });
  try {
    await loadModel();
    document.getElementById('ck').innerHTML = `<pre style="white-space:pre-wrap;font-size:12px;margin:0">${esc(JSON.stringify({
      modelFile: info.modelFile, gateFile: info.gateFile ?? 'none (every photo counts as a scalp photo)', gateThreshold: info.gateThreshold, layout: info.layout, preprocess: info.pre, temperature: info.temperature,
      threshold: info.threshold, labels: info.labels, matchedTo: info.labels.map((l) => conditionForLabel(l).name), warnings: info.warnings,
    }, null, 2))}</pre>`;
  } catch (e) {
    document.getElementById('ck').innerHTML = `<div class="err">${esc(e.message || e)}</div>`;
  }
}

// ---------- Router ----------
function route() {
  const h = location.hash || '#/home';
  if (h !== '#/scan') stopCamera();
  const [, a, b] = h.split('/');
  switch (a) {
    case 'scan': return Scan();
    case 'result': return Result();
    case 'why': state.view = 'looked'; makeOverlay(); return (location.hash = '#/result'); // old link
    case 'learn': return b ? Condition(b) : Learn();
    case 'guide': return Guide();
    case 'about': return About();
    case 'check': return Check();
    default: return Home();
  }
}

app.addEventListener('click', (e) => {
  const el = e.target.closest('[data-go],[data-back]');
  if (!el) return;
  if (el.hasAttribute('data-reset')) reset();
  if (el.hasAttribute('data-back')) {
    location.hash = el.dataset.back;
    return;
  }
  const open = el.dataset.open;
  if (location.hash === el.dataset.go) route(); else location.hash = el.dataset.go;
  if (open) setTimeout(() => app.querySelector(open === 'camera' ? '#fcam' : '#fgal')?.click(), 50);
});
window.addEventListener('hashchange', route);
route();
loadModel().catch((e) => console.warn('Model not loaded yet:', e.message));
