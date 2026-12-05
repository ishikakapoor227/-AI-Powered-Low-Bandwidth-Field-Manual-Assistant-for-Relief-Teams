const $ = s => document.querySelector(s);
const API = "https://ai-powered-low-bandwidth-field-manual.onrender.com";
let token = sessionStorage.getItem('token'), role = sessionStorage.getItem('role');
let recorder = null, chunks = [], audioBlob = null, photoBlob = null;

function el(tag, text, cls) { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; if (cls) e.className = cls; return e; }
async function api(path, opts = {}) {
  opts.headers = Object.assign({}, opts.headers, token ? { Authorization: 'Bearer ' + token } : {});
  const r = await fetch(API + path, opts);
  if (r.status === 401) { logout(); throw new Error('Session expired'); }
  return r;
}
function showApp() {
  $('#login').hidden = !!token; $('#app').hidden = !token; $('#logout').hidden = !token;
  $('#who').textContent = token ? '(' + (role === 'team_lead' ? 'Team Lead' : 'Volunteer') + ')' : '';
  $('#tabLog').hidden = role !== 'team_lead';
}
function logout() { token = role = null; sessionStorage.clear(); showApp(); }
$('#logout').onclick = logout;
$('#loginBtn').onclick = async () => {
  $('#loginErr').textContent = '';
  const r = await fetch(API + '/api/login', { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username: $('#user').value.trim(), password: $('#pass').value }) });
  if (!r.ok) { $('#loginErr').textContent = 'Wrong username or password'; return; }
  const d = await r.json(); token = d.token; role = d.role;
  sessionStorage.setItem('token', token); sessionStorage.setItem('role', role); $('#pass').value = ''; showApp();
};
$('#tabAsk').onclick = () => { $('#ask').hidden = false; $('#log').hidden = true; $('#tabAsk').className = 'on'; $('#tabLog').className = ''; };
$('#tabLog').onclick = () => { $('#ask').hidden = true; $('#log').hidden = false; $('#tabLog').className = 'on'; $('#tabAsk').className = ''; loadLogs(); };

// --- low-bandwidth media: shrink photos to <=1024px JPEG, record voice at 16 kbps
async function shrink(file, maxDim = 1024, quality = 0.7) {
  const bmp = await createImageBitmap(file);
  const scale = Math.min(1, maxDim / Math.max(bmp.width, bmp.height));
  const c = document.createElement('canvas'); c.width = Math.round(bmp.width * scale); c.height = Math.round(bmp.height * scale);
  c.getContext('2d').drawImage(bmp, 0, 0, c.width, c.height);
  return new Promise(res => c.toBlob(res, 'image/jpeg', quality));
}
$('#photo').onchange = async e => { const f = e.target.files[0]; if (!f) return; photoBlob = await shrink(f); updateAttach(); };
$('#mic').onclick = async () => {
  if (recorder && recorder.state === 'recording') { recorder.stop(); return; }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    recorder = new MediaRecorder(stream, { audioBitsPerSecond: 16000 }); chunks = [];
    recorder.ondataavailable = e => chunks.push(e.data);
    recorder.onstop = () => { audioBlob = new Blob(chunks, { type: recorder.mimeType || 'audio/webm' });
      stream.getTracks().forEach(t => t.stop()); $('#mic').textContent = '🎤 Record'; updateAttach(); };
    recorder.start(); $('#mic').textContent = '⏹ Stop';
  } catch (e) { alert('Microphone not available'); }
};
function updateAttach() {
  const p = []; if (audioBlob) p.push('voice ' + Math.round(audioBlob.size / 1024) + ' KB'); if (photoBlob) p.push('photo ' + Math.round(photoBlob.size / 1024) + ' KB');
  $('#attach').textContent = p.length ? 'Attached: ' + p.join(', ') : '';
}

$('#send').onclick = async () => {
  const fd = new FormData(); fd.append('text', $('#q').value); fd.append('lang', $('#lang').value);
  let sent = $('#q').value.length; if (audioBlob) { fd.append('audio', audioBlob, 'voice.webm'); sent += audioBlob.size; }
  if (photoBlob) { fd.append('image', photoBlob, 'photo.jpg'); sent += photoBlob.size; }
  const box = $('#answer'); box.replaceChildren(el('p', 'Working...', 'muted')); $('#send').disabled = true;
  try {
    const r = await api('/api/ask', { method: 'POST', body: fd }); const raw = await r.text();
    if (!r.ok) { box.replaceChildren(el('div', 'Error: ' + r.status, 'card stop')); return; }
    renderAnswer(JSON.parse(raw), sent, raw.length);
    audioBlob = photoBlob = null; $('#photo').value = ''; updateAttach();
  } catch (e) { box.replaceChildren(el('div', e.message, 'card stop')); } finally { $('#send').disabled = false; }
};

function renderAnswer(a, sent, received) {
  const box = $('#answer'); const cls = { answer: a.mode === 'warnings_first' ? 'card warn' : 'card', clarify: 'card ask', refused: 'card stop', not_covered: 'card warn', error: 'card stop' }[a.status] || 'card';
  const card = el('div', undefined, cls);
  if (a.question) card.append(el('p', 'Q: ' + a.question, 'muted'));
  if (a.status === 'answer') {
    if (a.mode === 'warnings_first') card.append(el('b', 'SAFETY WARNING - read first'));
    const ol = el('ol');
    a.steps.forEach(s => { const li = el('li', s.text); const chip = el('span', s.cite, 'chip'); chip.onclick = () => showCitation(s.cite); li.append(chip); ol.append(li); });
    card.append(ol);
    if (a.audio_url) loadAudio(a.audio_url, card);
    const m = a.metrics;
    card.append(el('p', `${m.words} words | ${m.steps} steps | audio ${m.audio_seconds ?? '-'} s | tokens ${m.tokens_in}/${m.tokens_out} | ${m.cached ? 'cached | ' : ''}up ${(sent / 1024).toFixed(1)} KB, down ${(received / 1024).toFixed(1)} KB`, 'muted'));
  } else { card.append(el('p', a.message)); }
  box.replaceChildren(card);
  if (a.status === 'clarify') $('#q').focus();
}
async function loadAudio(url, card) {
  try { const r = await api(url); const b = await r.blob(); const au = el('audio'); au.controls = true; au.src = URL.createObjectURL(b); card.append(au); } catch (e) { }
}
async function showCitation(id) {
  const r = await api('/api/citation/' + encodeURIComponent(id)); const pre = $('#cite');
  if (!r.ok) { pre.textContent = 'Citation not available'; } else { const c = await r.json(); pre.textContent = `${c.doc}, page ${c.page}, "${c.section}"\n\n${c.text}`; }
  pre.hidden = false;
}
async function loadLogs() {
  const r = await api('/api/logs?limit=100&mask=' + $('#maskLog').checked); if (!r.ok) return; const d = await r.json();
  const t = el('table'); const h = el('tr'); ['Time', 'User', 'Status', 'Question', 'Answer', 'Cites', 'Tok'].forEach(x => h.append(el('th', x))); t.append(h);
  d.logs.forEach(l => { const tr = el('tr'); [l.ts, l.username + ' (' + l.role + ')', l.status + (l.cached ? ' (cache)' : ''), l.question, l.answer, l.citations.join(', '), l.tokens_in + '/' + l.tokens_out].forEach(x => tr.append(el('td', x))); t.append(tr); });
  $('#logRows').replaceChildren(t);
}
$('#reload').onclick = loadLogs; $('#maskLog').onchange = loadLogs;
showApp();
