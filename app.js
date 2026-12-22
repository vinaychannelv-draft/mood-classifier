const $ = id => document.getElementById(id);
const c = $('c'), ctx = c.getContext('2d'), video = document.createElement('video');
video.muted = true; video.playsInline = true;
let custom = null, labels = [], stream = null, smooth = {}, run = 0;

async function init() {
  try {
    await faceapi.nets.tinyFaceDetector.loadFromUri('weights');
    await faceapi.nets.faceExpressionNet.loadFromUri('weights');
  } catch (e) {
    $('status').textContent = 'Model did not load. Run this folder through a local server (see README).';
    return;
  }
  try {                       // your Teachable Machine model, if present in /model
    const meta = await fetch('model/metadata.json');
    if (meta.ok) {
      labels = (await meta.json()).labels.map(l => l.trim());
      custom = await faceapi.tf.loadLayersModel('model/model.json');
    }
  } catch (e) { console.warn('Custom model not loaded', e); custom = null; }
  $('status').textContent = custom ? 'Using your Teachable Machine model.' : 'Using the built-in pre-trained model.';
  $('cam').disabled = $('file').disabled = false;
}

async function classify(source) {
  // Close-up faces can be missed at one detector size, so try several
  let face, options;
  for (const inputSize of [416, 320, 224]) {
    options = new faceapi.TinyFaceDetectorOptions({ inputSize, scoreThreshold: 0.4 });
    face = await faceapi.detectSingleFace(source, options);
    if (face) break;
  }
  if (!face) return null;
  const b = face.box;
  if (!custom) {
    const r = await faceapi.detectSingleFace(source, options).withFaceExpressions();
    return r && { box: b, scores: Object.fromEntries(['happy','sad','angry','surprised','fearful','disgusted','neutral'].map(k => [k, r.expressions[k]])) };
  }
  // Teachable Machine trains on the centre square of the whole frame, so do the same
  const side = Math.min(source.width, source.height), t = document.createElement('canvas');
  t.width = t.height = 224;
  t.getContext('2d').drawImage(source, (source.width - side)/2, (source.height - side)/2, side, side, 0, 0, 224, 224);
  const out = faceapi.tf.tidy(() => custom.predict(faceapi.tf.browser.fromPixels(t).toFloat().div(127.5).sub(1).expandDims(0)));
  const p = await out.data(); out.dispose();
  return { box: b, scores: Object.fromEntries(labels.map((l, i) => [l, p[i]])) };
}

function show(res, live) {
  if (!res) { $('mood').textContent = 'No face found'; $('conf').textContent = 'Face the camera in good light.'; $('bars').innerHTML = ''; smooth = {}; return; }
  // Average recent frames so the live result does not flicker
  for (const [k, v] of Object.entries(res.scores)) smooth[k] = live && k in smooth ? smooth[k]*0.7 + v*0.3 : v;
  const list = Object.entries(smooth).sort((a, b) => b[1] - a[1]);
  $('mood').textContent = list[0][1] < 0.5 ? 'Not sure' : list[0][0];
  $('conf').textContent = `Top score: ${list[0][0]}, ${Math.round(list[0][1]*100)}%`;
  $('bars').replaceChildren(...Object.keys(res.scores).map(k => {
    const row = document.createElement('div'); row.className = 'bar';
    const name = document.createElement('span'); name.textContent = k;
    const track = document.createElement('div'), fill = document.createElement('i'); fill.style.width = smooth[k]*100 + '%'; track.append(fill);
    const num = document.createElement('span'); num.textContent = Math.round(smooth[k]*100) + '%';
    row.append(name, track, num); return row;
  }));
  const b = res.box; ctx.strokeStyle = '#fff'; ctx.lineWidth = Math.max(2, c.width/250); ctx.strokeRect(b.x, b.y, b.width, b.height);
}

function stop() { run++; stream?.getTracks().forEach(t => t.stop()); stream = null; smooth = {}; $('cam').textContent = 'Start camera'; }

async function loop(id) {
  while (id === run) {
    const frame = document.createElement('canvas'); frame.width = video.videoWidth; frame.height = video.videoHeight;
    const g = frame.getContext('2d'); g.translate(frame.width, 0); g.scale(-1, 1); g.drawImage(video, 0, 0);
    const res = await classify(frame);
    if (id !== run) return;
    c.width = frame.width; c.height = frame.height; ctx.drawImage(frame, 0, 0); show(res, true);
    await new Promise(requestAnimationFrame);
  }
}

$('cam').onclick = async () => {
  if (stream) return stop();
  try {
    stop(); stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user' } });
    video.srcObject = stream; await video.play();
    $('hint').hidden = true; $('cam').textContent = 'Stop camera'; loop(run);
  } catch (e) { stop(); $('status').textContent = 'Camera unavailable. Allow camera access or choose a photo.'; }
};

$('file').onchange = async e => {
  const f = e.target.files[0]; if (!f) return;
  stop(); const id = run;
  const img = await faceapi.bufferToImage(f);
  if (id !== run) return;
  c.width = img.width; c.height = img.height; ctx.drawImage(img, 0, 0); $('hint').hidden = true;
  show(await classify(img), false); e.target.value = '';
};
init();
