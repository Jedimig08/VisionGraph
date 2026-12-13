function el(id) { return document.getElementById(id); }
function url(path) { return new URL(path, document.baseURI).href; }
function value(number, digits) {
  return number === null || number === undefined ? '—' : Number(number).toFixed(digits === undefined ? 1 : digits);
}

async function get(path) {
  const response = await fetch(url(path), { cache: 'no-store' });
  if (!response.ok) throw new Error('request failed: ' + response.status);
  return response.json();
}

async function post(path) {
  const response = await fetch(url(path), { method: 'POST' });
  return response.json();
}

function render(s) {
  const pose = s.pose || {};
  el('state').textContent = s.running ? 'running' : 'stopped';
  el('freshness').textContent = s.updated_at
    ? 'updated ' + Math.max(0, Math.round(Date.now() / 1000 - s.updated_at)) + 's ago'
    : 'no updates';
  el('start').disabled = s.running;
  el('stop').disabled = !s.running;
  el('error').hidden = !s.error;
  el('error').textContent = s.error || '';
  el('config').textContent = s.camera_id
    ? 'camera ' + s.camera_id + (s.resolution ? ' · ' + s.resolution.join('x') : '') + ' · ' + s.fps + ' FPS'
    : 'camera and resolution come from command-line arguments';
  if (pose.calibration_confirmed) el('calibration').textContent = 'locked';
  else if (pose.calibration_pending || pose.calibrated) el('calibration').textContent = 'pending (auto-confirming)';
  else el('calibration').textContent = 'collecting observations';
  const detected = pose.detected_ids || [];
  const missing = pose.missing_ids || [];
  el('markers').textContent = detected.length
    ? 'detected: ' + detected.join(', ') + ' | missing: ' + (missing.length ? missing.join(', ') : 'none')
    : 'no markers';
  el('x').textContent = value(pose.x_mm);
  el('y').textContent = value(pose.y_mm);
  el('angle').textContent = value(pose.angle_deg, 2);
  el('reliability').textContent = value(pose.reliability, 2);
  el('reason').textContent = pose.reason || 'not started';
}

async function refresh() {
  try { render(await get('api/state')); }
  catch (error) { el('message').textContent = error.message; }
}

async function action(path) {
  el('message').textContent = 'working...';
  try {
    const result = await post(path);
    el('message').textContent = result.message || '';
  } catch (error) {
    el('message').textContent = error.message;
  }
  refresh();
}

el('start').addEventListener('click', function () { action('api/start'); });
el('stop').addEventListener('click', function () { action('api/stop'); });

refresh();
setInterval(refresh, 1000);
