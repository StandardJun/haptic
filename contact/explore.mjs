const $ = id => document.getElementById(id);
const organCanvas = $('organ');
const mapCanvas = $('map');
const chartCanvas = $('curve');
const defaultView = {yaw: -.6, pitch: .48, zoom: 1};
const view = {...defaultView};
const radiansPerDegree = Math.PI / 180;
const visibilityTolerance = .02;
const leftView = {zoom: defaultView.zoom};
const layers = {
  mean_logE: {label: '예상 강성 [kPa]', colors: ['#315c9a', '#5bb7aa', '#f3c366'],
    range: [.5, 5.5], colorValue: logE => 10 ** logE / 1000, format: value => value.toFixed(1)},
  sd_logE: {label: '불확실성 [σ(log₁₀E)]', colors: ['#e4f1ee', '#8c9cca', '#5c3693'], format: value => value.toFixed(2)},
  p_abnormal: {label: '이상 확률 [%]', colors: ['#ecf2e9', '#eab569', '#a73850'], format: value => Math.round(value * 100).toString()},
};
layers.corrected_logE = {...layers.mean_logE, label: 'Exploration 보정 강성 [kPa]'};
layers.detection = {...layers.p_abnormal, label: 'Exploration 이상 확률 [%]'};

let scene;
let latestStep;
let layer = 'mean_logE';
let jobId = null;
let pendingVertex = null;
let running = false;
let commandPending = false;
let pointer = null;
let redraw = 0;
let focusFrame = null;
let contactHold = null;
let fixedRim = [];

const nextVertex = () => contactHold === null ? pendingVertex : null;
const usesMapRange = () => scene.pipeline && (layer === 'mean_logE' || layer === 'sd_logE'
  || (scene.geometry_calibrated && layer === 'corrected_logE'));
const initialLayer = () => scene.geometry_calibrated ? 'corrected_logE' : 'mean_logE';

function status(message, error = false) {
  if ($('status').textContent !== message) $('status').textContent = message;
  $('runStatus').classList.toggle('error', error);
}

async function api(path, body) {
  const options = body === undefined ? {} : {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
  };
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw Error(data.error ?? '서버 요청이 실패했습니다.');
  return data;
}

function prepare(canvas) {
  const {width, height} = canvas.getBoundingClientRect();
  const pixelRatio = window.devicePixelRatio || 1;
  const bufferWidth = Math.round(width * pixelRatio);
  const bufferHeight = Math.round(height * pixelRatio);
  if (canvas.width !== bufferWidth) canvas.width = bufferWidth;
  if (canvas.height !== bufferHeight) canvas.height = bufferHeight;
  const ctx = canvas.getContext('2d');
  ctx.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return {ctx, width, height};
}

function project(points, width, height, camera, orientation = view) {
  const cy = Math.cos(orientation.yaw), sy = Math.sin(orientation.yaw);
  const cp = Math.cos(orientation.pitch), sp = Math.sin(orientation.pitch);
  const [cx, cyWorld, cz] = camera?.center_mm ?? scene.center_mm;
  const radius = camera?.radius_mm ?? scene.radius_mm;
  const magnification = Math.min(width, height) * .47 / radius * (camera?.zoom ?? view.zoom);
  return points.map(([px, py, pz]) => {
    const x = px - cx, y = py - cyWorld, z = pz - cz;
    const rotatedY = sy * x + cy * y;
    return [width / 2 + magnification * (cy * x - sy * y),
      height / 2 - magnification * (cp * z + sp * rotatedY), cp * rotatedY - sp * z];
  });
}

function faceColor(colors, value) {
  const offset = 2 * Math.max(0, Math.min(1, value));
  const index = Math.min(1, Math.floor(offset));
  const [left, right] = colors.slice(index, index + 2);
  const rgb = [1, 3, 5].map(i => {
    const a = parseInt(left.slice(i, i + 2), 16), b = parseInt(right.slice(i, i + 2), 16);
    return Math.round(a + (b - a) * (offset - index));
  });
  return `rgb(${rgb.join(',')})`;
}

function marker(ctx, [x, y], color, size, ring, behind) {
  ctx.beginPath();
  ctx.arc(x, y, size, 0, 2 * Math.PI);
  if (!ring) {
    ctx.fillStyle = color;
    ctx.fill();
  }
  ctx.setLineDash(behind ? [3, 2] : []);
  ctx.lineWidth = ring ? 4.6 : 1.9;
  ctx.strokeStyle = '#fff';
  ctx.stroke();
  if (ring) {
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = color;
    ctx.stroke();
  }
  ctx.setLineDash([]);
}

function frontTriangles(faces, projected) {
  const triangles = [];
  for (const indices of faces) {
    const points = indices.map(index => projected[index]);
    const [a, b, c] = points;
    const area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    if (area < -.001) triangles.push({indices, points, depth: (a[2] + b[2] + c[2]) / 3});
  }
  triangles.sort((a, b) => b.depth - a.depth);
  return triangles;
}

function paintTriangles(ctx, triangles, color) {
  for (const triangle of triangles) {
    const {points} = triangle;
    ctx.fillStyle = color(triangle);
    ctx.beginPath();
    ctx.moveTo(...points[0].slice(0, 2));
    ctx.lineTo(...points[1].slice(0, 2));
    ctx.lineTo(...points[2].slice(0, 2));
    ctx.closePath();
    ctx.fill();
    ctx.lineWidth = .6;
    ctx.strokeStyle = ctx.fillStyle;
    ctx.stroke();
    ctx.strokeStyle = '#244d551c';
    ctx.lineWidth = .4;
    ctx.stroke();
  }
}

function fixedRimPaths(vertices) {
  return [0, 1].flatMap(axis => {
    const coordinates = vertices.map(point => point[axis]);
    const limits = [Math.min(...coordinates), Math.max(...coordinates)];
    return limits.map(limit => coordinates
      .flatMap((coordinate, index) => coordinate === limit ? [index] : [])
      .sort((a, b) => vertices[a][1 - axis] - vertices[b][1 - axis]));
  });
}

function drawFixedRim(ctx, projected) {
  ctx.save();
  ctx.strokeStyle = '#4054a4';
  ctx.lineWidth = 2.5;
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  ctx.beginPath();
  for (const side of fixedRim) {
    ctx.moveTo(...projected[side[0]].slice(0, 2));
    for (const vertex of side.slice(1)) ctx.lineTo(...projected[vertex].slice(0, 2));
  }
  ctx.stroke();
  ctx.restore();
}

function drawSurface(canvas, positions, map, pins, inclusion = null, camera = null, body = null) {
  const {ctx, width, height} = prepare(canvas);
  const projected = project(positions, width, height, camera);
  const triangles = frontTriangles(body?.faces ?? scene.faces, projected);
  if (inclusion?.faces.length) {
    const inside = project(inclusion.vertices_mm, width, height, camera);
    const depths = inside.map(point => point[2]);
    const near = Math.min(...depths), span = Math.max(...depths) - near;
    paintTriangles(ctx, frontTriangles(inclusion.faces, inside), ({depth}) =>
      faceColor(['#a94223', '#df7131', '#ffbf73'], 1 - (depth - near) / span));
  }
  const style = layers[layer];
  const [low, high] = style.range;
  const colors = map ? style.colors : ['#c1dfd8', '#83b5ad', '#428c81'];
  ctx.globalAlpha = body ? (inclusion?.faces.length ? .48 : .88) : map ? .60 : .28;
  paintTriangles(ctx, triangles, ({indices, depth}) => {
    if (body) {
      const topCount = scene.vertices_mm.length;
      if (indices.every(index => index >= topCount)) return '#7384a3';
      if (indices.some(index => index >= topCount)) return '#b2c4bf';
    }
    if (!map) return faceColor(colors, .45 - depth / (scene.radius_mm * 1.5));
    const average = indices.reduce((sum, index) => sum + map[layer][index], 0) / 3;
    const value = style.colorValue ? style.colorValue(average) : average;
    return faceColor(colors, high === low ? .5 : (value - low) / (high - low));
  });
  ctx.globalAlpha = 1;
  if (canvas === organCanvas && fixedRim.length) drawFixedRim(ctx, projected);
  for (const [vertex, color, size, ring] of pins) {
    if (vertex == null) continue;
    const behind = map && projectedOcclusion(vertex, projected) > visibilityTolerance;
    marker(ctx, projected[vertex], color, size, ring, behind);
  }
}

function displaced(vertices, motion, gain) {
  return motion ? vertices.map((point, i) => motion[i]?.map((value, j) => point[j] + gain * value) ?? point) : vertices;
}

function drawSurfaces() {
  redraw = 0;
  if (!scene) return;
  const active = latestStep;
  const pending = nextVertex();
  const gain = Number($('gain').value);
  const completed = pending === null ? active : null;
  const body = scene.body_render;
  const positions = displaced(body?.vertices_mm ?? scene.vertices_mm, completed?.displacement_mm, gain);
  const reference = scene.inclusion_render;
  const inclusion = reference ? {faces: reference.faces,
    vertices_mm: displaced(reference.vertices_mm, completed?.inclusion_displacement_mm, gain)} : null;
  const pendingPin = [pending, '#e39829', 6];
  const organPin = pending === null ? [active.vertex_id, '#b44b45', 6] : pendingPin;
  const camera = body ? {zoom: leftView.zoom, center_mm: body.center_mm, radius_mm: body.radius_mm} : leftView;
  drawSurface(organCanvas, positions, null, [organPin], inclusion, camera, body);
  const observed = active.map.observed_vertices.map(vertex => [vertex, '#176459', 4.5]);
  const selected = pending === null ? [active.vertex_id, '#e39829', 9, true] : pendingPin;
  drawSurface(mapCanvas, scene.vertices_mm, active.map, [...observed, selected]);
}

function requestSurfaceDraw() {
  if (!redraw) redraw = requestAnimationFrame(drawSurfaces);
}

function cancelFocus() {
  if (focusFrame !== null) cancelAnimationFrame(focusFrame);
  focusFrame = null;
}

function projectedOcclusion(vertex, points) {
  const [x, y, depth] = points[vertex];
  let nearest = depth;
  for (const face of scene.faces) {
    if (face.includes(vertex)) continue;
    const a = points[face[0]], b = points[face[1]], c = points[face[2]];
    const bx = b[0] - a[0], by = b[1] - a[1], cx = c[0] - a[0], cy = c[1] - a[1];
    const area = bx * cy - by * cx;
    if (area >= -.001) continue;
    const wb = ((x - a[0]) * cy - (y - a[1]) * cx) / area;
    const wc = (bx * (y - a[1]) - by * (x - a[0])) / area;
    const wa = 1 - wb - wc;
    if (wa >= 0 && wb >= 0 && wc >= 0) nearest = Math.min(nearest, wa * a[2] + wb * b[2] + wc * c[2]);
  }
  return depth - nearest;
}

function contactYaw(vertex, femPositions) {
  const {yaw: current, pitch} = view;
  if (vertex == null || pointer || nextVertex() !== null) return current;
  const occlusion = yaw => {
    const orientation = {yaw, pitch};
    const width = mapCanvas.clientWidth, height = mapCanvas.clientHeight;
    const points = project(scene.vertices_mm, width, height, null, orientation);
    const gap = projectedOcclusion(vertex, points);
    if (!femPositions) return gap;
    const femGap = projectedOcclusion(vertex, project(femPositions, width, height, null, orientation));
    return Math.max(gap, femGap);
  };
  let best = current;
  let bestOcclusion = occlusion(current);
  if (bestOcclusion <= visibilityTolerance) return current;

  // Search both directions around world Z at the current, manually chosen elevation.
  const stepDegrees = 4;
  for (let degrees = stepDegrees; degrees <= 180; degrees += stepDegrees) {
    let closestTurn = null;
    for (const direction of [-1, 1]) {
      const candidate = current + direction * degrees * radiansPerDegree;
      const gap = occlusion(candidate);
      if (gap <= visibilityTolerance) {
        let low = degrees - stepDegrees, high = degrees;
        for (let i = 0; i < 4; i++) {
          const halfway = (low + high) / 2;
          if (occlusion(current + direction * halfway * radiansPerDegree) <= visibilityTolerance) high = halfway;
          else low = halfway;
        }
        if (closestTurn === null || high < Math.abs(closestTurn)) closestTurn = direction * high;
      }
      if (gap < bestOcclusion) {
        best = candidate;
        bestOcclusion = gap;
      }
    }
    if (closestTurn !== null) return current + closestTurn * radiansPerDegree;
  }
  return best;
}

function rotateToContact() {
  cancelFocus();
  const femPositions = displaced(scene.vertices_mm, latestStep.displacement_mm, Number($('gain').value));
  const targetYaw = contactYaw(latestStep.vertex_id, femPositions);
  const fromYaw = view.yaw;
  const turn = Math.abs(targetYaw - fromYaw);
  if (!turn) return;
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
    view.yaw = targetYaw;
    requestSurfaceDraw();
    return;
  }
  const duration = 450 + 200 * Math.min(1, turn / Math.PI);
  const started = performance.now();
  function advance(now) {
    const t = Math.min(1, (now - started) / duration);
    const eased = t * t * (3 - 2 * t);
    view.yaw = fromYaw + (targetYaw - fromYaw) * eased;
    requestSurfaceDraw();
    focusFrame = t < 1 ? requestAnimationFrame(advance) : null;
  }
  focusFrame = requestAnimationFrame(advance);
}

function drawCurve() {
  const {ctx, width, height} = prepare(chartCanvas);
  const active = latestStep;
  ctx.fillStyle = '#516974';
  ctx.font = '11px system-ui';
  if (!active?.force_mN) {
    ctx.textAlign = 'center';
    ctx.fillText('접촉을 완료하면 힘–변위 곡선이 표시됩니다.', width / 2, height / 2);
    return;
  }
  const left = 38, top = 22, right = width - 19, bottom = height - 22;
  const fit = active.hertz_fit;
  const maxForce = Math.max(active.peak_force_mN, ...(fit?.force_mN ?? []), .001) * 1.11;
  const maxDepth = Math.max(scene.depth_mm, ...active.depth_mm);
  ctx.textAlign = 'left';
  for (let i = 0; i <= 3; i++) {
    const y = bottom - (bottom - top) * i / 3;
    ctx.strokeStyle = '#e2ebec';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(left, y);
    ctx.lineTo(right, y);
    ctx.stroke();
    ctx.fillText((maxForce * i / 3).toFixed(2), 0, y + 3);
  }
  ctx.fillText('mN', 2, 9);
  ctx.fillText('0', left, height - 5);
  ctx.textAlign = 'right';
  ctx.fillText(`${maxDepth.toFixed(2)} mm`, right, height - 5);
  const point = (depth, force) => [left + depth / maxDepth * (right - left),
    bottom - force / maxForce * (bottom - top)];
  if (fit) {
    ctx.strokeStyle = '#db8830';
    ctx.lineWidth = 2;
    ctx.beginPath();
    fit.depth_mm.forEach((depth, i) => {
      const position = point(depth, fit.force_mN[i]);
      if (i === 0) ctx.moveTo(...position);
      else ctx.lineTo(...position);
    });
    ctx.stroke();
  }
  ctx.fillStyle = '#126656';
  active.depth_mm.forEach((depth, i) => {
    ctx.beginPath();
    ctx.arc(...point(depth, active.force_mN[i]), 3, 0, 2 * Math.PI);
    ctx.fill();
  });
}

function renderSnapshot() {
  const active = latestStep;
  $('vertex').textContent = active.vertex_id ?? '—';
  $('force').textContent = active.force_mN ? `${active.peak_force_mN.toFixed(3)} mN` : '—';
  $('stiffness').textContent = active.force_mN ? `${active.apparent_E_kPa.toFixed(2)} kPa` : '—';
  $('mapMetrics').hidden = !scene.pipeline || (scene.body_render && !scene.geometry_calibrated) || active.step === 0;
  if (!$('mapMetrics').hidden) {
    const model = scene.geometry_calibrated ? '기하 보정 GP'
      : scene.calibrated_report ? 'Exploration 판정' : 'Stiffness mapping';
    const count = active.map.calibrated_contacts;
    const used = count == null ? '' : ` (보정에 사용 ${count}/${active.step}회)`;
    const truthCount = active.map.surface_truth_vertices;
    const rmseLabel = truthCount == null ? 'log₁₀ 강성 RMSE' : `log₁₀ 표면강성 RMSE (${truthCount}점)`;
    $('mapMetrics').textContent = `${model}${used} · 투영 정답 기준 Dice ${active.map.dice.toFixed(3)} · ${rmseLabel} ${active.map.rmse.toFixed(3)}`;
  }
  drawCurve();
  requestSurfaceDraw();
}

function showLayer() {
  const style = layers[layer];
  const autoRange = usesMapRange();
  if (autoRange) {
    const raw = latestStep.map[layer];
    const values = style.colorValue ? raw.map(style.colorValue) : raw;
    style.range = [Math.min(...values), Math.max(...values)];
  }
  const {label, colors, range, format} = style;
  const [low, high] = range;
  const uniform = low === high;
  const minDigits = layer === 'sd_logE' ? 3 : 1;
  const digits = uniform ? minDigits : Math.min(6, Math.max(minDigits, 1 - Math.floor(Math.log10(high - low))));
  const ticks = uniform ? [low] : [low, (low + high) / 2, high];
  const clipped = !autoRange && (layer === 'mean_logE' || layer === 'corrected_logE');
  $('scaleLabel').textContent = label;
  $('ramp').style.background = uniform ? colors[1] : `linear-gradient(90deg,${colors.join(',')})`;
  $('ticks').replaceChildren(...ticks.map((value, index) => {
    const tick = document.createElement('span');
    const prefix = clipped ? ['≤', '', '≥'][index] : '';
    tick.textContent = prefix + (autoRange ? value.toFixed(digits) : format(value));
    return tick;
  }));
  for (const button of $('layers').querySelectorAll('button')) button.setAttribute('aria-pressed', button.dataset.layer === layer);
  requestSurfaceDraw();
}

function showProgress(completed) {
  $('progress').value = completed;
  $('count').textContent = `${completed} / ${scene.budget}`;
}

function updateButtons() {
  $('start').disabled = running || commandPending;
  $('nextStep').disabled = running || commandPending;
  $('resetView').disabled = commandPending;
  $('surfaceSelect').disabled = running || commandPending;
}

function setRunning(value) {
  running = value;
  updateButtons();
}

function showReadyStatus() {
  const depth = `최대 압입 깊이 ${scene.depth_mm.toFixed(2)} mm`;
  if (scene.surfaces) {
    const extent = scene.extent_mm.map(value => value.toFixed(0)).join(' × ');
    if (scene.body_render) {
      status(`${scene.surfaces[scene.surface]} · ${extent} mm · 접촉 후보 ${scene.n_contact_candidates}곳 · ${depth}`);
      return;
    }
    const labels = {liver: '간', spleen: '비장', pancreas: '췌장', other: '기타'};
    const [organ, probability] = Object.entries(scene.organ_probabilities)
      .reduce((best, entry) => entry[1] > best[1] ? entry : best);
    status(`${scene.surfaces[scene.surface]} · ${extent} mm · 인식 ${labels[organ]} ${(probability * 100).toFixed(1)}% · 접촉 후보 ${scene.n_contact_candidates}곳`);
    return;
  }
  const support = scene.fixed_rim ? ' · 둘레 고정' : '';
  status(scene.pipeline ? `합성 돔 장면 ${scene.scene_id}${support} · 접촉 후보 ${scene.n_contact_candidates}곳 · ${depth}`
    : `${depth} · 실행을 시작하면 접촉마다 지도가 갱신됩니다.`);
}

function clearRunDisplay() {
  clearContactHold();
  cancelFocus();
  pendingVertex = null;
  latestStep = {step: 0, map: scene.initial_map};
  showProgress(0);
  showLayer();
  renderSnapshot();
}

function clearContactHold() {
  if (contactHold !== null) clearTimeout(contactHold);
  contactHold = null;
}

function holdCompletedContact() {
  clearContactHold();
  contactHold = setTimeout(() => {
    contactHold = null;
    if (nextVertex() === null) return;
    renderSnapshot();
  }, 1350);
}

async function poll(id) {
  if (id !== jobId) return;
  try {
    const state = await api(`/api/jobs/${id}?after=${latestStep.step}`);
    if (id !== jobId) return;
    const previousPending = pendingVertex;
    pendingVertex = state.status === 'running' ? state.vertex_id : null;
    const newStep = state.steps.at(-1);
    if (newStep) {
      latestStep = newStep;
      if (usesMapRange()) showLayer();
    }
    if (state.status !== 'running') clearContactHold();
    else if (newStep) holdCompletedContact();
    showProgress(state.completed);
    if (newStep || previousPending !== pendingVertex) renderSnapshot();
    if (newStep) rotateToContact();
    if (state.status === 'running') {
      let message = '다음 접촉 위치를 고르고 있습니다…';
      if (contactHold !== null) {
        message = `지점 ${latestStep.vertex_id} 압입 완료 · 지도 갱신`;
      } else if (pendingVertex !== null) {
        message = `Exploration이 고른 지점 ${pendingVertex}에서 FEM을 계산 중 · 다음 접촉 ${state.completed + 1} / ${scene.budget}`;
      }
      status(message);
      setTimeout(() => poll(id), 350);
      return;
    }
    setRunning(false);
    if (state.status === 'error') status(`자동 탐색이 중단됐습니다${state.vertex_id === null ? '' : ` · 지점 ${state.vertex_id}`} · ${state.error}`, true);
    else if (state.status === 'paused') status(`지점 ${latestStep.vertex_id} 압입 완료 · 다음 단계 대기`);
    else if (state.termination_reason) status(`탐색 종료 · 누를 수 있는 지점 소진 · ${state.completed}회 압입`);
    else if (scene.geometry_calibrated) status(`탐색 완료 · ${state.completed}회 압입 · 보정 지도 갱신`);
    else if (scene.calibrated_report) status(`탐색 완료 · ${state.completed}회 압입 · Exploration 이상 판정 갱신`);
    else status(`탐색 완료 · ${state.completed}회 압입 및 지도 갱신`);
  } catch (error) {
    if (id !== jobId) return;
    clearContactHold();
    setRunning(false);
    status(`서버에서 탐색 상태를 불러오지 못했습니다 · ${error.message}`, true);
  }
}

async function startExploration(mode) {
  if (running || commandPending || !scene) return;
  commandPending = true;
  setRunning(true);
  status(mode === 'step' ? '다음 접촉 위치를 고르고 있습니다…' : '자동 탐색을 시작합니다…');
  try {
    const job = await api('/api/explore', {mode});
    if (job.id !== jobId) {
      jobId = job.id;
      clearRunDisplay();
    }
  } catch (error) {
    setRunning(false);
    status(error.message, true);
    return;
  } finally {
    commandPending = false;
    updateButtons();
  }
  await poll(jobId);
}

$('nextStep').onclick = () => startExploration('step');
$('start').onclick = () => startExploration('all');
$('surfaceSelect').onchange = async event => {
  if (running || commandPending || !scene?.surfaces) return;
  commandPending = true;
  updateButtons();
  status('표면 메시와 초기 지도를 불러오는 중…');
  try {
    await loadScene(await api('/api/surface', {surface: event.target.value}));
  } catch (error) {
    $('surfaceSelect').value = scene.surface;
    status(error.message, true);
  } finally {
    commandPending = false;
    updateButtons();
  }
};

$('layers').onclick = event => {
  const button = event.target.closest('button[data-layer]');
  if (!button || !scene) return;
  layer = button.dataset.layer;
  showLayer();
};
$('gain').onchange = requestSurfaceDraw;
$('resetView').onclick = async () => {
  if (!scene || commandPending) return;
  commandPending = true;
  updateButtons();
  try {
    await api('/api/reset', {});
    jobId = null;
    Object.assign(view, defaultView);
    leftView.zoom = defaultView.zoom;
    layer = initialLayer();
    clearRunDisplay();
    setRunning(false);
    showReadyStatus();
  } catch (error) {
    status(`초기화하지 못했습니다 · ${error.message}`, true);
  } finally {
    commandPending = false;
    updateButtons();
  }
};

for (const canvas of [organCanvas, mapCanvas]) {
  canvas.addEventListener('pointerdown', event => {
    if (!scene || pointer || event.button !== 0) return;
    pointer = {id: event.pointerId, x: event.clientX, y: event.clientY};
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener('pointermove', event => {
    if (pointer?.id !== event.pointerId) return;
    cancelFocus();
    view.yaw += (event.clientX - pointer.x) * .008;
    view.pitch = Math.max(-1.50, Math.min(1.50, view.pitch + (event.clientY - pointer.y) * .008));
    pointer.x = event.clientX;
    pointer.y = event.clientY;
    requestSurfaceDraw();
  });
  canvas.addEventListener('lostpointercapture', () => { pointer = null; });
  canvas.addEventListener('wheel', event => {
    if (!scene) return;
    event.preventDefault();
    const isLeft = canvas === organCanvas;
    const camera = isLeft ? leftView : view;
    const scale = Math.exp(-event.deltaY * .001);
    camera.zoom = Math.max(.45, Math.min(isLeft ? 8 : 4, camera.zoom * scale));
    requestSurfaceDraw();
  }, {passive: false});
}

const resizeObserver = new ResizeObserver(() => {
  if (!scene) return;
  requestSurfaceDraw();
  drawCurve();
});
for (const canvas of [organCanvas, mapCanvas, chartCanvas]) resizeObserver.observe(canvas);

async function loadScene(nextScene) {
  scene = nextScene;
  layer = initialLayer();
  Object.assign(view, defaultView);
  leftView.zoom = defaultView.zoom;
  fixedRim = scene.fixed_rim ? fixedRimPaths(scene.vertices_mm) : [];
  $('fixedRimKey').hidden = !scene.fixed_rim;
  $('surfaceChooser').hidden = !scene.surfaces;
  if (scene.surfaces) {
    $('surfaceSelect').replaceChildren(...Object.entries(scene.surfaces).map(([key, label]) => new Option(label, key)));
    $('surfaceSelect').value = scene.surface;
  }
  layers.sd_logE.range = [0, Math.max(.4, ...scene.initial_map.sd_logE)];
  layers.p_abnormal.range = [0, 1];
  layers.detection.range = layers.p_abnormal.range;
  if (scene.pipeline) {
    document.querySelector('.workspace').classList.add('pipeline');
    $('inclusionCount').textContent = ` ${scene.n_inclusions}개`;
    const baseline = scene.initial_map.background_logE;
    layers.corrected_logE.range = [baseline + Math.log10(.65), baseline + Math.log10(4)];
    layers.corrected_logE.colorValue = scene.geometry_calibrated ? layers.mean_logE.colorValue : null;
    layers.corrected_logE.label = scene.geometry_calibrated ? '기하 보정 강성 [kPa]' : 'Exploration 보정 강성 [kPa]';
    layers.corrected_logE.format = logE => (10 ** logE / 1000).toFixed(1);
    layers.detection.label = scene.geometry_calibrated ? '보정 이상 확률 [%]' : 'Exploration 이상 확률 [%]';
    const shape = scene.body_render ? '블록' : scene.surfaces ? '장기' : '돔';
    const support = scene.fixed_rim ? ', 고정 경계' : '';
    organCanvas.setAttribute('aria-label', `반투명 ${shape} 표면${support}, 내포물, FEM 접촉 위치`);
    mapCanvas.setAttribute('aria-label', `관측한 위치와 선택한 위치가 표시된 ${shape} 표면 지도`);
  }
  $('explorationControls').hidden = !scene.calibrated_report;
  $('progress').max = scene.budget;
  clearRunDisplay();
  jobId = scene.job_id;
  setRunning(Boolean(jobId));
  if (jobId) await poll(jobId);
  else showReadyStatus();
}

try {
  await loadScene(await api('/api/scene'));
} catch (error) {
  status(`장면을 불러오지 못했습니다 · ${error.message}`, true);
}
