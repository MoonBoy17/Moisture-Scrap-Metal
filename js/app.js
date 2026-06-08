import { GRAND_TOTAL, MONTHS, RAW, HOURS, generateAlerts, ANOMALIES, getShiftDistribution } from './data.js';
import { ThermalProcessor } from './thermal-processor.js';
import { MLEngine } from './ml-engine.js';
import { AlertEngine } from './alert-engine.js';
import { fetchWeather, getWeatherIcon, getEnvironmentalRisk } from './weather-api.js';
import { renderMonthlyChart, renderHourlyChart, renderNightVsDayChart, renderFeatureImportanceChart, renderConfusionMatrix, renderIntensityHeatmap } from './charts.js';

const thermal = new ThermalProcessor(48);  // Higher resolution grid for smoother visuals
const mlEngine = new MLEngine();
const alertEngine = new AlertEngine();

// ─── LIVE CAMERA SIMULATOR ──────────────────────────────────────────
class LiveCameraSimulator {
  constructor(gridSize = 48) {
    this.gridSize = gridSize;
    this.currentScene = null;
    this.changeScene();
  }

  changeScene() {
    const R = this.gridSize;
    const C = this.gridSize;
    // 45% chance of moisture/wet scrap
    const isWet = Math.random() > 0.55;
    
    // Vessel bounds align with VESSEL_ROI (20% to 86%)
    const leftCol = Math.round(C * 0.20);
    const rightCol = Math.round(C * 0.86);
    const topRow = 0;
    const bottomRow = R - 1;

    // Simulate scrap metal pieces inside the vessel interior
    const scrapPieces = [];
    const numPieces = 15 + Math.floor(Math.random() * 20);
    for (let i = 0; i < numPieces; i++) {
      scrapPieces.push({
        r: Math.random() * R,
        c: leftCol + Math.random() * (rightCol - leftCol),
        radius: 3 + Math.random() * 8,
        temp: 26 + Math.random() * 16 // warmer scrap pieces (26°C to 42°C)
      });
    }

    // Hot vessel walls (reflective and insulated, 42°C to 54°C)
    const walls = [];
    for (let r = 0; r < R; r++) {
      walls.push({ r, c: leftCol, temp: 42 + Math.random() * 12 });
      walls.push({ r, c: rightCol, temp: 42 + Math.random() * 12 });
    }
    for (let c = leftCol; c <= rightCol; c++) {
      walls.push({ r: bottomRow, c, temp: 42 + Math.random() * 12 });
    }

    // Wet zones (puddles of water) - only if isWet is true
    const wetZones = [];
    if (isWet) {
      const numZones = 1 + Math.floor(Math.random() * 2);
      for (let i = 0; i < numZones; i++) {
        wetZones.push({
          r: 6 + Math.random() * (R - 12),
          c: leftCol + 6 + Math.random() * (rightCol - leftCol - 12),
          radius: 5 + Math.random() * 7,
          temp: 11 + Math.random() * 5 // cold wet zones (11°C to 16°C)
        });
      }
    }

    this.currentScene = {
      isWet,
      scrapPieces,
      walls,
      wetZones,
      leftCol,
      rightCol
    };
  }

  generateFrame(ambientTemp = 25) {
    const R = this.gridSize;
    const C = this.gridSize;
    const scene = this.currentScene;
    
    // Pre-populate with cold background (outside the vessel)
    const baseGrid = Array.from({ length: R }, (_, r) =>
      Array.from({ length: C }, (_, c) => {
        // Outside the ROI is very cold background (reflecting metal gantry/ambient air: 11-14°C)
        let t = 12.0 + (Math.random() - 0.5) * 1.5;
        
        // Inside the ROI
        if (c >= scene.leftCol && c <= scene.rightCol) {
          // Perspective temperature gradient: top cooler, bottom warmer
          const rowFrac = r / (R - 1);
          t = ambientTemp + rowFrac * 6 + (Math.random() - 0.5) * 2;
        }
        return t;
      })
    );

    // Apply scrap components
    for (let r = 0; r < R; r++) {
      for (let c = scene.leftCol; c <= scene.rightCol; c++) {
        for (const piece of scene.scrapPieces) {
          const dist = Math.sqrt((r - piece.r) ** 2 + (c - piece.c) ** 2);
          if (dist < piece.radius) {
            const factor = 1 - dist / piece.radius;
            baseGrid[r][c] += (piece.temp - baseGrid[r][c]) * factor * 0.75;
          }
        }
      }
    }

    // Apply walls
    for (const wall of scene.walls) {
      for (let dr = -1; dr <= 1; dr++) {
        for (let dc = -1; dc <= 1; dc++) {
          const nr = wall.r + dr;
          const nc = wall.c + dc;
          if (nr >= 0 && nr < R && nc >= 0 && nc < C) {
            const dist = Math.sqrt(dr*dr + dc*dc);
            const factor = dist === 0 ? 1.0 : dist === 1.0 ? 0.45 : 0.2;
            baseGrid[nr][nc] += (wall.temp - baseGrid[nr][nc]) * factor * 0.85;
          }
        }
      }
    }

    // Apply cold wet zones
    for (const zone of scene.wetZones) {
      for (let r = 0; r < R; r++) {
        for (let c = scene.leftCol; c <= scene.rightCol; c++) {
          const dist = Math.sqrt((r - zone.r) ** 2 + (c - zone.c) ** 2);
          if (dist < zone.radius) {
            const factor = 1 - dist / zone.radius;
            baseGrid[r][c] -= (baseGrid[r][c] - zone.temp) * factor * 0.9;
          }
        }
      }
    }

    // Add sensor noise (flicker)
    const finalGrid = baseGrid.map(row =>
      row.map(t => parseFloat((t + (Math.random() - 0.5) * 0.35).toFixed(1)))
    );

    return { grid: finalGrid, wet: scene.isWet };
  }
}

const monitorSimulator = new LiveCameraSimulator(48);

// Feature terms definitions for tooltips
const FEATURE_DESCRIPTIONS = {
  temperatureDelta: 'Temperature difference between the warm scrap background and the coldest point in the largest cluster (ASTM E1934).',
  coldClusterRatio: 'Size of the single largest contiguous cold cluster relative to the Region of Interest (ROI).',
  clusterCompactness: 'Shape circularity of the largest cluster (4π·Area/Perimeter²). Moisture puddle shapes are roundish; reflection artifacts are thin linear strips.',
  bimodalityScore: 'Statistical index (0-100%) indicating how clearly the image splits into two distinct temperature groups (cold vs warm).',
  clusterMorphology: 'Centroid location and area footprint of detected cold anomalies.',
  textureScore: 'Measures edge blurriness. Moisture has gradual diffuse boundaries due to evaporation, while metal scrap has sharp borders.',
  multiScaleConsensus: 'Cross-checks anomaly consistency across zoom levels (fine vs coarse resolutions).',
  gradientMagnitude: 'Intensity of temperature changes between adjacent pixels, helping distinguish noise from genuine blobs.',
  environmentalContext: 'Compensation based on live weather data (humidity, ambient temp, rain) to adjust detection bounds.',
  distributionShape: 'Measure of temperature asymmetry (skewness), highlighting localized cold spots.'
};

function renderFeatureContributions(container, contributions, gateMsg = null) {
  if (!contributions) return;
  const colors = ['var(--accent)', 'var(--blue)', 'var(--green)', 'var(--yellow)', 'var(--red)', 'var(--purple)', '#EC4899', '#06B6D4', '#84CC16'];
  let i = 0;
  
  // Gate rejection notice at top
  const gateHtml = gateMsg
    ? `<div style="margin-bottom:8px;padding:5px 8px;background:rgba(16,185,129,0.08);border-radius:4px;border-left:2px solid var(--green);color:var(--green);font-family:'JetBrains Mono',monospace;font-size:9px">🛡 ${gateMsg.replace('GATE: ','')}</div>`
    : '';
  
  const entries = Object.entries(contributions);
  const hasNonZero = entries.some(([, d]) => d.normalized > 0.02);

  const barsHtml = entries
    .filter(([, d]) => d.normalized > 0.01)  // Filter out invisible bars
    .map(([key, data]) => {
      const color = colors[i++ % colors.length];
      const desc = FEATURE_DESCRIPTIONS[key] || 'Feature extracted from thermal image analysis.';
      const displayName = key.replace(/([A-Z])/g, ' $1').replace(/^./, str => str.toUpperCase());
      return `
        <div class="feature-bar" title="${desc}">
          <span class="feature-bar-label" style="text-decoration: underline dotted var(--muted); cursor: help;">${displayName}</span>
          <div class="feature-bar-track">
            <div class="feature-bar-fill" style="width:${Math.min(100, data.normalized * 100)}%;background:${color}"></div>
          </div>
          <span class="feature-bar-value" style="color:${color}">${(data.normalized * 100).toFixed(0)}%</span>
        </div>
      `;
    }).join('');

  if (!hasNonZero && !gateMsg) {
    container.innerHTML = `<div style="font-family:'JetBrains Mono',monospace;font-size:10px;color:var(--muted);padding:8px 0">Run a scan to see feature contributions</div>`;
    return;
  }

  container.innerHTML = gateHtml + (barsHtml || `<div style="font-family:'JetBrains Mono',monospace;font-size:10px;color:var(--muted);padding:4px 0">All features below threshold — vessel likely empty or uniform</div>`);
}

function renderImageAnalysis() {
  // Reset or configure upload page elements if needed
}
let weather = null;
let currentPage = 'dashboard';
let scanCount = 0;
let selectedMonth = 'Apr';
let filterStatus = 'ALL';
let filterSeverity = 'ALL';
let config = {
  pixelThreshold: 21000, nightBoost: 0, ambientOffset: 0,
  ambientSensor: false, humiditySensor: false, rainSensor: false,
  feedbackLoop: true, severityGrading: true,
};

// ─── TOAST SYSTEM ──────────────────────────────────────────────
function showToast(message, type = 'info', duration = 4000) {
  const container = document.getElementById('toast-container');
  if (!container) return;
  const toast = document.createElement('div');
  toast.className = `toast toast-${type}`;
  const icons = { success: '&#10003;', danger: '&#9888;', warning: '&#9670;', info: '&#8505;' };
  toast.innerHTML = `<span class="toast-icon">${icons[type] || icons.info}</span><span class="toast-msg">${message}</span>`;
  container.appendChild(toast);
  requestAnimationFrame(() => requestAnimationFrame(() => toast.classList.add('show')));
  setTimeout(() => {
    toast.classList.remove('show');
    setTimeout(() => toast.remove(), 350);
  }, duration);
}

// ─── LIVE CLOCK ───────────────────────────────────────────────
function startClock() {
  const el = document.getElementById('topbar-clock');
  if (!el) return;
  function tick() {
    const now = new Date();
    el.textContent = now.toLocaleTimeString('en-IN', {
      timeZone: 'Asia/Kolkata', hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit'
    }) + ' IST';
  }
  tick();
  setInterval(tick, 1000);
}

// ─── CSV EXPORT ───────────────────────────────────────────────
window.exportCSV = function() {
  const rows = [['ID','Timestamp','Shift','Location','Severity','Status','Confidence %','Pixels']];
  alertEngine.alerts.forEach(a => {
    rows.push([
      a.id,
      new Date(a.ts).toISOString(),
      a.shift + '-Shift',
      '"' + a.loc + '"',
      a.severity,
      a.status,
      a.confidence ? (a.confidence * 100).toFixed(1) : '-',
      a.pixels || 0,
    ]);
  });
  const csv = rows.map(r => r.join(',')).join('\n');
  const blob = new Blob([csv], { type: 'text/csv' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url; link.download = `ferrumeye_alerts_${new Date().toISOString().slice(0,10)}.csv`;
  link.click();
  URL.revokeObjectURL(url);
  showToast('Alert history exported as CSV', 'success');
};

// ─── DRAG-DROP HANDLERS ─────────────────────────────────────────
window.handleDragOver = function(e) {
  e.preventDefault();
  document.getElementById('upload-zone')?.classList.add('dragover');
};
window.handleDragLeave = function() {
  document.getElementById('upload-zone')?.classList.remove('dragover');
};
window.handleDrop = function(e) {
  e.preventDefault();
  document.getElementById('upload-zone')?.classList.remove('dragover');
  const files = e.dataTransfer?.files;
  if (files && files.length > 0) {
    // Accept both images and CSV files
    const validFiles = Array.from(files).filter(f => 
      f.type.startsWith('image/') || f.name.endsWith('.csv')
    );
    if (validFiles.length > 0) {
      const fakeInput = { files: validFiles };
      window.analyzeUploadedImage(fakeInput);
    }
  }
};

if (alertEngine.alerts.length === 0) {
  const samples = generateAlerts(80);
  samples.forEach(a => alertEngine.alerts.push(a));
  alertEngine.saveAlerts();
}

// Navigation
window.navigateTo = function(page) {
  if (currentPage === 'monitor' && page !== 'monitor') {
    stopLiveFeed();
  }
  currentPage = page;
  document.querySelectorAll('.nav-item').forEach(n => n.classList.toggle('active', n.dataset.page === page));
  document.querySelectorAll('.page').forEach(p => p.classList.toggle('active', p.id === 'page-' + page));
  document.getElementById('topbar-title').textContent = document.querySelector(`.nav-item[data-page="${page}"]`)?.querySelector('.nav-label')?.textContent || page;
  renderPage(page);
};

async function init() {
  // Load persisted config
  try {
    const saved = localStorage.getItem('ferrumeye_config');
    if (saved) Object.assign(config, JSON.parse(saved));
  } catch(e) {}

  startClock();
  weather = await fetchWeather();
  updateTopbar();
  renderPage('dashboard');
  setInterval(async () => { weather = await fetchWeather(); updateWeatherWidget(); }, 600000);
}

function updateTopbar() {
  const stats = alertEngine.getStats();
  document.getElementById('stat-pending').textContent = stats.pending;
  document.getElementById('stat-total').textContent = GRAND_TOTAL.toLocaleString();
  const fb = document.getElementById('stat-feedback');
  if (fb) fb.textContent = config.feedbackLoop ? 'ON' : 'OFF';
}

function renderPage(page) {
  updateTopbar();
  if (page === 'dashboard') renderDashboard();
  else if (page === 'monitor') renderMonitor();
  else if (page === 'history') renderHistory();
  else if (page === 'analytics') renderAnalytics();
  else if (page === 'mlmodel') { renderMLModel(); renderSettings(); }

  else if (page === 'analysis') renderImageAnalysis();
}

// ═══ DASHBOARD ═══
function renderDashboard() {
  const stats = alertEngine.getStats();
  const dist = getShiftDistribution();
  document.getElementById('kpi-total').textContent = GRAND_TOTAL.toLocaleString();
  document.getElementById('kpi-accuracy').textContent = (stats.accuracy || 80) + '%';
  document.getElementById('kpi-false').textContent = '~' + Math.round(GRAND_TOTAL * 0.2).toLocaleString();
  document.getElementById('kpi-night').textContent = dist.C + '%';

  renderMonthlyChart('chart-monthly');

  // Shift bars
  const shifts = [
    { name: 'C — Night (22:00–06:00)', pct: dist.C, color: 'var(--accent)' },
    { name: 'A — Morning (06:00–14:00)', pct: dist.A, color: 'var(--blue)' },
    { name: 'B — Evening (14:00–22:00)', pct: dist.B, color: 'var(--green)' },
  ];
  const shiftEl = document.getElementById('shift-distribution');
  if (shiftEl) {
    shiftEl.innerHTML = shifts.map(s => `
      <div style="margin-bottom:8px">
        <div style="display:flex;justify-content:space-between;font-family:'JetBrains Mono',monospace;font-size:10px;margin-bottom:4px">
          <span>${s.name}</span><span style="color:${s.color};font-weight:700">${s.pct}%</span>
        </div>
        <div class="shift-bar-track"><div class="shift-bar-fill" style="width:${s.pct}%;background:${s.color}"></div></div>
      </div>
    `).join('');
  }

  // Hourly chart
  renderHourlyChart('chart-hourly', selectedMonth);
  const monthBtns = document.getElementById('month-buttons');
  if (monthBtns) {
    monthBtns.innerHTML = MONTHS.map(m =>
      `<button class="btn btn-sm ${m === selectedMonth ? 'btn-primary' : 'btn-ghost'}" onclick="window.selectMonth('${m}')">${m}</button>`
    ).join('');
  }

  // Recent alerts
  renderAlertRows('recent-alerts', alertEngine.alerts.slice(0, 6));

  updateWeatherWidget();
}

window.selectMonth = function(m) {
  selectedMonth = m;
  renderHourlyChart('chart-hourly', m);
  const monthBtns = document.getElementById('month-buttons');
  if (monthBtns) {
    monthBtns.querySelectorAll('button').forEach(b => {
      b.className = 'btn btn-sm ' + (b.textContent === m ? 'btn-primary' : 'btn-ghost');
    });
  }
};

function updateWeatherWidget() {
  const el = document.getElementById('weather-widget');
  if (!el || !weather) return;
  const risk = getEnvironmentalRisk(weather);
  el.innerHTML = `
    <div class="weather-metric"><div class="weather-metric-icon">${getWeatherIcon(weather.description)}</div><div class="weather-metric-value">${weather.temperature}°C</div><div class="weather-metric-label">Ambient</div></div>
    <div class="weather-metric"><div class="weather-metric-icon">💧</div><div class="weather-metric-value">${weather.humidity}%</div><div class="weather-metric-label">Humidity</div></div>
    <div class="weather-metric"><div class="weather-metric-icon">🌬️</div><div class="weather-metric-value">${weather.windSpeed} m/s</div><div class="weather-metric-label">Wind</div></div>
    <div class="weather-metric"><div class="weather-metric-icon">${weather.isRaining ? '🌧️' : '☀️'}</div><div class="weather-metric-value">${weather.isRaining ? 'YES' : 'NO'}</div><div class="weather-metric-label">Rain</div></div>
    <div class="weather-metric"><div class="weather-metric-icon">⚠️</div><div class="weather-metric-value" style="color:${risk > 0.5 ? 'var(--red)' : risk > 0.3 ? 'var(--yellow)' : 'var(--green)'}">${(risk * 100).toFixed(0)}%</div><div class="weather-metric-label">False+ Risk</div></div>
    <div class="weather-metric"><div class="weather-metric-icon">🌡️</div><div class="weather-metric-value">${weather.dewPoint}°C</div><div class="weather-metric-label">Dew Point</div></div>
  `;
}

// ═══ IR MONITOR ═══
let liveFeedInterval = null;
let currentLiveGrid = null;
let lastScanOverlayData = null;
let scanProgressTimer = null;
let scanInProgress = false;

function renderMonitor() {
  updateWeatherWidget();
  const canvas = document.getElementById('thermal-canvas');
  if (canvas) {
    startLiveFeed();
  }
}

function startLiveFeed() {
  if (liveFeedInterval) return;
  monitorSimulator.changeScene();
  // Run at 15 FPS
  liveFeedInterval = setInterval(tickLiveFeed, 66);
}

function stopLiveFeed() {
  if (liveFeedInterval) {
    clearInterval(liveFeedInterval);
    liveFeedInterval = null;
  }
  if (autoScanTimer) {
    window.toggleAutoScan();
  }
}

function tickLiveFeed() {
  const amb = weather ? weather.temperature : 25;
  const { grid } = monitorSimulator.generateFrame(amb);
  currentLiveGrid = grid;
  
  const canvas = document.getElementById('thermal-canvas');
  if (canvas) {
    drawLiveFeed(canvas, grid, lastScanOverlayData);
  }
}

function drawLiveFeed(canvas, grid, overlayData = null) {
  const GS = grid.length;
  const ctx = canvas.getContext('2d');
  const displaySize = 320;

  // Set physical dimensions of canvas to match display size
  canvas.width = displaySize;
  canvas.height = displaySize;

  // 1. Create a tiny offscreen canvas for colormap interpolation
  const offscreen = document.createElement('canvas');
  offscreen.width = GS;
  offscreen.height = GS;
  const octx = offscreen.getContext('2d');
  const imgData = octx.createImageData(GS, GS);

  const flat = grid.flat();
  const minT = Math.min(...flat);
  const maxT = Math.max(...flat);

  for (let r = 0; r < GS; r++) {
    for (let c = 0; c < GS; c++) {
      const colorStr = thermal.getHeatColor(grid[r][c], minT, maxT);
      const rgb = colorStr.match(/\d+/g);
      if (rgb) {
        const idx = (r * GS + c) * 4;
        imgData.data[idx] = parseInt(rgb[0]);
        imgData.data[idx+1] = parseInt(rgb[1]);
        imgData.data[idx+2] = parseInt(rgb[2]);
        imgData.data[idx+3] = 255;
      }
    }
  }
  octx.putImageData(imgData, 0, 0);

  // 2. Draw stretched and smoothed to main canvas (high-res lookup)
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(offscreen, 0, 0, displaySize, displaySize);

  // 3. Draw white dashed ROI box (20% to 86% of width)
  const leftX = displaySize * 0.20;
  const rightX = displaySize * 0.86;
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.4)';
  ctx.lineWidth = 1.5;
  ctx.setLineDash([4, 4]);
  ctx.strokeRect(leftX, 0, rightX - leftX, displaySize);
  ctx.setLineDash([]);

  // 4. Draw overlays if scan results exist
  if (overlayData) {
    const { coldMask, clusters, result } = overlayData;
    const cellW = displaySize / GS;
    const cellH = displaySize / GS;

    // A. Smooth wet zone overlay — only draw if result detected moisture
    if (result.detected) {
      const maskCanvas = document.createElement('canvas');
      maskCanvas.width = displaySize;
      maskCanvas.height = displaySize;
      const mctx = maskCanvas.getContext('2d');
      
      mctx.fillStyle = 'rgba(0, 255, 160, 0.45)';
      for (let r = 0; r < GS; r++) {
        for (let c = 0; c < GS; c++) {
          if (coldMask[r][c]) {
            mctx.fillRect(c * cellW, r * cellH, cellW, cellH);
          }
        }
      }

      ctx.save();
      ctx.filter = 'blur(4px)';
      ctx.drawImage(maskCanvas, 0, 0);
      ctx.restore();
    }

    // B. Draw cluster badge labels — no circle, just a filled tag (size >= 20)
    if (clusters?.clusters && result.detected) {
      clusters.clusters.filter(cl => cl.size >= 20).slice(0, 3).forEach((cl, idx) => {
        const cx = (cl.centroidC + 0.5) * cellW;
        const cy = (cl.centroidR + 0.5) * cellH;
        const label = `W${idx+1}`;
        const fontSize = 14;
        ctx.font = `bold ${fontSize}px JetBrains Mono, monospace`;
        const tw = ctx.measureText(label).width;
        const padX = 6, padY = 3;
        const bx = cx - tw/2 - padX;
        const by = cy - fontSize/2 - padY;
        const bw = tw + padX*2;
        const bh = fontSize + padY*2;
        // Badge background
        ctx.fillStyle = 'rgba(0, 0, 0, 0.7)';
        ctx.beginPath();
        ctx.roundRect(bx, by, bw, bh, 4);
        ctx.fill();
        // Badge border
        ctx.strokeStyle = 'rgba(0, 255, 128, 0.9)';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.roundRect(bx, by, bw, bh, 4);
        ctx.stroke();
        // Label text
        ctx.fillStyle = '#00FF80';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(label, cx, cy);
      });
    }

    // C. Draw clean status box inside the live feed
    if (result.detected) {
      ctx.fillStyle = 'rgba(239, 68, 68, 0.85)';
      ctx.fillRect(8, 8, 115, 20);
      ctx.fillStyle = '#fff';
      ctx.font = 'bold 8px JetBrains Mono, monospace';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText('⚠ MOISTURE DETECTED', 12, 18);
    } else {
      ctx.fillStyle = 'rgba(16, 185, 129, 0.85)';
      ctx.fillRect(8, 8, 55, 20);
      ctx.fillStyle = '#fff';
      ctx.font = 'bold 8px JetBrains Mono, monospace';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText('✓ CLEAR', 12, 18);
    }
  }
}

let autoScanTimer = null;
window.toggleAutoScan = function() {
  const btn = document.getElementById('btn-autoscan');
  if (autoScanTimer) {
    clearInterval(autoScanTimer);
    autoScanTimer = null;
    if (btn) { btn.textContent = '▶ AUTO'; btn.classList.remove('btn-primary'); btn.classList.add('btn-ghost'); }
    showToast('Auto-scan stopped', 'info', 2000);
  } else {
    autoScanTimer = setInterval(() => window.triggerScan(), 4000);
    if (btn) { btn.textContent = '■ STOP'; btn.classList.remove('btn-ghost'); btn.classList.add('btn-primary'); }
    showToast('Auto-scan started (4s interval)', 'success', 2000);
    window.triggerScan();
  }
};

window.triggerScan = async function() {
  const resultsEl = document.getElementById('scan-results');
  
  if (scanInProgress) return; // avoid overlapping scans
  scanInProgress = true;

  // Clear previous overlay during a new scan
  lastScanOverlayData = null;

  const doScanAnalysis = async () => {
    if (!currentLiveGrid) { scanInProgress = false; return; }
    
    // Extract features and run ML engine on current live grid frame
    const gridSnapshot = currentLiveGrid.map(r => [...r]);
    const features = thermal.extractFeatures(gridSnapshot);
    const result = await mlEngine.classify(features, weather);
    scanCount++;

    // Prepare overlay data to draw on top of live feed
    // Only include cold mask if we actually detected something significant
    const coldMask = thermal.getColdMask(gridSnapshot);
    lastScanOverlayData = {
      coldMask,
      clusters: features.clusters,
      result
    };

    // Update FPS indicator on top right of monitor card
    const fpsEl = document.getElementById('monitor-fps');
    if (fpsEl) fpsEl.textContent = `Scan #${scanCount} · ${result.inferenceTimeMs?.toFixed(0) ?? '?'}ms`;

    // Display compact scan metrics under feed
    if (resultsEl) {
      const det = result.detected;
      const moistPct = result.moisturePercentage ?? 0;
      const bimod = features.bimodalityScore ?? 0;
      const dT = features.largestDeltaT ?? 0;
      resultsEl.innerHTML = `
        <div class="scan-metric" data-tooltip="Average Temperature"><div class="scan-metric-label">Tavg</div><div class="scan-metric-value" style="color:var(--blue)">${features.tavg}°C</div></div>
        <div class="scan-metric" data-tooltip="Grid Moisture Index"><div class="scan-metric-label">Moisture</div><div class="scan-metric-value" style="color:${moistPct > 15 ? 'var(--red)' : moistPct > 5 ? 'var(--yellow)' : 'var(--green)'}">${moistPct}%</div></div>
        <div class="scan-metric" data-tooltip="ΔT Cold→Warm"><div class="scan-metric-label">ΔT</div><div class="scan-metric-value" style="color:${dT > 2 ? 'var(--red)' : dT > 1 ? 'var(--yellow)' : 'var(--green)'}">${dT.toFixed(1)}°</div></div>
        <div class="detection-badge ${det ? 'wet' : 'clear'}" data-tooltip="ML Inference Result"><div style="font-size:13px;font-weight:700">${det ? '⚠ MOISTURE' : '✓ CLEAR'}</div><div style="font-size:9px;margin-top:2px;font-family:'JetBrains Mono',monospace">${(result.confidence * 100).toFixed(1)}% · ${result.severity}</div>${result.rejectionGate ? `<div style="font-size:8px;margin-top:2px;color:rgba(255,255,255,0.5)">${result.rejectionGate.split('—')[0]}</div>` : ''}</div>
      `;
    }

    // Render feature contributions on sidebar — always show, even for dry/gate-rejected
    const featEl = document.getElementById('feature-contributions');
    if (featEl && result.featureContributions) {
      renderFeatureContributions(featEl, result.featureContributions, result.rejectionGate);
    }

    if (result.detected && !autoScanTimer) {
      alertEngine.createAlert(result, features, weather);
      showToast('⚠ MOISTURE DETECTED — ' + (result.confidence * 100).toFixed(1) + '%', 'danger');
    }
    scanInProgress = false;  // Allow next scan
  };

  if (autoScanTimer) {
    await doScanAnalysis();
  } else {
    setTimeout(doScanAnalysis, 1200);
  }
};

// ═══ ALERT HISTORY ═══
function renderHistory() {
  const filtered = alertEngine.getFiltered({ status: filterStatus, severity: filterSeverity });
  renderAlertRows('history-alerts', filtered);
  document.getElementById('history-count').textContent = filtered.length + ' records';

  const stats = alertEngine.getStats();
  const fbBanner = document.getElementById('feedback-banner');
  if (fbBanner) {
    if (config.feedbackLoop) {
      fbBanner.className = 'banner banner-success';
      fbBanner.innerHTML = `<strong style="color:var(--green)">● Feedback Loop Active</strong> — ${stats.reviewed} responses · ${stats.confirmed} confirmed · ${stats.falseAlarms} false alarms`;
    } else {
      fbBanner.className = 'banner banner-warning';
      fbBanner.innerHTML = `<strong style="color:var(--yellow)">⚠ Feedback Loop Disabled</strong> — Enable in Settings to persist operator confirmations and auto-tune thresholds.`;
    }
  }
}

window.setFilter = function(type, value) {
  if (type === 'status') filterStatus = value;
  else filterSeverity = value;
  renderHistory();
  // Update button styles
  document.querySelectorAll(`[data-filter-type="${type}"]`).forEach(b => {
    b.className = 'btn btn-sm ' + (b.dataset.filterValue === value ? 'btn-primary' : 'btn-ghost');
  });
};

window.alertFeedback = function(id, status) {
  // Prevent acting on already-resolved alerts
  const alertObj = alertEngine.alerts.find(a => a.id === id);
  if (!alertObj || alertObj.status !== 'PENDING') return;

  alertEngine.updateStatus(id, status);
  if (alertObj) {
    mlEngine.recordFeedback(
      { detected: alertObj.detected, confidence: alertObj.confidence,
        featureVector: alertObj.featureContributions || {},
        featureContributions: alertObj.featureContributions || {} },
      status === 'CONFIRMED'
    );
  }
  // Refresh whatever panel is visible
  renderHistory();
  if (currentPage === 'dashboard') {
    renderAlertRows('recent-alerts', alertEngine.alerts.slice(0, 6));
  }
  updateTopbar();
};

function renderAlertRows(containerId, alerts) {
  const el = document.getElementById(containerId);
  if (!el) return;
  el.innerHTML = alerts.map(a => {
    const dt = new Date(a.ts);
    const sevColor = AlertEngine.getSeverityColor(a.severity);
    const stColor = AlertEngine.getStatusColor(a.status);
    return `<div class="alert-row ${a.status === 'PENDING' ? 'pending' : ''}">
      <div><span style="color:var(--text)">${dt.toLocaleDateString('en-GB',{day:'2-digit',month:'short'})}</span><br><span style="color:var(--muted);font-size:9px">${dt.toLocaleTimeString('en-GB',{hour:'2-digit',minute:'2-digit'})}</span></div>
      <div style="color:var(--muted)">${a.shift}-Shift</div>
      <div style="color:var(--text);font-size:9px">${a.loc}</div>
      <div style="color:${(a.pixels||0)>75000?'var(--red)':(a.pixels||0)>42000?'var(--yellow)':'var(--green)'}">${(a.pixels||0).toLocaleString()} <span style="color:var(--muted)">px</span></div>
      <div class="severity-badge" style="background:${sevColor}20;color:${sevColor}">${a.severity}</div>
      <div class="status-badge" style="background:${stColor}15;color:${stColor}">${a.status === 'FALSE_ALARM' ? 'FALSE' : a.status}</div>
      <div style="font-size:9px;color:var(--blue)">${a.confidence ? (a.confidence*100).toFixed(0)+'%' : '-'}</div>
      <div style="display:flex;gap:4px">${a.status === 'PENDING' ? `<button class="btn btn-sm btn-success" onclick="window.alertFeedback('${a.id}','CONFIRMED')">✓ WET</button><button class="btn btn-sm btn-ghost" onclick="window.alertFeedback('${a.id}','FALSE_ALARM')">✗ DRY</button>` : ''}</div>
    </div>`;
  }).join('');
}

// ═══ ANALYTICS ═══
function renderAnalytics() {
  renderIntensityHeatmap('intensity-heatmap');
  renderNightVsDayChart('chart-nightday');

  const anomEl = document.getElementById('anomaly-list');
  if (anomEl) {
    anomEl.innerHTML = ANOMALIES.map(a => `
      <div class="anomaly-item">
        <div class="anomaly-header"><span class="anomaly-period">${a.period}</span><span class="anomaly-count" style="color:${a.severity === 'CRITICAL' ? 'var(--red)' : 'var(--yellow)'}">${a.count.toLocaleString()} alerts</span></div>
        <div class="anomaly-note">${a.note}</div>
      </div>
    `).join('');
  }
}

// ═══ ML MODEL ═══
function renderMLModel() {
  const info = mlEngine.getModelInfo();
  const el = document.getElementById('model-details');
  if (el) {
    el.innerHTML = `
      <div class="model-info-item"><span class="label">Model Name</span><span class="value" style="color:var(--accent)">${info.name}</span></div>
      <div class="model-info-item"><span class="label">Version</span><span class="value">${info.version}</span></div>
      <div class="model-info-item"><span class="label">Type</span><span class="value">${info.type}</span></div>
      <div class="model-info-item"><span class="label">Features</span><span class="value">${info.features}</span></div>
      <div class="model-info-item"><span class="label">Maturity</span><span class="value" style="color:${info.maturityLevel==='OPTIMIZED'?'var(--green)':info.maturityLevel==='OPERATIONAL'?'var(--blue)':'var(--yellow)'}">${info.maturityLevel}</span></div>
      <div class="model-info-item"><span class="label">Feedback Samples</span><span class="value">${info.feedbackSamples} / ${info.targetSamples}</span></div>
    `;
  }

  // Maturity bar
  const matEl = document.getElementById('maturity-bar');
  if (matEl) {
    const stages = ['CALIBRATING','LEARNING','OPERATIONAL','OPTIMIZED'];
    const idx = stages.indexOf(info.maturityLevel);
    matEl.innerHTML = stages.map((s, i) =>
      `<div class="maturity-stage ${i <= idx ? 'reached' : ''}" title="${s}"></div>`
    ).join('');
  }

  // Progress
  const progEl = document.getElementById('training-progress');
  if (progEl) {
    const pct = Math.min(100, (info.feedbackSamples / info.targetSamples) * 100);
    progEl.innerHTML = `<div class="progress-bar"><div class="progress-fill" style="width:${pct}%"></div></div><div style="display:flex;justify-content:space-between;font-family:'JetBrains Mono',monospace;font-size:9px;color:var(--muted);margin-top:4px"><span>${info.feedbackSamples} samples</span><span>${info.targetSamples} target</span></div>`;
  }

  // Feature importance chart
  if (info.featureImportance) renderFeatureImportanceChart('chart-features', info.featureImportance);

  // Performance metrics
  const perfEl = document.getElementById('performance-metrics');
  if (perfEl && info.performance) {
    const p = info.performance;
    perfEl.innerHTML = `
      <div class="model-info-item"><span class="label">Accuracy</span><span class="value" style="color:var(--green)">${p.accuracy}%</span></div>
      <div class="model-info-item"><span class="label">Precision</span><span class="value" style="color:var(--blue)">${p.precision}%</span></div>
      <div class="model-info-item"><span class="label">Recall</span><span class="value" style="color:var(--yellow)">${p.recall}%</span></div>
      <div class="model-info-item"><span class="label">F1 Score</span><span class="value" style="color:var(--accent)">${p.f1Score}%</span></div>
    `;
    renderConfusionMatrix('chart-confusion', p);
  } else if (perfEl) {
    perfEl.innerHTML = '<div style="color:var(--muted);font-family:\'JetBrains Mono\',monospace;font-size:10px;text-align:center;padding:20px">Insufficient feedback data. Provide operator feedback on alerts to build performance metrics.</div>';
  }
}

// Batch results storage for CSV export
let batchResults = [];

// ─── FIXED VESSEL ROI ─────────────────────────────────────────────────────
// Matches operator-marked boundaries (white lines in images):
// Left ~20%: exclude gantry/equipment on left edge
// Right ~95%: include most of right side (vessel extends further right)
// Top/Bottom: full height — no rim cropping needed
const VESSEL_ROI = { left: 0.20, right: 0.86, top: 0.00, bottom: 1.00 };

// ─── PROCESS ONE IMAGE INTO A GRID ───────────────────────────────────────
function imageToGrid(imgEl, gridSize = 48) {
  const canvas = document.createElement('canvas');
  canvas.width = gridSize; canvas.height = gridSize;
  const ctx = canvas.getContext('2d');

  // Draw only the central vessel ROI portion onto the full canvas
  const iw = imgEl.naturalWidth, ih = imgEl.naturalHeight;
  const sx = Math.round(iw * VESSEL_ROI.left);
  const sy = Math.round(ih * VESSEL_ROI.top);
  const sw = Math.round(iw * (VESSEL_ROI.right - VESSEL_ROI.left));
  const sh = Math.round(ih * (VESSEL_ROI.bottom - VESSEL_ROI.top));

  ctx.drawImage(imgEl, sx, sy, sw, sh, 0, 0, gridSize, gridSize);
  const imageData = ctx.getImageData(0, 0, gridSize, gridSize);

  const grid = [];
  for (let r = 0; r < gridSize; r++) {
    const row = [];
    for (let c = 0; c < gridSize; c++) {
      const idx = (r * gridSize + c) * 4;
      row.push(thermal.decodeIRColor(
        imageData.data[idx], imageData.data[idx+1], imageData.data[idx+2]
      ));
    }
    grid.push(row);
  }
  return grid;
}

// ─── DRAW OVERLAY ON CANVAS ──────────────────────────────────────────────
function drawOverlay(oc, coldMask, clusters, result) {
  const octx = oc.getContext('2d');
  const GS = coldMask.length;
  const cellW = oc.width / GS, cellH = oc.height / GS;

  // Smooth wet zone overlay — only render if moisture was detected
  if (result.detected) {
    const tmpCanvas = document.createElement('canvas');
    tmpCanvas.width = oc.width;
    tmpCanvas.height = oc.height;
    const tmpCtx = tmpCanvas.getContext('2d');
    tmpCtx.fillStyle = 'rgba(0,255,160,0.55)';
    for (let r = 0; r < GS; r++)
      for (let c = 0; c < GS; c++)
        if (coldMask[r][c]) tmpCtx.fillRect(c*cellW, r*cellH, cellW, cellH);

    // Draw blurred overlay for smooth contour-like effect
    octx.save();
    octx.filter = 'blur(3px)';
    octx.drawImage(tmpCanvas, 0, 0);
    octx.restore();
  }

  // Cluster badge labels — no circle, just a filled tag (size >= 20)
  if (clusters?.clusters && result.detected) {
    clusters.clusters.filter(cl => cl.size >= 20).slice(0, 5).forEach((cl, idx) => {
      const cx = (cl.centroidC + 0.5) * cellW;
      const cy = (cl.centroidR + 0.5) * cellH;
      const label = `W${idx+1}`;
      const fontSize = Math.max(14, Math.round(cellW * 0.9));
      octx.font = `bold ${fontSize}px JetBrains Mono, monospace`;
      const tw = octx.measureText(label).width;
      const padX = 7, padY = 4;
      const bx = cx - tw/2 - padX;
      const by = cy - fontSize/2 - padY;
      const bw = tw + padX*2;
      const bh = fontSize + padY*2;
      // Badge background
      octx.fillStyle = 'rgba(0, 0, 0, 0.72)';
      octx.beginPath();
      octx.roundRect(bx, by, bw, bh, 4);
      octx.fill();
      // Badge border
      octx.strokeStyle = 'rgba(0, 255, 128, 0.9)';
      octx.lineWidth = 1.5;
      octx.beginPath();
      octx.roundRect(bx, by, bw, bh, 4);
      octx.stroke();
      // Label text
      octx.fillStyle = '#00FF80';
      octx.textAlign = 'center';
      octx.textBaseline = 'middle';
      octx.fillText(label, cx, cy);
    });
  }

  // ROI border outline — show the vessel window
  const iw = oc.width, ih = oc.height;
  octx.strokeStyle = 'rgba(255,255,255,0.35)';
  octx.lineWidth = 2;
  octx.setLineDash([6,4]);
  octx.strokeRect(2, 2, iw-4, ih-4);
  octx.setLineDash([]);

  if (result.detected) {
    octx.strokeStyle = 'rgba(0,255,128,0.8)';
    octx.lineWidth = 3;
    octx.strokeRect(2, 2, iw-4, ih-4);
    octx.fillStyle = 'rgba(0,0,0,0.55)';
    octx.fillRect(4, 4, 130, 22);
    octx.fillStyle = 'rgba(0,255,128,1)';
    octx.font = `bold ${Math.max(11, cellW*0.6)}px JetBrains Mono,monospace`;
    octx.textAlign = 'left'; octx.textBaseline = 'top';
    octx.fillText('⚠ WET ZONE', 8, 7);
  }
}

// ─── ANALYSE A SINGLE FILE (returns Promise with result) ─────────────────
// Supports both image files (JPG/PNG → IR decode) and CSV files (direct temp grid)
function analyseFile(file) {
  return new Promise((resolve) => {
    const reader = new FileReader();

    if (file.name.endsWith('.csv')) {
      // CSV file: parse directly as temperature grid
      reader.onload = async (e) => {
        const csvText = e.target.result;
        const grid = thermal.parseCSVGrid(csvText);
        if (!grid || grid.length === 0) {
          showToast('CSV parse failed — check format (rows of comma-separated temperatures)', 'danger');
          resolve(null);
          return;
        }
        const features = thermal.extractFeatures(grid);
        const result = await mlEngine.classify(features, weather);
        const coldMask = thermal.getColdMask(grid);
        // No image preview for CSV — generate a synthetic heatmap
        const heatmapUrl = generateHeatmapDataUrl(grid);
        resolve({ file, img: null, grid, features, result, coldMask, dataUrl: heatmapUrl, isCSV: true });
      };
      reader.readAsText(file);
    } else {
      // Image file: decode IR colormap to pseudo-temperature
      reader.onload = (e) => {
        const img = new Image();
        img.onload = async () => {
          const grid = imageToGrid(img, thermal.gridSize);
          const features = thermal.extractFeatures(grid);
          const result = await mlEngine.classify(features, weather);
          const coldMask = thermal.getColdMask(grid);
          resolve({ file, img, grid, features, result, coldMask, dataUrl: e.target.result, isCSV: false });
        };
        img.src = e.target.result;
      };
      reader.readAsDataURL(file);
    }
  });
}

// Generate a small heatmap canvas data URL for CSV grid visualisation
function generateHeatmapDataUrl(grid) {
  const R = grid.length, C = grid[0].length;
  const scale = Math.max(1, Math.ceil(200 / Math.max(R, C)));
  const canvas = document.createElement('canvas');
  canvas.width = C * scale;
  canvas.height = R * scale;
  const ctx = canvas.getContext('2d');
  const flat = grid.flat();
  const minT = Math.min(...flat), maxT = Math.max(...flat);
  for (let r = 0; r < R; r++) {
    for (let c = 0; c < C; c++) {
      ctx.fillStyle = thermal.getHeatColor(grid[r][c], minT, maxT);
      ctx.fillRect(c * scale, r * scale, scale, scale);
    }
  }
  return canvas.toDataURL('image/png');
}

// ─── SINGLE IMAGE RESULT DISPLAY ─────────────────────────────────────────
function displaySingleResult({ img, grid, features, result, coldMask, dataUrl }) {
  const previewEl = document.getElementById('upload-preview');
  previewEl.innerHTML = '';
  const wrapper = document.createElement('div');
  wrapper.style.cssText = 'position:relative;display:inline-block;width:100%;';

  const imgEl = document.createElement('img');
  imgEl.src = dataUrl;
  imgEl.style.cssText = 'max-width:100%;border-radius:8px;border:1px solid var(--border);display:block;';
  wrapper.appendChild(imgEl);

  imgEl.onload = () => {
    // Draw ROI indicator lines on full image
    const oc = document.createElement('canvas');
    oc.width = imgEl.offsetWidth || imgEl.naturalWidth;
    oc.height = imgEl.offsetHeight || imgEl.naturalHeight;
    oc.style.cssText = 'position:absolute;top:0;left:0;border-radius:8px;pointer-events:none;';

    // Show ROI boundary on original image
    const octx = oc.getContext('2d');
    const roiX = oc.width * VESSEL_ROI.left;
    const roiY = oc.height * VESSEL_ROI.top;
    const roiW = oc.width * (VESSEL_ROI.right - VESSEL_ROI.left);
    const roiH = oc.height * (VESSEL_ROI.bottom - VESSEL_ROI.top);

    // Dim outside ROI
    octx.fillStyle = 'rgba(0,0,0,0.45)';
    octx.fillRect(0, 0, roiX, oc.height);
    octx.fillRect(roiX + roiW, 0, oc.width - roiX - roiW, oc.height);
    octx.fillRect(roiX, 0, roiW, roiY);
    octx.fillRect(roiX, roiY + roiH, roiW, oc.height - roiY - roiH);

    // Create an inner canvas for just the ROI overlay
    const innerCanvas = document.createElement('canvas');
    innerCanvas.width = Math.round(roiW);
    innerCanvas.height = Math.round(roiH);
    drawOverlay(innerCanvas, coldMask, features.clusters, result);

    octx.drawImage(innerCanvas, roiX, roiY);

    // ROI border
    octx.strokeStyle = 'rgba(255,255,255,0.6)';
    octx.lineWidth = 2;
    octx.strokeRect(roiX, roiY, roiW, roiH);

    wrapper.appendChild(oc);
  };

  previewEl.appendChild(wrapper);
  if (imgEl.complete) imgEl.onload();

  // Results panel
  const resEl = document.getElementById('analysis-results');
  const moistPct = result.moisturePercentage ?? 0;
  const gateNote = result.rejectionGate
    ? `<div style="margin-bottom:10px;padding:8px 12px;border-radius:6px;background:rgba(34,197,94,0.08);border:1px solid rgba(34,197,94,0.25);font-family:'JetBrains Mono',monospace;font-size:10px;color:var(--green)">🛡 Auto-rejected: ${result.rejectionGate}</div>`
    : '';
  // v4 feature values
  const bimod = features.bimodalityScore ?? features.otsu?.bimodality ?? 0;
  const compactness = features.largestCompactness ?? 0;
  const dT = features.largestDeltaT ?? features.otsuDeltaT ?? 0;

  resEl.innerHTML = `
    ${gateNote}
    <div class="kpi-grid" style="margin-bottom:16px">
      <div class="kpi" style="--kpi-color:${result.detected?'var(--red)':'var(--green)'}">
        <div class="kpi-label">Detection</div>
        <div class="kpi-value">${result.detected?'⚠ WET':'✓ DRY'}</div>
        <div class="kpi-sub">${result.severity} severity</div>
      </div>
      <div class="kpi" style="--kpi-color:${moistPct>15?'var(--red)':moistPct>6?'var(--yellow)':'var(--green)'}">
        <div class="kpi-label">Moisture Area</div>
        <div class="kpi-value">${moistPct}%</div>
        <div class="kpi-sub">of vessel interior</div>
      </div>
      <div class="kpi" style="--kpi-color:var(--blue)">
        <div class="kpi-label">Confidence</div>
        <div class="kpi-value">${(result.confidence*100).toFixed(1)}%</div>
        <div class="kpi-sub">ML score</div>
      </div>
      <div class="kpi" style="--kpi-color:${bimod>0.3?'var(--accent)':'var(--muted)'}">
        <div class="kpi-label">Bimodality</div>
        <div class="kpi-value">${(bimod*100).toFixed(0)}%</div>
        <div class="kpi-sub">${bimod>0.3?'bimodal (two populations)':'unimodal'}</div>
      </div>
    </div>
    <div class="card"><div class="card-header">Feature Analysis</div>
      <div class="grid-2">
        <div><div class="model-info-grid">
          <div class="model-info-item" title="Average temperature of the Region of Interest (vessel interior)"><span class="label" style="text-decoration: underline dotted var(--muted); cursor: help;">Tavg</span><span class="value" style="color:var(--blue)">${features.tavg}°C</span></div>
          <div class="model-info-item" title="Temperature range (Max - Min) across the frame"><span class="label" style="text-decoration: underline dotted var(--muted); cursor: help;">Temp Range</span><span class="value">${features.stats.range}°C</span></div>
          <div class="model-info-item" title="Temperature difference between warm background and cold clusters"><span class="label" style="text-decoration: underline dotted var(--muted); cursor: help;">ΔT (cold→warm)</span><span class="value" style="color:${dT>2?'var(--red)':dT>1?'var(--yellow)':'var(--green)'}">${dT.toFixed(1)}°C</span></div>
          <div class="model-info-item" title="Score indicating if there are two distinct temperature populations (e.g. wet scrap vs dry scrap)"><span class="label" style="text-decoration: underline dotted var(--muted); cursor: help;">Bimodality</span><span class="value" style="color:${bimod>0.3?'var(--accent)':'var(--muted)'}">${(bimod*100).toFixed(0)}%</span></div>
          <div class="model-info-item" title="Circular compactness of the largest cold cluster (4π·Area/Perimeter²). Circles are ~1.0; linear reflections are low"><span class="label" style="text-decoration: underline dotted var(--muted); cursor: help;">Compactness</span><span class="value" style="color:${compactness>0.3?'var(--green)':compactness>0.15?'var(--yellow)':'var(--red)'}">${compactness.toFixed(2)}</span></div>
          <div class="model-info-item" title="Area of the single largest cold cluster as a percentage of the ROI area"><span class="label" style="text-decoration: underline dotted var(--muted); cursor: help;">Largest Cluster</span><span class="value">${features.largestClusterPct ?? 0}% of ROI</span></div>
          <div class="model-info-item" title="Percentage area of the ROI covered by cold moisture zones"><span class="label" style="text-decoration: underline dotted var(--muted); cursor: help;">Moisture%</span><span class="value" style="color:${moistPct>6?'var(--red)':'var(--green)'}">${moistPct}%</span></div>
          <div class="model-info-item" title="Total count of significant cold clusters detected (size >= 10)"><span class="label" style="text-decoration: underline dotted var(--muted); cursor: help;">Clusters</span><span class="value">${features.clusterCount}</span></div>
          <div class="model-info-item" title="Ratio of cold zones that form linear bands along the vessel edges (indicative of reflections)"><span class="label" style="text-decoration: underline dotted var(--muted); cursor: help;">Band Ratio</span><span class="value">${((features.clusters?.perspectiveBandRatio??0)*100).toFixed(0)}%</span></div>
          <div class="model-info-item" title="Describes whether boundaries are diffuse (moisture evaporation) or sharp (scrap edges)"><span class="label" style="text-decoration: underline dotted var(--muted); cursor: help;">Texture</span><span class="value" style="color:${features.texture.textureType==='DIFFUSE'?'var(--yellow)':'var(--green)'}">${features.texture.textureType}</span></div>
          <div class="model-info-item" title="Standard deviation of temperatures, representing thermal variance"><span class="label" style="text-decoration: underline dotted var(--muted); cursor: help;">Std Dev</span><span class="value">${features.stats.stdDev}</span></div>
          <div class="model-info-item" title="Mean temperature gradient magnitude across pixels"><span class="label" style="text-decoration: underline dotted var(--muted); cursor: help;">Gradient</span><span class="value">${features.gradients.meanMagnitude}</span></div>
        </div></div>
        <div><div class="card-header">Feature Contributions</div><div class="feature-bar-container" id="analysis-features"></div></div>
      </div>
    </div>`;

  // Feature contributions — always show, pass gate reason for display
  const featEl = document.getElementById('analysis-features');
  if (featEl && result.featureContributions) {
    renderFeatureContributions(featEl, result.featureContributions, result.rejectionGate);
  }
}

// ─── BATCH RESULTS ROW ────────────────────────────────────────────────────
function renderBatchRow(idx, data, listEl) {
  if (!data) return; // skip failed CSV parses
  const { file, result, features, dataUrl } = data;
  const moistPct = result.moisturePercentage ?? 0;
  const det = result.detected;
  const dT = (features.largestDeltaT ?? 0).toFixed(1);
  const bimod = ((features.bimodalityScore ?? 0) * 100).toFixed(0);
  const sevColor = det ? (result.severity==='CRITICAL'?'var(--red)':result.severity==='HIGH'?'#f97316':'var(--yellow)') : 'var(--green)';
  const row = document.createElement('div');
  row.style.cssText = 'display:grid;grid-template-columns:48px 1fr auto auto auto auto auto auto;gap:12px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--border);font-family:"JetBrains Mono",monospace;font-size:10px;';
  row.innerHTML = `
    <img src="${dataUrl}" style="width:44px;height:36px;object-fit:cover;border-radius:4px;border:1px solid var(--border)">
    <div style="color:var(--text);font-size:11px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${file.name}">${file.name}</div>
    <div class="severity-badge" style="background:${sevColor}20;color:${sevColor};min-width:64px;text-align:center">${det ? '⚠ WET' : '✓ DRY'}</div>
    <div style="color:${moistPct>15?'var(--red)':moistPct>6?'var(--yellow)':'var(--green)'}"><strong>${moistPct}%</strong><div style="color:var(--muted)">moisture</div></div>
    <div style="color:var(--muted)">${(result.confidence*100).toFixed(0)}%<div>conf.</div></div>
    <div style="color:var(--muted)">ΔT ${dT}°<div>bimod ${bimod}%</div></div>
    <div style="color:${sevColor}">${result.severity}</div>
    <div style="color:var(--muted);font-size:9px;max-width:160px;overflow:hidden;text-overflow:ellipsis">${result.rejectionGate||'—'}</div>`;
  listEl.appendChild(row);
}

// ─── MAIN UPLOAD HANDLER (single + batch) ────────────────────────────────
window.analyzeUploadedImage = async function(input) {
  const files = Array.from(input.files);
  if (!files.length) return;

  batchResults = [];

  if (files.length === 1) {
    // Single file: show preview + detailed results
    document.getElementById('single-result-panel').style.display = '';
    document.getElementById('batch-results-panel').style.display = 'none';
    document.getElementById('batch-csv-btn').style.display = 'none';
    showToast('Analysing image…', 'info', 2000);
    const res = await analyseFile(files[0]);
    batchResults.push(res);
    displaySingleResult(res);
    const det = res.result.detected;
    showToast(
      det ? `⚠ MOISTURE DETECTED — ${res.result.moisturePercentage}% coverage` : `✓ CLEAR — ${res.result.moisturePercentage}% moisture area`,
      det ? 'danger' : 'success', 4000
    );
  } else {
    // Batch: hide single panel, show batch list
    document.getElementById('single-result-panel').style.display = 'none';
    document.getElementById('batch-results-panel').style.display = '';
    document.getElementById('batch-csv-btn').style.display = '';
    const listEl = document.getElementById('batch-results-list');
    listEl.innerHTML = '';
    document.getElementById('batch-results-title').textContent = `Batch Results — ${files.length} images`;

    // Table header
    const header = document.createElement('div');
    header.style.cssText = 'display:grid;grid-template-columns:48px 1fr auto auto auto auto auto auto;gap:12px;padding:8px 16px;background:var(--surface2);font-family:"JetBrains Mono",monospace;font-size:9px;color:var(--muted);text-transform:uppercase;letter-spacing:0.05em;border-bottom:1px solid var(--border);';
    header.innerHTML = '<span>Thumb</span><span>File</span><span>Result</span><span>Moisture</span><span>Conf</span><span>ΔT / Bimod</span><span>Severity</span><span>Gate / Note</span>';
    listEl.appendChild(header);

    for (let i = 0; i < files.length; i++) {
      document.getElementById('batch-progress').textContent = `${i+1} / ${files.length} processed`;
      const res = await analyseFile(files[i]);
      if (res) {
        batchResults.push(res);
        renderBatchRow(i, res, listEl);
      }
    }

    document.getElementById('batch-progress').textContent = `${files.length} / ${files.length} — done`;
    const wetCount = batchResults.filter(r => r.result.detected).length;
    showToast(`Batch complete: ${wetCount} wet / ${files.length-wetCount} dry out of ${files.length} images`, wetCount>0?'warning':'success', 5000);
  }
};

// ─── BATCH CSV EXPORT (v4 — includes new features) ─────────────────────────
window.exportBatchCSV = function() {
  if (!batchResults.length) return;
  const rows = [[
    'Filename','Detection','Moisture%','Confidence%','Severity',
    'DeltaT','Bimodality%','Compactness','LargestCluster%',
    'ColdPixels','TempRange','StdDev','Clusters','Texture',
    'GateReason','ModelVersion','Timestamp'
  ]];
  batchResults.forEach(({ file, result, features }) => {
    rows.push([
      `"${file.name}"`,
      result.detected ? 'WET' : 'DRY',
      result.moisturePercentage ?? 0,
      (result.confidence * 100).toFixed(1),
      result.severity,
      (features.largestDeltaT ?? 0).toFixed(2),
      ((features.bimodalityScore ?? 0) * 100).toFixed(1),
      (features.largestCompactness ?? 0).toFixed(3),
      features.largestClusterPct ?? 0,
      features.scaledColdPixels,
      features.stats.range,
      features.stats.stdDev,
      features.clusterCount,
      features.texture.textureType,
      `"${result.rejectionGate || ''}"`,
      result.modelVersion,
      result.timestamp,
    ]);
  });
  const csv = rows.map(r => r.join(',')).join('\n');
  const blob = new Blob([csv], { type: 'text/csv' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url; link.download = `ferrumeye_batch_${new Date().toISOString().slice(0,10)}.csv`;
  link.click();
  URL.revokeObjectURL(url);
  showToast('Batch CSV exported', 'success');
};


// ═══ SETTINGS ═══
function renderSettings() {
  document.querySelectorAll('.setting-slider').forEach(s => {
    const key = s.dataset.key;
    s.value = config[key];
    const valEl = document.getElementById('setting-val-' + key);
    if (valEl) valEl.textContent = config[key];
  });
  document.querySelectorAll('.toggle').forEach(t => {
    const key = t.dataset.key;
    t.className = 'toggle ' + (config[key] ? 'on' : 'off');
  });
}

window.updateSetting = function(key, value) {
  config[key] = Number(value);
  const valEl = document.getElementById('setting-val-' + key);
  if (valEl) valEl.textContent = value;
  if (key === 'pixelThreshold') mlEngine.config.baseThreshold = Number(value);
  try { localStorage.setItem('ferrumeye_config', JSON.stringify(config)); } catch(e) {}
};

window.toggleSetting = function(key) {
  config[key] = !config[key];
  renderSettings();
  updateTopbar();
  try { localStorage.setItem('ferrumeye_config', JSON.stringify(config)); } catch(e) {}
  showToast(key.replace(/([A-Z])/g,' $1').trim() + ' ' + (config[key] ? 'enabled' : 'disabled'), config[key] ? 'success' : 'warning', 2500);
};

document.addEventListener('DOMContentLoaded', init);
