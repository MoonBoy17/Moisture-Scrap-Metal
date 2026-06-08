// ══════════════════════════════════════════════════════════════════════════
// CHARTS MODULE — Chart.js visualizations
// ══════════════════════════════════════════════════════════════════════════

import { RAW, MONTHS, HOURS, getMonthlyTotals, getHourlyForMonth, getNightVsDay } from './data.js';

const COLORS = {
  accent: '#FF6B35', blue: '#38BDF8', green: '#10B981',
  red: '#EF4444', yellow: '#F59E0B', muted: '#64748B',
  border: '#1E2D45', surface: '#141D2E',
};

let chartInstances = {};

function destroyChart(id) {
  if (chartInstances[id]) { chartInstances[id].destroy(); delete chartInstances[id]; }
}

export function renderMonthlyChart(canvasId) {
  destroyChart(canvasId);
  const ctx = document.getElementById(canvasId)?.getContext('2d');
  if (!ctx) return;
  const data = getMonthlyTotals();
  chartInstances[canvasId] = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: data.map(d => d.name),
      datasets: [{
        label: 'Alerts',
        data: data.map(d => d.alerts),
        backgroundColor: data.map(d => d.alerts > 3000 ? COLORS.red : d.alerts > 1000 ? COLORS.yellow : COLORS.accent),
        borderRadius: 6, borderSkipped: false,
      }],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false }, tooltip: { backgroundColor: '#141D2E', titleColor: '#E2E8F0', bodyColor: '#E2E8F0', borderColor: '#1E2D45', borderWidth: 1 } },
      scales: {
        x: { grid: { color: '#1E2D4520' }, ticks: { color: COLORS.muted, font: { family: 'JetBrains Mono', size: 10 } } },
        y: { grid: { color: '#1E2D4530' }, ticks: { color: COLORS.muted, font: { family: 'JetBrains Mono', size: 10 } } },
      },
    },
  });
}

export function renderHourlyChart(canvasId, month = 'Apr') {
  destroyChart(canvasId);
  const ctx = document.getElementById(canvasId)?.getContext('2d');
  if (!ctx) return;
  const data = getHourlyForMonth(month);
  chartInstances[canvasId] = new Chart(ctx, {
    type: 'line',
    data: {
      labels: data.map(d => d.hour),
      datasets: [{
        label: `${month} Alerts`,
        data: data.map(d => d.alerts),
        borderColor: COLORS.accent, backgroundColor: COLORS.accent + '20',
        fill: true, tension: 0.4, pointRadius: 2, pointHoverRadius: 5, borderWidth: 2,
      }],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false }, tooltip: { backgroundColor: '#141D2E', borderColor: '#1E2D45', borderWidth: 1, titleColor: '#E2E8F0', bodyColor: '#E2E8F0' } },
      scales: {
        x: { grid: { color: '#1E2D4520' }, ticks: { color: COLORS.muted, font: { family: 'JetBrains Mono', size: 9 }, maxTicksLimit: 12 } },
        y: { grid: { color: '#1E2D4530' }, ticks: { color: COLORS.muted, font: { family: 'JetBrains Mono', size: 9 } } },
      },
    },
  });
}

export function renderNightVsDayChart(canvasId) {
  destroyChart(canvasId);
  const ctx = document.getElementById(canvasId)?.getContext('2d');
  if (!ctx) return;
  const data = getNightVsDay();
  chartInstances[canvasId] = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: data.map(d => d.name),
      datasets: [
        { label: 'Night (C-Shift)', data: data.map(d => d.Night), backgroundColor: COLORS.accent, borderRadius: 4 },
        { label: 'Day (A+B Shift)', data: data.map(d => d.Day), backgroundColor: COLORS.blue, borderRadius: 4 },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { labels: { color: COLORS.muted, font: { family: 'JetBrains Mono', size: 10 } } }, tooltip: { backgroundColor: '#141D2E', borderColor: '#1E2D45', borderWidth: 1, titleColor: '#E2E8F0', bodyColor: '#E2E8F0' } },
      scales: {
        x: { grid: { color: '#1E2D4520' }, ticks: { color: COLORS.muted, font: { family: 'JetBrains Mono', size: 10 } } },
        y: { grid: { color: '#1E2D4530' }, ticks: { color: COLORS.muted, font: { family: 'JetBrains Mono', size: 10 } } },
      },
    },
  });
}

export function renderFeatureImportanceChart(canvasId, features) {
  destroyChart(canvasId);
  const ctx = document.getElementById(canvasId)?.getContext('2d');
  if (!ctx) return;
  const colors = [COLORS.accent, COLORS.blue, COLORS.green, COLORS.yellow, COLORS.red, '#8B5CF6', '#EC4899', '#06B6D4', '#84CC16'];
  chartInstances[canvasId] = new Chart(ctx, {
    type: 'doughnut',
    data: {
      labels: features.map(f => f.name),
      datasets: [{ data: features.map(f => f.weight), backgroundColor: colors.slice(0, features.length), borderColor: '#0A0E1A', borderWidth: 2 }],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { position: 'right', labels: { color: COLORS.muted, font: { family: 'JetBrains Mono', size: 9 }, padding: 8 } } },
      cutout: '55%',
    },
  });
}

export function renderConfusionMatrix(canvasId, metrics) {
  destroyChart(canvasId);
  const ctx = document.getElementById(canvasId)?.getContext('2d');
  if (!ctx) return;
  const { truePositives: tp, falsePositives: fp, falseNegatives: fn, trueNegatives: tn } = metrics;
  chartInstances[canvasId] = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: ['True Pos', 'False Pos', 'False Neg', 'True Neg'],
      datasets: [{ data: [tp, fp, fn, tn], backgroundColor: [COLORS.green, COLORS.red, COLORS.yellow, COLORS.blue], borderRadius: 6 }],
    },
    options: {
      responsive: true, maintainAspectRatio: false, indexAxis: 'y',
      plugins: { legend: { display: false } },
      scales: {
        x: { grid: { color: '#1E2D4520' }, ticks: { color: COLORS.muted, font: { family: 'JetBrains Mono', size: 10 } } },
        y: { grid: { display: false }, ticks: { color: '#E2E8F0', font: { family: 'JetBrains Mono', size: 10 } } },
      },
    },
  });
}

export function renderIntensityHeatmap(containerId) {
  const container = document.getElementById(containerId);
  if (!container) return;
  container.innerHTML = '';

  const wrapper = document.createElement('div');
  wrapper.style.cssText = 'overflow-x:auto;';

  const grid = document.createElement('div');
  grid.style.cssText = `display:grid;grid-template-columns:48px repeat(24,1fr);gap:2px;min-width:520px;font-family:'JetBrains Mono',monospace;font-size:9px;`;

  // Header
  grid.appendChild(Object.assign(document.createElement('div'), { textContent: '' }));
  HOURS.forEach(h => {
    const el = document.createElement('div');
    el.style.cssText = 'color:#64748B;text-align:center;padding-bottom:4px;';
    el.textContent = h.slice(0, 2);
    grid.appendChild(el);
  });

  const getColor = v => {
    if (!v) return '#101828';
    const r = Math.min(v / 600, 1);
    return `rgb(${Math.round(r * 255)},${Math.round((1 - r) * 80)},0)`;
  };

  const tooltip = document.createElement('div');
  tooltip.id = 'heatmap-tooltip';
  tooltip.style.cssText = 'margin-bottom:8px;font-family:"JetBrains Mono",monospace;font-size:11px;color:#64748B;min-height:20px;';

  MONTHS.forEach(m => {
    const label = document.createElement('div');
    label.style.cssText = 'color:#E2E8F0;display:flex;align-items:center;font-size:10px;';
    label.textContent = m;
    grid.appendChild(label);
    RAW[m].forEach((val, i) => {
      const cell = document.createElement('div');
      cell.style.cssText = `background:${getColor(val)};border-radius:2px;aspect-ratio:1;min-height:18px;cursor:pointer;transition:opacity 0.15s;`;
      cell.title = `${m} ${HOURS[i]}: ${val}`;
      cell.addEventListener('mouseenter', () => {
        cell.style.opacity = '0.6';
        tooltip.innerHTML = `<span style="color:#E2E8F0;font-weight:700">${m}-2025 · ${HOURS[i]}</span> → <span style="color:#FF6B35;font-weight:700">${val.toLocaleString()} alerts</span>`;
      });
      cell.addEventListener('mouseleave', () => { cell.style.opacity = '1'; });
      grid.appendChild(cell);
    });
  });

  wrapper.appendChild(grid);
  container.appendChild(tooltip);
  container.appendChild(wrapper);

  // Legend
  const legend = document.createElement('div');
  legend.style.cssText = 'margin-top:6px;display:flex;align-items:center;gap:6px;font-family:"JetBrains Mono",monospace;font-size:9px;color:#64748B;justify-content:flex-end;';
  legend.innerHTML = '<span>0</span>';
  [50, 200, 400, 800, 2000, 3500].forEach(v => {
    legend.innerHTML += `<div style="width:14px;height:14px;background:${getColor(v)};border-radius:2px;"></div>`;
  });
  legend.innerHTML += '<span>3500+</span>';
  container.appendChild(legend);
}
