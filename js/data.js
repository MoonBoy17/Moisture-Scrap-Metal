// ══════════════════════════════════════════════════════════════════════════
// DATA MODULE — Historical data, constants, and sample generators
// Project: FerrumEye — Scrap Moisture Detection System · Tata Steel
// ══════════════════════════════════════════════════════════════════════════

// ─── RAW ALERT DATA (Apr–Oct 2025, from operational records) ──────────────
export const RAW = {
  Apr: [46,45,55,54,51,56,1466,3430,62,31,8,8,2,1,0,2,2,5,9,15,21,21,30,1951],
  May: [14,6,15,4,5,8,1,15,2,1,0,0,3,0,2,2,0,0,0,2,1,10,7,12],
  Jun: [12,119,48,1935,32,73,671,264,25,24,18,9,6,4,15,4,3,1,6,13,10,2,4,11],
  Jul: [10,18,25,20,28,23,28,20,17,5,8,2,0,4,2,0,2,8,7,6,10,6,8,20],
  Aug: [33,52,61,34,53,46,37,34,21,22,12,1,5,9,13,10,5,9,10,7,27,5,24,35],
  Sep: [27,52,63,75,123,63,60,86,14,19,17,14,6,9,11,6,15,25,27,29,49,20,84,72],
  Oct: [30,32,68,77,81,84,77,76,29,3,3,0,3,0,12,7,18,6,4,7,12,3,13,27],
};

export const MONTHS = Object.keys(RAW);
export const HOURS = Array.from({ length: 24 }, (_, i) => `${String(i).padStart(2, '0')}:00`);
export const GRAND_TOTAL = 13270;

// ─── SHIFT DEFINITIONS ────────────────────────────────────────────────────
export const SHIFTS = {
  A: { name: 'A-Shift (Morning)', range: '06:00–14:00', color: '#38BDF8' },
  B: { name: 'B-Shift (Evening)', range: '14:00–22:00', color: '#10B981' },
  C: { name: 'C-Shift (Night)',   range: '22:00–06:00', color: '#FF6B35' },
};

export function getShift(hour) {
  if (hour >= 6 && hour < 14) return 'A';
  if (hour >= 14 && hour < 22) return 'B';
  return 'C';
}

// ─── LOCATION DEFINITIONS ─────────────────────────────────────────────────
export const LOCATIONS = [
  'Bay-A North', 'Bay-A South', 'Bay-B East', 'Bay-B West', 'Bay-C Central',
  'Converter Bay-1', 'Converter Bay-2', 'Scrap Yard East', 'Scrap Yard West',
];

// ─── ANOMALY DATABASE ─────────────────────────────────────────────────────
export const ANOMALIES = [
  { period: 'Apr-25 · 07:00–08:00', count: 3430, note: 'Possible sensor calibration drift or malfunction', severity: 'CRITICAL' },
  { period: 'Apr-25 · 23:00–24:00', count: 1951, note: 'Ambient temperature drop — false positive cascade', severity: 'CRITICAL' },
  { period: 'Jun-25 · 03:00–04:00', count: 1935, note: 'Heavy rain event / camera condensation suspected', severity: 'CRITICAL' },
  { period: 'Jun-25 · 06:00–07:00', count: 671, note: 'Morning dew + cold ambient — threshold breach', severity: 'HIGH' },
  { period: 'Sep-25 · 04:00–05:00', count: 123, note: 'Monsoon season heightened sensitivity', severity: 'HIGH' },
];

// ─── SAMPLE ALERT GENERATOR ───────────────────────────────────────────────
export function generateAlerts(count = 80) {
  const alerts = [];
  for (let i = 0; i < count; i++) {
    const m = Math.floor(Math.random() * 7);
    const d = Math.floor(Math.random() * 27) + 1;
    const h = Math.floor(Math.random() * 24);
    const mn = Math.floor(Math.random() * 60);
    const dt = new Date(2025, 3 + m, d, h, mn);
    const shift = getShift(h);
    const px = 21000 + Math.floor(Math.random() * 85000);
    const delta = -(Math.random() * 8 + 0.5);
    
    // ML confidence score (higher = more likely wet)
    const confidence = Math.min(0.99, Math.max(0.15, (px - 21000) / 85000 + (Math.random() - 0.3) * 0.3));
    
    // 4-tier severity from ML
    let severity;
    if (confidence > 0.85) severity = 'CRITICAL';
    else if (confidence > 0.65) severity = 'HIGH';
    else if (confidence > 0.40) severity = 'MEDIUM';
    else severity = 'LOW';

    alerts.push({
      id: `ALT-${String(i + 1).padStart(4, '0')}`,
      ts: dt.toISOString(),
      loc: LOCATIONS[Math.floor(Math.random() * LOCATIONS.length)],
      pixels: px,
      delta: parseFloat(delta.toFixed(1)),
      shift,
      severity,
      confidence: parseFloat(confidence.toFixed(3)),
      status: i < 55 ? (Math.random() > 0.22 ? 'CONFIRMED' : 'FALSE_ALARM') : 'PENDING',
      ambTemp: Math.round(18 + Math.random() * 16),
      humidity: Math.round(40 + Math.random() * 50),
      mlModel: 'ensemble-v1',
      features: {
        coldCluster: px,
        thermalGradient: parseFloat((Math.random() * 5 + 0.5).toFixed(2)),
        textureScore: parseFloat((Math.random() * 1).toFixed(3)),
        boundarySharpness: parseFloat((Math.random() * 1).toFixed(3)),
      },
    });
  }
  return alerts.sort((a, b) => new Date(b.ts) - new Date(a.ts));
}

// ─── DERIVED CHART DATA HELPERS ───────────────────────────────────────────
export function getMonthlyTotals() {
  return MONTHS.map(m => ({
    name: m,
    alerts: RAW[m].reduce((a, b) => a + b, 0),
  }));
}

export function getHourlyForMonth(month) {
  return HOURS.map((h, i) => ({
    hour: h.slice(0, 2),
    alerts: RAW[month][i],
  }));
}

export function getNightVsDay() {
  return MONTHS.map(m => ({
    name: m,
    Night: RAW[m].slice(0, 6).reduce((a, b) => a + b, 0) + RAW[m].slice(22).reduce((a, b) => a + b, 0),
    Day: RAW[m].slice(6, 22).reduce((a, b) => a + b, 0),
  }));
}

export function getShiftDistribution() {
  const totals = { A: 0, B: 0, C: 0 };
  MONTHS.forEach(m => {
    RAW[m].forEach((val, hour) => {
      totals[getShift(hour)] += val;
    });
  });
  const total = totals.A + totals.B + totals.C;
  return {
    A: Math.round(totals.A / total * 100),
    B: Math.round(totals.B / total * 100),
    C: Math.round(totals.C / total * 100),
  };
}
