// ══════════════════════════════════════════════════════════════════════════
// ALERT ENGINE — Classification, severity grading, and management
// Project: ML-Integrated Scrap Moisture Detection System
// ══════════════════════════════════════════════════════════════════════════

import { getShift, LOCATIONS } from './data.js';

// ─── SEVERITY CONFIGURATION ───────────────────────────────────────────────
const SEVERITY_CONFIG = {
  CRITICAL: { color: '#EF4444', icon: '🔴', minConfidence: 0.85, description: 'Immediate action required — high moisture probability' },
  HIGH:     { color: '#F59E0B', icon: '🟡', minConfidence: 0.65, description: 'Likely moisture — investigate before charging' },
  MEDIUM:   { color: '#3B82F6', icon: '🔵', minConfidence: 0.45, description: 'Possible moisture — visual inspection recommended' },
  LOW:      { color: '#10B981', icon: '🟢', minConfidence: 0.00, description: 'Low risk — routine monitoring' },
};

// ─── ALERT ENGINE ─────────────────────────────────────────────────────────
export class AlertEngine {
  constructor() {
    this.alerts = this.loadAlerts();
    this.recentLocations = new Map(); // cry-wolf prevention
    this.listeners = [];
    this.suppressionWindow = 3 * 60 * 1000; // 3 minutes
  }

  // ─── CREATE ALERT FROM ML RESULT ────────────────────────────────────────
  createAlert(mlResult, features, weather = null) {
    const now = new Date();
    const hour = now.getHours();
    const shift = getShift(hour);
    const location = LOCATIONS[Math.floor(Math.random() * LOCATIONS.length)];

    // Cry-wolf prevention: suppress if same location alerted within 3 min
    const locationKey = location;
    const lastAlert = this.recentLocations.get(locationKey);
    if (lastAlert && (now.getTime() - lastAlert) < this.suppressionWindow) {
      return null; // Suppressed
    }

    if (mlResult.detected) {
      this.recentLocations.set(locationKey, now.getTime());
    }

    const alert = {
      id: `ALT-${Date.now()}-${Math.floor(Math.random() * 1000)}`,
      ts: now.toISOString(),
      loc: location,
      shift,
      severity: mlResult.severity,
      confidence: mlResult.confidence,
      detected: mlResult.detected,
      status: 'PENDING',

      // ML details
      model: mlResult.model,
      modelVersion: mlResult.modelVersion,
      adaptiveThreshold: mlResult.adaptiveThreshold,
      inferenceTimeMs: mlResult.inferenceTimeMs,

      // Thermal data
      pixels: features.scaledColdPixels,
      tavg: features.tavg,
      clusterCount: features.clusterCount,
      largestCluster: features.largestCluster,
      textureType: features.texture.textureType,
      thermalGradient: features.gradients.meanMagnitude,

      // Environmental
      ambTemp: weather ? weather.temperature : null,
      humidity: weather ? weather.humidity : null,
      isRaining: weather ? weather.isRaining : false,
      windSpeed: weather ? weather.windSpeed : null,

      // Feature contributions for explainability
      featureContributions: mlResult.featureContributions,
    };

    this.alerts.unshift(alert);
    this.saveAlerts();
    this.notifyListeners(alert);
    return alert;
  }

  // ─── UPDATE ALERT STATUS (operator feedback) ────────────────────────────
  updateStatus(alertId, status) {
    const alert = this.alerts.find(a => a.id === alertId);
    if (alert) {
      alert.status = status;
      alert.feedbackTs = new Date().toISOString();
      this.saveAlerts();
    }
    return alert;
  }

  // ─── FILTER ALERTS ──────────────────────────────────────────────────────
  getFiltered({ status = 'ALL', severity = 'ALL', shift = 'ALL', limit = 100 } = {}) {
    return this.alerts
      .filter(a => status === 'ALL' || a.status === status)
      .filter(a => severity === 'ALL' || a.severity === severity)
      .filter(a => shift === 'ALL' || a.shift === shift)
      .slice(0, limit);
  }

  // ─── STATISTICS ─────────────────────────────────────────────────────────
  getStats() {
    const total = this.alerts.length;
    const reviewed = this.alerts.filter(a => a.status !== 'PENDING');
    const confirmed = this.alerts.filter(a => a.status === 'CONFIRMED');
    const falseAlarms = this.alerts.filter(a => a.status === 'FALSE_ALARM');
    const pending = this.alerts.filter(a => a.status === 'PENDING');

    const accuracy = reviewed.length > 0
      ? Math.round(confirmed.length / reviewed.length * 100)
      : null;

    const avgConfidence = this.alerts.length > 0
      ? parseFloat((this.alerts.reduce((s, a) => s + (a.confidence || 0), 0) / total).toFixed(3))
      : 0;

    const bySeverity = {
      CRITICAL: this.alerts.filter(a => a.severity === 'CRITICAL').length,
      HIGH: this.alerts.filter(a => a.severity === 'HIGH').length,
      MEDIUM: this.alerts.filter(a => a.severity === 'MEDIUM').length,
      LOW: this.alerts.filter(a => a.severity === 'LOW').length,
    };

    return {
      total,
      reviewed: reviewed.length,
      confirmed: confirmed.length,
      falseAlarms: falseAlarms.length,
      pending: pending.length,
      accuracy,
      avgConfidence,
      bySeverity,
    };
  }

  // ─── EVENT LISTENERS ────────────────────────────────────────────────────
  onAlert(callback) {
    this.listeners.push(callback);
  }

  notifyListeners(alert) {
    this.listeners.forEach(cb => cb(alert));
  }

  // ─── PERSISTENCE ────────────────────────────────────────────────────────
  saveAlerts() {
    try {
      localStorage.setItem('alerts_v2', JSON.stringify(this.alerts.slice(0, 500)));
    } catch (e) {
      console.warn('Failed to save alerts:', e);
    }
  }

  loadAlerts() {
    try {
      const saved = localStorage.getItem('alerts_v2');
      return saved ? JSON.parse(saved) : [];
    } catch {
      return [];
    }
  }

  // ─── SEVERITY HELPERS ───────────────────────────────────────────────────
  static getSeverityConfig(severity) {
    return SEVERITY_CONFIG[severity] || SEVERITY_CONFIG.LOW;
  }

  static getSeverityColor(severity) {
    return (SEVERITY_CONFIG[severity] || SEVERITY_CONFIG.LOW).color;
  }

  static getStatusColor(status) {
    const colors = {
      CONFIRMED: '#10B981',
      FALSE_ALARM: '#EF4444',
      PENDING: '#F59E0B',
    };
    return colors[status] || '#64748B';
  }
}
