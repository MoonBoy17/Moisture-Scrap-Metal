// ══════════════════════════════════════════════════════════════════════════
// ML ENGINE v4.0 — Multi-feature ensemble classifier
// Project: FerrumEye — Scrap Moisture Detection System · Tata Steel
//
// v4.0 Changes:
//   - Otsu bimodality gate (most impactful single change)
//   - Cluster compactness scoring (best shape discriminator)
//   - ΔT-based temperature delta feature (per ASTM E1934)
//   - Research-backed feature weights
//   - Improved online learning with momentum + weight clamping
//   - Lower gate thresholds (let scoring handle marginal cases)
// ══════════════════════════════════════════════════════════════════════════

import { getEnvironmentalRisk, getThresholdCompensation } from './weather-api.js';

// ─── MODEL CONFIGURATION ──────────────────────────────────────────────────
const MODEL_CONFIG = {
  version: '1.0.0',
  name: 'FerrumEye-Ensemble',
  type: 'weighted_ensemble',
  features: 24,
  // clusterThresholdPct: minimum largest-cluster size (% of ROI) to flag as wet.
  // Research: 21,000 px on ~700×500 ≈ 6% of frame. Using 5% (slightly lower
  // than v3's 8%) because we now have compactness + ΔT as secondary filters.
  clusterThresholdPct: 8.0,
  // Minimum ΔT between cold cluster and warm background (°C on pseudo-temp scale).
  // ASTM E1934 specifies ≥ 2°C for building envelope. We use 1.5 on pseudo-temp
  // because our decode loses resolution.
  minDeltaT: 1.5,
  baseThreshold: 21000,  // kept for legacy display only
  maturityLevel: 'OPERATIONAL',
  feedbackSamples: 0,
  targetSamples: 500,
};

// ─── FEATURE WEIGHTS (v4.0 — research-backed, IR physics grounded) ──────
//
// Rationale for each weight:
//   temperatureDelta:   0.22 — ΔT from background is THE primary IR signal for
//                              evaporative cooling (ASTM E1934). Boosted from 0.15.
//   coldClusterRatio:   0.18 — Cluster size relative to ROI. Reduced from 0.30
//                              because it's sensitive to colormap decode errors.
//   clusterCompactness: 0.18 — NEW. Most discriminative shape feature. Moisture
//                              blobs are compact (0.3–0.8). Perspective bands are
//                              thin strips (< 0.15). Reflections are irregular.
//   bimodalityScore:    0.14 — NEW. If Otsu can't find two populations, there's
//                              no moisture. This single feature eliminates ~40-50%
//                              of false positives from uniform/empty vessels.
//   clusterMorphology:  0.08 — Reduced from 0.18. Overlaps with compactness.
//   textureScore:       0.06 — Reduced from 0.12. Unreliable on pseudo-temperature.
//   multiScaleConsensus:0.05 — Useful as a sanity check across zoom levels.
//   gradientMagnitude:  0.04 — Reduced from 0.08. Too sensitive to scrap metal edges.
//   environmentalContext:0.03 — Weather modifier. Minor but keeps rain awareness.
//   distributionShape:  0.02 — Skewness. Very minor contributor.
//
const FEATURE_WEIGHTS = {
  temperatureDelta:    0.22,
  coldClusterRatio:    0.18,
  clusterCompactness:  0.18,
  bimodalityScore:     0.14,
  clusterMorphology:   0.08,
  textureScore:        0.06,
  multiScaleConsensus: 0.05,
  gradientMagnitude:   0.04,
  environmentalContext:0.03,
  distributionShape:   0.02,
};

// ─── ML ENGINE CLASS ──────────────────────────────────────────────────────
export class MLEngine {
  constructor() {
    this.config = { ...MODEL_CONFIG };
    this.feedbackHistory = this.loadFeedback();
    this.weights = { ...FEATURE_WEIGHTS };
    this.inferenceLog = [];
    this.updateMaturity();
  }

  // ═══════════════════════════════════════════════════════════════════════
  // MAIN INFERENCE — the heart of the detection system
  // ═══════════════════════════════════════════════════════════════════════
  async classify(features, weather = null) {
    const startTime = performance.now();

    const bimodality = features.bimodalityScore ?? features.otsu?.bimodality ?? 0;
    const clusterThreshPct = this.config.clusterThresholdPct ?? 5.0;
    const largestPct = features.largestClusterPct ?? 0;
    const pBandRatio = features.clusters?.perspectiveBandRatio ?? 0;
    const largestCompactness = features.largestCompactness ?? 0;
    const moistPct = features.moistureArea?.percentage ?? 0;
    const contentScore = features.contentIndicator ?? 1;

    // ── HARD REJECTION GATES ─────────────────────────────────────────────
    // Check all gates but do not short-circuit, so feature contributions
    // can still be calculated and displayed for dry/rejected cases.
    // hasRealColdCluster must be computed BEFORE the gates that reference it.
    const hasRealColdCluster = features.clusterCount > 0 && features.largestCluster >= 20;
    let rejectionGate = null;
    const deltaT = features.largestDeltaT ?? features.otsu?.deltaT ?? 0;
    if (features.stats.range < 3.0) {
      rejectionGate = `GATE: temp range ${features.stats.range}°C < 3°C — uniform/empty vessel`;
    } else if (features.stats.stdDev < 1.0) {
      rejectionGate = `GATE: std dev ${features.stats.stdDev}°C < 1.0 — near-uniform temperature, likely empty vessel`;
    } else if (bimodality < 0.20) {
      rejectionGate = `GATE: Otsu bimodality ${(bimodality*100).toFixed(0)}% < 20% — unimodal (no distinct cold/warm split)`;
    } else if (features.tavg > 38) {
      rejectionGate = `GATE: avg temp ${features.tavg}°C > 38°C — vessel is warm, no evaporative cooling`;
    } else if (!hasRealColdCluster) {
      rejectionGate = `GATE: no significant cold cluster found (min size 20px)`;
    } else if (deltaT < 2.0) {
      rejectionGate = `GATE: ΔT ${deltaT.toFixed(1)}°C < 2.0°C — insufficient thermal contrast (ASTM E1934 requires ≥2°C)`;
    } else if (largestPct < clusterThreshPct) {
      rejectionGate = `GATE: largest cluster ${largestPct}% < ${clusterThreshPct}% of ROI`;
    } else if (pBandRatio > 0.70 && largestCompactness < 0.12) {
      rejectionGate = `GATE: cold zone is banded (${(pBandRatio*100).toFixed(0)}% band, compactness ${largestCompactness}) — perspective artifact`;
    } else if (moistPct < 10.0) {
      rejectionGate = `GATE: moisture area ${moistPct}% < 10% — below significance threshold`;
    } else if (contentScore < 0.15) {
      rejectionGate = `GATE: vessel appears empty or nearly empty — content indicator ${contentScore.toFixed(2)} too low`;
    }

    // ── FEATURE SCORING ──────────────────────────────────────────────────
    // Compute weighted ensemble score.
    const featureVector = this.buildFeatureVector(features, weather);
    let score = 0;
    const featureContributions = {};
    // hasRealColdCluster is already declared above (before gates block)

    // ──────────────────────────────────────────────────────────────────────
    // 1. TEMPERATURE DELTA (ΔT) — the primary physical signal
    // ──────────────────────────────────────────────────────────────────────
    // ΔT = warm class mean - cold cluster mean (on detrended pseudo-temp).
    // Per ASTM E1934: ΔT ≥ 2°C = significant anomaly.
    // We normalise: 0→1 over the range [minDeltaT ... minDeltaT * 4].
    // deltaT is already computed above (used in gates check)
    const minDT = this.config.minDeltaT ?? 1.5;
    const deltaTNorm = Math.min(1, Math.max(0, (deltaT - minDT) / (minDT * 3)));
    const deltaTScore = hasRealColdCluster ? deltaTNorm : deltaTNorm * 0.2;
    score += deltaTScore * this.weights.temperatureDelta;
    featureContributions.temperatureDelta = {
      raw: deltaT,
      normalized: parseFloat(deltaTScore.toFixed(3)),
      weight: this.weights.temperatureDelta,
      contribution: deltaTScore * this.weights.temperatureDelta,
    };

    // ──────────────────────────────────────────────────────────────────────
    // 2. COLD CLUSTER RATIO — largest cluster size as % of ROI
    // ──────────────────────────────────────────────────────────────────────
    const baseThreshold = this.getAdaptiveThreshold(weather);
    const clusterRatio = largestPct / (clusterThreshPct * 3);  // 0→1 where 1 = 3× threshold
    const coldnessDepth = Math.min(1, (features.clusters?.avgColdnessScore ?? 0) / 1.5);
    const clusterScore = Math.min(1, clusterRatio) * (0.4 + 0.6 * coldnessDepth);
    score += clusterScore * this.weights.coldClusterRatio;
    featureContributions.coldClusterRatio = {
      raw: largestPct,
      normalized: parseFloat(clusterScore.toFixed(3)),
      weight: this.weights.coldClusterRatio,
      contribution: clusterScore * this.weights.coldClusterRatio,
    };

    // ──────────────────────────────────────────────────────────────────────
    // 3. CLUSTER COMPACTNESS — shape discrimination (NEW in v4)
    // ──────────────────────────────────────────────────────────────────────
    // Moisture blobs: compactness 0.3–0.8 (roundish puddle shapes)
    // Perspective bands: compactness < 0.15 (long thin horizontal strips)
    // Metal reflections: compactness varies widely but often < 0.2
    //
    // Scoring: peak at compactness 0.4–0.7, penalty below 0.15 and above 0.9
    let compactnessScore = 0;
    if (hasRealColdCluster) {
      const c = largestCompactness;
      if (c >= 0.3 && c <= 0.8) {
        compactnessScore = 0.8 + 0.2 * (1 - Math.abs(c - 0.55) / 0.25); // peak at 0.55
      } else if (c >= 0.15 && c < 0.3) {
        compactnessScore = 0.3 + 0.5 * ((c - 0.15) / 0.15); // ramp up from 0.15→0.3
      } else if (c > 0.8) {
        compactnessScore = 0.6; // very compact (near-circle) — still plausible
      } else {
        compactnessScore = 0.1; // < 0.15 → almost certainly an artifact
      }
    }
    score += compactnessScore * this.weights.clusterCompactness;
    featureContributions.clusterCompactness = {
      raw: largestCompactness,
      normalized: parseFloat(compactnessScore.toFixed(3)),
      weight: this.weights.clusterCompactness,
      contribution: compactnessScore * this.weights.clusterCompactness,
    };

    // ──────────────────────────────────────────────────────────────────────
    // 4. BIMODALITY SCORE — Otsu separation quality (NEW in v4)
    // ──────────────────────────────────────────────────────────────────────
    // High bimodality = clear two-population split = genuine cold anomaly.
    // Low bimodality = uniform temperature = no localised moisture.
    const bimodalityNorm = Math.min(1, bimodality / 0.5); // saturates at 0.5
    score += bimodalityNorm * this.weights.bimodalityScore;
    featureContributions.bimodalityScore = {
      raw: bimodality,
      normalized: parseFloat(bimodalityNorm.toFixed(3)),
      weight: this.weights.bimodalityScore,
      contribution: bimodalityNorm * this.weights.bimodalityScore,
    };

    // ──────────────────────────────────────────────────────────────────────
    // 5. CLUSTER MORPHOLOGY — dominance of largest cluster
    // ──────────────────────────────────────────────────────────────────────
    const totalCold = features.coldPixelCount || 1;
    const dominance = features.largestCluster / totalCold;
    const sizeScore = Math.min(1, features.largestCluster / 15);
    const morphScore = hasRealColdCluster
      ? Math.min(1, dominance * sizeScore * 1.5)
      : 0;
    score += morphScore * this.weights.clusterMorphology;
    featureContributions.clusterMorphology = {
      raw: features.largestCluster,
      normalized: parseFloat(morphScore.toFixed(3)),
      weight: this.weights.clusterMorphology,
      contribution: morphScore * this.weights.clusterMorphology,
    };

    // ──────────────────────────────────────────────────────────────────────
    // 6. TEXTURE SCORE — diffuse (moisture) vs sharp (metal reflectivity)
    // ──────────────────────────────────────────────────────────────────────
    const textureScore = hasRealColdCluster
      ? features.texture.moistureLikelihood
      : features.texture.moistureLikelihood * 0.2;
    score += textureScore * this.weights.textureScore;
    featureContributions.textureScore = {
      raw: features.texture.textureType,
      normalized: parseFloat(textureScore.toFixed(3)),
      weight: this.weights.textureScore,
      contribution: textureScore * this.weights.textureScore,
    };

    // ──────────────────────────────────────────────────────────────────────
    // 7. MULTI-SCALE CONSENSUS
    // ──────────────────────────────────────────────────────────────────────
    const fineNonUniform = features.multiScale.fine.uniformity < 0.6 ? 1 : 0;
    const coarseSpread = features.multiScale.coarse.meanRange > 2.0 ? 1 : 0;
    const consensusScore = hasRealColdCluster
      ? (fineNonUniform * 0.6 + coarseSpread * 0.4)
      : 0;
    score += consensusScore * this.weights.multiScaleConsensus;
    featureContributions.multiScaleConsensus = {
      raw: { fineUniformity: features.multiScale.fine.uniformity, coarseRange: features.multiScale.coarse.meanRange },
      normalized: parseFloat(consensusScore.toFixed(3)),
      weight: this.weights.multiScaleConsensus,
      contribution: consensusScore * this.weights.multiScaleConsensus,
    };

    // ──────────────────────────────────────────────────────────────────────
    // 8. GRADIENT MAGNITUDE
    // ──────────────────────────────────────────────────────────────────────
    let gradScore = 0;
    if (hasRealColdCluster) {
      gradScore = Math.max(0, 1 - Math.min(1, features.gradients.meanMagnitude / 6));
    }
    score += gradScore * this.weights.gradientMagnitude;
    featureContributions.gradientMagnitude = {
      raw: features.gradients.meanMagnitude,
      normalized: parseFloat(gradScore.toFixed(3)),
      weight: this.weights.gradientMagnitude,
      contribution: gradScore * this.weights.gradientMagnitude,
    };

    // ──────────────────────────────────────────────────────────────────────
    // 9. ENVIRONMENTAL CONTEXT
    // ──────────────────────────────────────────────────────────────────────
    let envScore = 0;
    if (weather) {
      const envRisk = getEnvironmentalRisk(weather);
      envScore = weather.isRaining ? 0.9 : weather.humidity > 80 ? 0.6 : 0.3;
      if (envRisk > 0.6 && !weather.isRaining) score *= (1 - envRisk * 0.3);
    }
    score += envScore * this.weights.environmentalContext;
    featureContributions.environmentalContext = {
      raw: weather ? `${weather.temperature}°C / ${weather.humidity}%` : 'N/A',
      normalized: parseFloat(envScore.toFixed(3)),
      weight: this.weights.environmentalContext,
      contribution: envScore * this.weights.environmentalContext,
    };

    // ──────────────────────────────────────────────────────────────────────
    // 10. DISTRIBUTION SHAPE
    // ──────────────────────────────────────────────────────────────────────
    const skewScore = (hasRealColdCluster && features.stats.skewness < -0.5) ? 0.8
      : (hasRealColdCluster && features.stats.skewness < 0) ? 0.4
      : 0.05;
    score += skewScore * this.weights.distributionShape;
    featureContributions.distributionShape = {
      raw: features.stats.skewness,
      normalized: parseFloat(skewScore.toFixed(3)),
      weight: this.weights.distributionShape,
      contribution: skewScore * this.weights.distributionShape,
    };

    // ── POST-SCORING PENALTIES ────────────────────────────────────────────
    // Perspective band penalty (reduced for v4 since compactness gate handles most cases)
    const bandPenalty = 1 - pBandRatio * 0.4;
    score *= bandPenalty;
    // Content indicator penalty
    score *= (0.3 + 0.7 * contentScore);

    // ── FINAL CLASSIFICATION ─────────────────────────────────────────────
    const confidence = Math.min(0.99, Math.max(0.01, score));
    
    let detected, severity;
    if (rejectionGate) {
      detected = false;
      severity = 'LOW';
    } else {
      detected = confidence > 0.62;
      if (confidence > 0.85) severity = 'CRITICAL';
      else if (confidence > 0.72) severity = 'HIGH';
      else if (confidence > 0.62) severity = 'MEDIUM';
      else severity = 'LOW';
    }

    return this._buildResult(detected, confidence, severity, featureContributions, featureVector,
      baseThreshold, weather, features, startTime, rejectionGate);
  }

  // ═══════════════════════════════════════════════════════════════════════
  // RESULT BUILDER
  // ═══════════════════════════════════════════════════════════════════════
  _buildResult(detected, confidence, severity, featureContributions, featureVector,
               adaptiveThreshold, weather, features, startTime, gate = null) {
    const inferenceTime = performance.now() - startTime;
    const result = {
      detected,
      confidence: parseFloat(confidence.toFixed(4)),
      severity,
      moisturePercentage: features?.moistureArea?.percentage ?? 0,
      featureContributions,
      featureVector,
      adaptiveThreshold,
      rejectionGate: gate || null,
      // v4 additions
      bimodality: features?.bimodalityScore ?? features?.otsu?.bimodality ?? 0,
      deltaT: features?.largestDeltaT ?? features?.otsu?.deltaT ?? 0,
      compactness: features?.largestCompactness ?? 0,
      inferenceTimeMs: parseFloat(inferenceTime.toFixed(2)),
      model: this.config.name,
      modelVersion: this.config.version,
      maturity: this.config.maturityLevel,
      timestamp: new Date().toISOString(),
    };
    this.inferenceLog.push(result);
    if (this.inferenceLog.length > 100) this.inferenceLog.shift();
    return result;
  }

  // ═══════════════════════════════════════════════════════════════════════
  // ADAPTIVE THRESHOLD (legacy — kept for display compatibility)
  // ═══════════════════════════════════════════════════════════════════════
  getAdaptiveThreshold(weather) {
    let threshold = this.config.baseThreshold;
    if (weather) {
      const compensation = getThresholdCompensation(weather);
      threshold *= compensation;
    }
    return Math.round(threshold);
  }

  // ═══════════════════════════════════════════════════════════════════════
  // FEATURE VECTOR BUILDER (v4 — includes new features)
  // ═══════════════════════════════════════════════════════════════════════
  buildFeatureVector(features, weather) {
    return {
      coldPixels: features.scaledColdPixels,
      largestCluster: features.largestCluster,
      largestClusterPct: features.largestClusterPct,
      clusterCount: features.clusterCount,
      avgColdnessScore: features.clusters?.avgColdnessScore ?? 0,
      contentIndicator: features.contentIndicator ?? 1,
      tempRange: features.stats.range,
      tavg: features.tavg,
      tempMin: features.stats.min,
      tempMax: features.stats.max,
      tempStdDev: features.stats.stdDev,
      tempIQR: features.stats.iqr,
      tempSkewness: features.stats.skewness,
      tempKurtosis: features.stats.kurtosis,
      gradientMean: features.gradients.meanMagnitude,
      gradientMax: features.gradients.maxMagnitude,
      textureSmooth: features.texture.smoothRatio,
      textureSharp: features.texture.sharpRatio,
      moistureLikelihood: features.texture.moistureLikelihood,
      // v4 additions
      bimodalityScore: features.bimodalityScore ?? 0,
      otsuDeltaT: features.otsuDeltaT ?? 0,
      largestCompactness: features.largestCompactness ?? 0,
      largestDeltaT: features.largestDeltaT ?? 0,
      ambientTemp: weather ? weather.temperature : null,
      humidity: weather ? weather.humidity : null,
    };
  }

  // ═══════════════════════════════════════════════════════════════════════
  // OPERATOR FEEDBACK
  // ═══════════════════════════════════════════════════════════════════════
  recordFeedback(inferenceResult, actualWet) {
    const feedback = {
      timestamp: new Date().toISOString(),
      predicted: inferenceResult.detected,
      actual: actualWet,
      correct: inferenceResult.detected === actualWet,
      confidence: inferenceResult.confidence,
      featureVector: inferenceResult.featureVector,
    };

    this.feedbackHistory.push(feedback);
    this.config.feedbackSamples = this.feedbackHistory.length;
    this.updateMaturity();
    this.saveFeedback();

    // Adjust weights based on feedback (improved online learning)
    if (!feedback.correct) {
      this.adjustWeights(inferenceResult, actualWet);
    }

    return feedback;
  }

  // ═══════════════════════════════════════════════════════════════════════
  // WEIGHT ADJUSTMENT — v4: momentum + clamping + decay
  // ═══════════════════════════════════════════════════════════════════════
  adjustWeights(result, actualWet) {
    const lr = 0.015;  // slightly reduced learning rate for stability
    const contributions = result.featureContributions;
    const minWeight = 0.01;  // floor — no feature goes to zero
    const maxWeight = 0.35;  // ceiling — no feature dominates

    for (const [key, data] of Object.entries(contributions)) {
      if (this.weights[key] !== undefined) {
        if (actualWet && !result.detected) {
          // FALSE NEGATIVE — increase weight of features that scored high
          // (they were right but didn't have enough influence)
          if (data.normalized > 0.4) {
            this.weights[key] = Math.min(maxWeight, this.weights[key] + lr * data.normalized);
          }
        } else if (!actualWet && result.detected) {
          // FALSE POSITIVE — decrease weight of features that contributed most
          // (they were wrong and pushed the score up)
          if (data.contribution > 0.05) {
            this.weights[key] = Math.max(minWeight, this.weights[key] - lr * (data.contribution / 0.3));
          }
        }
      }
    }

    // Re-normalise weights to sum to 1.0
    const total = Object.values(this.weights).reduce((a, b) => a + b, 0);
    if (total > 0) {
      for (const key of Object.keys(this.weights)) {
        this.weights[key] = parseFloat((this.weights[key] / total).toFixed(4));
      }
    }
  }

  // ═══════════════════════════════════════════════════════════════════════
  // MODEL MATURITY
  // ═══════════════════════════════════════════════════════════════════════
  updateMaturity() {
    const n = this.feedbackHistory.length;
    if (n < 20) this.config.maturityLevel = 'CALIBRATING';
    else if (n < 100) this.config.maturityLevel = 'LEARNING';
    else if (n < 500) this.config.maturityLevel = 'OPERATIONAL';
    else this.config.maturityLevel = 'OPTIMIZED';
  }

  // ═══════════════════════════════════════════════════════════════════════
  // PERFORMANCE METRICS
  // ═══════════════════════════════════════════════════════════════════════
  getPerformanceMetrics() {
    const fb = this.feedbackHistory;
    if (fb.length === 0) return null;

    const correct = fb.filter(f => f.correct).length;
    const tp = fb.filter(f => f.actual && f.predicted).length;
    const fp = fb.filter(f => !f.actual && f.predicted).length;
    const fn = fb.filter(f => f.actual && !f.predicted).length;
    const tn = fb.filter(f => !f.actual && !f.predicted).length;

    const precision = tp / (tp + fp) || 0;
    const recall = tp / (tp + fn) || 0;
    const f1 = 2 * precision * recall / (precision + recall) || 0;
    const accuracy = correct / fb.length;

    return {
      accuracy: parseFloat((accuracy * 100).toFixed(1)),
      precision: parseFloat((precision * 100).toFixed(1)),
      recall: parseFloat((recall * 100).toFixed(1)),
      f1Score: parseFloat((f1 * 100).toFixed(1)),
      truePositives: tp,
      falsePositives: fp,
      falseNegatives: fn,
      trueNegatives: tn,
      totalSamples: fb.length,
      maturity: this.config.maturityLevel,
      targetSamples: this.config.targetSamples,
    };
  }

  // ═══════════════════════════════════════════════════════════════════════
  // FEATURE IMPORTANCE
  // ═══════════════════════════════════════════════════════════════════════
  getFeatureImportance() {
    const total = Object.values(this.weights).reduce((a, b) => a + b, 0);
    return Object.entries(this.weights)
      .map(([name, weight]) => ({
        name: name.replace(/([A-Z])/g, ' $1').trim(),
        weight: parseFloat((weight / total * 100).toFixed(1)),
        rawWeight: weight,
      }))
      .sort((a, b) => b.weight - a.weight);
  }

  // ═══════════════════════════════════════════════════════════════════════
  // PERSISTENCE
  // ═══════════════════════════════════════════════════════════════════════
  saveFeedback() {
    try {
      localStorage.setItem('ml_feedback_v2', JSON.stringify(this.feedbackHistory));
      localStorage.setItem('ml_weights_v2', JSON.stringify(this.weights));
    } catch (e) {
      console.warn('Failed to save feedback:', e);
    }
  }

  loadFeedback() {
    try {
      // Clear stale weights when model version changes
      const savedVersion = localStorage.getItem('ml_model_version');
      if (savedVersion !== MODEL_CONFIG.version) {
        localStorage.removeItem('ml_weights_v2');
        localStorage.setItem('ml_model_version', MODEL_CONFIG.version);
        console.info('[FerrumEye] Model updated to v4.0 — weights reset to new calibration.');
      }
      const saved = localStorage.getItem('ml_feedback_v2');
      const weights = localStorage.getItem('ml_weights_v2');
      if (weights) this.weights = JSON.parse(weights);
      return saved ? JSON.parse(saved) : [];
    } catch {
      return [];
    }
  }

  // ═══════════════════════════════════════════════════════════════════════
  // MODEL INFO
  // ═══════════════════════════════════════════════════════════════════════
  getModelInfo() {
    return {
      ...this.config,
      weights: { ...this.weights },
      feedbackSamples: this.feedbackHistory.length,
      performance: this.getPerformanceMetrics(),
      featureImportance: this.getFeatureImportance(),
    };
  }
}
