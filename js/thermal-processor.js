// ══════════════════════════════════════════════════════════════════════════
// THERMAL PROCESSOR v4.0 — Advanced IR image analysis & feature extraction
// Project: FerrumEye — Scrap Moisture Detection System
//
// v4.0 Changes:
//   - Otsu's automatic bimodal thresholding (replaces mean - 0.8σ everywhere)
//   - 2D bilinear surface detrending (replaces row-median-only)
//   - Cluster compactness (4π·area/perimeter²) for shape discrimination
//   - Per-cluster ΔT from warm-class mean
//   - CSV temperature grid input support
//   - Removed duplicate getColdMask()
// ══════════════════════════════════════════════════════════════════════════

// ─── THERMAL IMAGE FEATURE EXTRACTOR ──────────────────────────────────────
export class ThermalProcessor {
  constructor(gridSize = 20) {
    this.gridSize = gridSize;
    this.roiSize = 400; // Original e-Sanket ROI spec
  }

  // Generate a realistic thermal grid for simulation
  generateThermalGrid(moisturePresent = null, ambientTemp = 25) {
    const R = this.gridSize;
    const C = this.gridSize;
    const wet = moisturePresent !== null ? moisturePresent : Math.random() > 0.45;
    const base = ambientTemp + (Math.random() - 0.5) * 6;

    // Create wet zone parameters
    const wetZones = [];
    if (wet) {
      const numZones = 1 + Math.floor(Math.random() * 3);
      for (let z = 0; z < numZones; z++) {
        wetZones.push({
          r: 3 + Math.floor(Math.random() * (R - 6)),
          c: 3 + Math.floor(Math.random() * (C - 6)),
          radius: 2 + Math.random() * 5,
          intensity: 1.5 + Math.random() * 3,
        });
      }
    }

    // Simulate realistic perspective gradient:
    // Top rows appear cooler (farther from camera), bottom rows warmer.
    // Left edge is slightly cooler (camera angle). This mimics real IR images.
    const perspGradRow = 4 + Math.random() * 3;  // 4–7°C gradient top→bottom
    const perspGradCol = 1 + Math.random() * 2;  // 1–3°C gradient left→right

    const grid = Array.from({ length: R }, (_, r) =>
      Array.from({ length: C }, (_, c) => {
        // Base temp with perspective gradient (like real camera angle)
        const rowFrac = r / (R - 1);
        const colFrac = c / (C - 1);
        let t = base + rowFrac * perspGradRow + colFrac * perspGradCol;

        // Add scrap texture noise (irregular hot/cool patches)
        t += (Math.random() - 0.5) * 6;

        // Apply wet zone cooling
        for (const zone of wetZones) {
          const d = Math.sqrt((r - zone.r) ** 2 + (c - zone.c) ** 2);
          if (d < zone.radius) {
            t -= (zone.radius - d) * zone.intensity;
          }
        }

        // Sensor noise
        t += (Math.random() - 0.5) * 1.0;
        return parseFloat(t.toFixed(1));
      })
    );

    // Irregular warm edges (not a perfect rectangle — like real vessel images)
    // Only some edge cells are warmer, with random variation
    const wallHeat = 6 + Math.random() * 5;
    for (let r = 0; r < R; r++) {
      for (let c = 0; c < C; c++) {
        const edgeDist = Math.min(r, R - 1 - r, c, C - 1 - c);
        if (edgeDist < 2 && Math.random() > 0.3) {
          grid[r][c] += wallHeat * (Math.random() * 0.6 + 0.4);
          grid[r][c] = parseFloat(grid[r][c].toFixed(1));
        }
      }
    }

    return { grid, wet, wetZones };
  }

  // ════════════════════════════════════════════════════════════════════════
  // MAIN FEATURE EXTRACTION — called for every image/grid
  // ════════════════════════════════════════════════════════════════════════
  extractFeatures(grid) {
    const flat = grid.flat();
    const R = grid.length;
    const C = grid[0].length;

    // Basic statistics on raw grid
    const stats = this.computeStatistics(flat);

    // ── 2D Perspective detrending ─────────────────────────────────────
    // Camera views vessel from above at an angle: BOTH vertical (row)
    // and lateral (column) gradients exist. Fit a bilinear surface
    // and subtract it, leaving only LOCAL cold anomalies.
    const detrended = this.removePerspectiveGradient2D(grid);
    const detFlat = detrended.flat();
    const detStats = this.computeStatistics(detFlat);

    // ── Exclude outside-vessel black background ───────────────────────
    const roiMask = this.detectBackgroundMask(grid, stats);

    // ── Otsu's auto-threshold on detrended values ─────────────────────
    // Find the optimal split between "cold" and "warm" populations.
    // Also returns a bimodality score (0=unimodal, 1=strongly bimodal).
    const otsu = this.computeOtsuThreshold(detFlat);

    // Zone analysis (5×5 grid)
    const zoneAnalysis = this.analyzeZones(grid, 5);

    // Multi-scale analysis
    const multiScale = {
      fine: this.analyzeZones(grid, 8),
      medium: this.analyzeZones(grid, 5),
      coarse: this.analyzeZones(grid, 3),
    };

    // Gradient analysis
    const gradients = this.computeGradients(grid);

    // Cold cluster analysis on DETRENDED + ROI-masked grid
    // Uses Otsu threshold only when strongly bimodal, otherwise stricter fallback
    const coldThreshold = otsu.bimodality > 0.25
      ? otsu.threshold
      : detStats.mean - 1.5 * detStats.stdDev; // tighter fallback to reduce false positives
    const clusters = this.findColdClusters(detrended, detStats.mean, detStats.stdDev, roiMask, coldThreshold);

    // Texture analysis
    const texture = this.analyzeTexture(grid);

    // Temperature distribution
    const histogram = this.computeHistogram(flat, 20);

    // Vessel content indicator
    const contentIndicator = this.computeContentIndicator(grid, stats);

    // Moisture area percentage — uses Otsu or fallback threshold
    const moistureArea = this.computeMoistureArea(detrended, detStats, roiMask, coldThreshold);

    return {
      stats,
      detStats,
      otsu,  // NEW: { threshold, bimodality, classSeparation, coldClassMean, warmClassMean }
      zoneAnalysis,
      multiScale,
      gradients,
      clusters,
      texture,
      histogram,
      contentIndicator,
      moistureArea,
      tavg: zoneAnalysis.tavg,
      coldPixelCount: clusters.totalColdPixels,
      // scaledColdPixels = LARGEST SINGLE CLUSTER scaled to 400×400 equivalent
      scaledColdPixels: Math.round(clusters.largestCluster * (this.roiSize * this.roiSize / (R * C))),
      // largestClusterPct = largest cluster as % of total grid cells
      largestClusterPct: parseFloat(((clusters.largestCluster / (R * C)) * 100).toFixed(1)),
      // totalScaledPixels = all cold pixels combined
      totalScaledPixels: Math.round(clusters.totalColdPixels * (this.roiSize * this.roiSize / (R * C))),
      largestCluster: clusters.largestCluster,
      clusterCount: clusters.count,
      // NEW v4 features
      bimodalityScore: otsu.bimodality,
      otsuDeltaT: otsu.deltaT,   // ΔT between cold and warm class means
      largestCompactness: clusters.largestCompactness,
      largestDeltaT: clusters.largestDeltaT,
    };
  }

  // ════════════════════════════════════════════════════════════════════════
  // OTSU'S AUTOMATIC THRESHOLD — the single biggest v4 improvement
  // ════════════════════════════════════════════════════════════════════════
  // Finds the optimal threshold to split pixel values into two classes
  // (cold/warm) by maximizing inter-class variance. Returns the threshold
  // AND a bimodality score indicating how distinct the two populations are.
  //
  // Bimodality score:
  //   0.0 = perfectly unimodal (all one temperature → no moisture)
  //   0.3 = weakly bimodal (marginal)
  //   0.7+ = strongly bimodal (clear cold/warm separation → likely moisture)
  //
  // This replaces the fragile "mean - 0.8σ" threshold used everywhere in v3.
  computeOtsuThreshold(values) {
    const n = values.length;
    if (n === 0) return { threshold: 0, bimodality: 0, classSeparation: 0, coldClassMean: 0, warmClassMean: 0, deltaT: 0 };

    const sorted = [...values].sort((a, b) => a - b);
    const min = sorted[0];
    const max = sorted[n - 1];
    const range = max - min;

    // Edge case: no temperature variation at all
    if (range < 0.5) {
      return { threshold: min, bimodality: 0, classSeparation: 0, coldClassMean: min, warmClassMean: min, deltaT: 0 };
    }

    // Quantize into 256 bins for histogram
    const numBins = 256;
    const binWidth = range / numBins;
    const histogram = new Array(numBins).fill(0);
    for (let i = 0; i < n; i++) {
      const bin = Math.min(numBins - 1, Math.floor((values[i] - min) / binWidth));
      histogram[bin]++;
    }

    // Normalise histogram to probabilities
    const prob = histogram.map(h => h / n);

    // Compute cumulative sums and means for Otsu's method
    let bestThresholdBin = 0;
    let maxVariance = 0;

    // Total mean
    let totalMean = 0;
    for (let i = 0; i < numBins; i++) {
      totalMean += i * prob[i];
    }

    let w0 = 0;       // cumulative weight of class 0 (cold)
    let sum0 = 0;      // cumulative sum of class 0

    for (let t = 0; t < numBins - 1; t++) {
      w0 += prob[t];
      if (w0 === 0) continue;
      const w1 = 1 - w0;
      if (w1 === 0) break;

      sum0 += t * prob[t];
      const mean0 = sum0 / w0;
      const mean1 = (totalMean - sum0) / w1;

      // Inter-class variance
      const variance = w0 * w1 * (mean0 - mean1) ** 2;

      if (variance > maxVariance) {
        maxVariance = variance;
        bestThresholdBin = t;
      }
    }

    const threshold = min + (bestThresholdBin + 0.5) * binWidth;

    // Compute class statistics using the found threshold
    let coldSum = 0, coldCount = 0;
    let warmSum = 0, warmCount = 0;
    for (let i = 0; i < n; i++) {
      if (values[i] <= threshold) {
        coldSum += values[i];
        coldCount++;
      } else {
        warmSum += values[i];
        warmCount++;
      }
    }
    const coldClassMean = coldCount > 0 ? coldSum / coldCount : threshold;
    const warmClassMean = warmCount > 0 ? warmSum / warmCount : threshold;
    const deltaT = warmClassMean - coldClassMean;

    // Total variance — computed in TEMPERATURE units
    const totalMeanVal = values.reduce((a, b) => a + b, 0) / n;
    const totalVariance = values.reduce((s, v) => s + (v - totalMeanVal) ** 2, 0) / n;

    // BUG FIX (v4.1): maxVariance from Otsu loop is in BIN-INDEX² units (0-255 scale).
    // Must convert to temperature² units by multiplying by binWidth².
    // Without this, classSeparation was returning values like 13-26 instead of 0-1,
    // causing bimodality to display as 1307% or 2646%.
    const maxVarianceTemp = maxVariance * binWidth * binWidth;

    // Bimodality score = ratio of inter-class variance to total variance
    // Mathematically guaranteed to be in [0, 1] when units match.
    const classSeparation = totalVariance > 0 ? Math.min(1, maxVarianceTemp / totalVariance) : 0;

    // Additional bimodality metric: check that both classes have meaningful size
    // If one class has < 5% of pixels, it's not really bimodal (just outliers)
    const minClassFraction = Math.min(coldCount, warmCount) / n;
    const sizeBalance = Math.min(1, minClassFraction / 0.15); // 0→1, saturates at 15%

    // Combined bimodality: separation quality × size balance, capped at 1.0
    const bimodality = parseFloat(Math.min(1, classSeparation * sizeBalance).toFixed(4));

    return {
      threshold: parseFloat(threshold.toFixed(3)),
      bimodality,
      classSeparation: parseFloat(classSeparation.toFixed(4)),
      coldClassMean: parseFloat(coldClassMean.toFixed(2)),
      warmClassMean: parseFloat(warmClassMean.toFixed(2)),
      deltaT: parseFloat(deltaT.toFixed(2)),
      coldFraction: parseFloat((coldCount / n).toFixed(3)),
      warmFraction: parseFloat((warmCount / n).toFixed(3)),
    };
  }

  // ════════════════════════════════════════════════════════════════════════
  // 2D BILINEAR PERSPECTIVE DETRENDING — replaces row-median-only v3
  // ════════════════════════════════════════════════════════════════════════
  // Fits T(r,c) = a·r + b·c + d to the grid using least squares,
  // then subtracts this surface. This removes BOTH vertical (near/far)
  // and lateral (left/right) temperature gradients caused by the
  // elevated camera angle. Only LOCAL anomalies (blobs) survive.
  //
  // Why this is better than row-median:
  //   - Row-median fails if a moisture blob covers 50% of a row
  //     (the median shifts toward the blob, reducing its contrast)
  //   - Row-median ignores lateral gradients entirely
  //   - Bilinear fit is robust against individual outlier rows
  removePerspectiveGradient2D(grid) {
    const R = grid.length;
    const C = grid[0].length;
    const n = R * C;

    // Collect data points for least-squares fit: T = a*r + b*c + d
    // We use normalised coordinates (0-1) to avoid numerical issues
    let sumR = 0, sumC = 0, sumT = 0;
    let sumRR = 0, sumCC = 0, sumRC = 0;
    let sumRT = 0, sumCT = 0;

    for (let r = 0; r < R; r++) {
      const rn = r / (R - 1 || 1); // normalised 0→1
      for (let c = 0; c < C; c++) {
        const cn = c / (C - 1 || 1);
        const t = grid[r][c];
        sumR += rn;
        sumC += cn;
        sumT += t;
        sumRR += rn * rn;
        sumCC += cn * cn;
        sumRC += rn * cn;
        sumRT += rn * t;
        sumCT += cn * t;
      }
    }

    // Solve 3×3 normal equations: [sumRR, sumRC, sumR; sumRC, sumCC, sumC; sumR, sumC, n] × [a,b,d] = [sumRT, sumCT, sumT]
    // Using Cramer's rule for 3×3 system
    const A = [
      [sumRR, sumRC, sumR],
      [sumRC, sumCC, sumC],
      [sumR,  sumC,  n],
    ];
    const B = [sumRT, sumCT, sumT];

    const det3 = (m) =>
      m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
      m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
      m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);

    const detA = det3(A);

    // If matrix is singular (e.g., 1×1 grid), fall back to simple row-median
    if (Math.abs(detA) < 1e-10) {
      return grid.map(row => {
        const sorted = [...row].sort((a, b) => a - b);
        const median = sorted[Math.floor(sorted.length / 2)];
        return row.map(t => t - median);
      });
    }

    // Replace columns with B to solve via Cramer's rule
    const replaceCol = (mat, col, vec) =>
      mat.map((row, i) => row.map((v, j) => j === col ? vec[i] : v));

    const a = det3(replaceCol(A, 0, B)) / detA;  // row gradient
    const b = det3(replaceCol(A, 1, B)) / detA;  // column gradient
    const d = det3(replaceCol(A, 2, B)) / detA;  // offset

    // Subtract the fitted surface
    return grid.map((row, r) => {
      const rn = r / (R - 1 || 1);
      return row.map((t, c) => {
        const cn = c / (C - 1 || 1);
        const surface = a * rn + b * cn + d;
        return parseFloat((t - surface).toFixed(3));
      });
    });
  }

  // Legacy fallback — kept for getColdMask overlay rendering
  removePerspectiveGradient(grid) {
    return this.removePerspectiveGradient2D(grid);
  }

  detectBackgroundMask(grid, stats) {
    const bgThreshold = stats.q1 - 0.5 * stats.stdDev;
    const R = grid.length;
    const C = grid[0].length;
    const leftCol = Math.round(C * 0.20);
    const rightCol = Math.round(C * 0.86);

    return grid.map((row, r) =>
      row.map((t, c) => {
        // Enforce hard horizontal crop bounds: ignore anything outside 20% - 86% of width
        if (c < leftCol || c > rightCol) return false;
        return t > bgThreshold;
      })
    );
  }

  // ════════════════════════════════════════════════════════════════════════
  // MOISTURE AREA — uses Otsu or fallback threshold (not mean-0.8σ)
  // ════════════════════════════════════════════════════════════════════════
  computeMoistureArea(detrended, detStats, roiMask, coldThreshold) {
    let coldCount = 0, roiCount = 0;
    detrended.forEach((row, r) => row.forEach((v, c) => {
      if (roiMask[r][c]) {
        roiCount++;
        if (v < coldThreshold) coldCount++;
      }
    }));
    const pct = roiCount > 0 ? (coldCount / roiCount) * 100 : 0;
    return {
      percentage: parseFloat(pct.toFixed(1)),
      coldCells: coldCount,
      roiCells: roiCount,
    };
  }

  // ════════════════════════════════════════════════════════════════════════
  // STATISTICS
  // ════════════════════════════════════════════════════════════════════════
  computeStatistics(values) {
    const n = values.length;
    if (n === 0) return { min: 0, max: 0, mean: 0, median: 0, stdDev: 0, range: 0, q1: 0, q3: 0, iqr: 0, skewness: 0, kurtosis: 0, cv: 0 };
    const sorted = [...values].sort((a, b) => a - b);
    const mean = values.reduce((a, b) => a + b, 0) / n;
    const variance = values.reduce((sum, v) => sum + (v - mean) ** 2, 0) / n;
    const stdDev = Math.sqrt(variance);

    // Guard against zero stdDev (perfectly uniform grid)
    const safeStd = stdDev || 1;

    // Skewness
    const skewness = values.reduce((sum, v) => sum + ((v - mean) / safeStd) ** 3, 0) / n;

    // Kurtosis (excess)
    const kurtosis = values.reduce((sum, v) => sum + ((v - mean) / safeStd) ** 4, 0) / n - 3;

    return {
      min: sorted[0],
      max: sorted[n - 1],
      mean: parseFloat(mean.toFixed(2)),
      median: sorted[Math.floor(n / 2)],
      stdDev: parseFloat(stdDev.toFixed(2)),
      range: parseFloat((sorted[n - 1] - sorted[0]).toFixed(2)),
      q1: sorted[Math.floor(n * 0.25)],
      q3: sorted[Math.floor(n * 0.75)],
      iqr: parseFloat((sorted[Math.floor(n * 0.75)] - sorted[Math.floor(n * 0.25)]).toFixed(2)),
      skewness: parseFloat(skewness.toFixed(3)),
      kurtosis: parseFloat(kurtosis.toFixed(3)),
      cv: mean !== 0 ? parseFloat((stdDev / Math.abs(mean) * 100).toFixed(2)) : 0,
    };
  }

  // ════════════════════════════════════════════════════════════════════════
  // ZONE-BASED ANALYSIS (e-Sanket algorithm)
  // ════════════════════════════════════════════════════════════════════════
  analyzeZones(grid, zoneCount) {
    const R = grid.length;
    const C = grid[0].length;
    const zoneH = Math.max(1, Math.floor(R / zoneCount));
    const zoneW = Math.max(1, Math.floor(C / zoneCount));
    const zoneMins = [];
    const zoneMaxs = [];
    const zoneMeans = [];

    for (let zr = 0; zr < zoneCount; zr++) {
      for (let zc = 0; zc < zoneCount; zc++) {
        const vals = [];
        for (let r = zr * zoneH; r < Math.min((zr + 1) * zoneH, R); r++) {
          for (let c = zc * zoneW; c < Math.min((zc + 1) * zoneW, C); c++) {
            vals.push(grid[r][c]);
          }
        }
        if (vals.length) {
          zoneMins.push(Math.min(...vals));
          zoneMaxs.push(Math.max(...vals));
          zoneMeans.push(vals.reduce((a, b) => a + b, 0) / vals.length);
        }
      }
    }

    if (zoneMins.length === 0) {
      return { tavg: 0, zoneMins: [], zoneMaxs: [], zoneMeans: [], minRange: 0, meanRange: 0, uniformity: 1, zoneCount };
    }

    const tavg = zoneMins.reduce((a, b) => a + b, 0) / zoneMins.length;
    const minRange = Math.max(...zoneMins) - Math.min(...zoneMins);
    const meanRange = Math.max(...zoneMeans) - Math.min(...zoneMeans);

    return {
      tavg: parseFloat(tavg.toFixed(2)),
      zoneMins,
      zoneMaxs,
      zoneMeans,
      minRange: parseFloat(minRange.toFixed(2)),
      meanRange: parseFloat(meanRange.toFixed(2)),
      uniformity: parseFloat((1 - minRange / (Math.abs(tavg) || 1)).toFixed(3)),
      zoneCount,
    };
  }

  // ════════════════════════════════════════════════════════════════════════
  // GRADIENT ANALYSIS
  // ════════════════════════════════════════════════════════════════════════
  computeGradients(grid) {
    const R = grid.length;
    const C = grid[0].length;
    let totalMag = 0;
    let maxMag = 0;
    let gradCount = 0;
    const directions = { N: 0, S: 0, E: 0, W: 0 };

    for (let r = 1; r < R - 1; r++) {
      for (let c = 1; c < C - 1; c++) {
        const gx = grid[r][c + 1] - grid[r][c - 1];
        const gy = grid[r + 1][c] - grid[r - 1][c];
        const mag = Math.sqrt(gx * gx + gy * gy);
        totalMag += mag;
        maxMag = Math.max(maxMag, mag);
        gradCount++;

        if (Math.abs(gx) > Math.abs(gy)) {
          directions[gx > 0 ? 'E' : 'W']++;
        } else {
          directions[gy > 0 ? 'S' : 'N']++;
        }
      }
    }

    if (gradCount === 0) {
      return { meanMagnitude: 0, maxMagnitude: 0, dominantDirection: 'N', directionalBias: 0 };
    }

    return {
      meanMagnitude: parseFloat((totalMag / gradCount).toFixed(3)),
      maxMagnitude: parseFloat(maxMag.toFixed(3)),
      dominantDirection: Object.entries(directions).sort((a, b) => b[1] - a[1])[0][0],
      directionalBias: parseFloat((Math.max(...Object.values(directions)) / gradCount).toFixed(3)),
    };
  }

  // ════════════════════════════════════════════════════════════════════════
  // COLD CLUSTER ANALYSIS — v4: compactness + ΔT + Otsu threshold
  // ════════════════════════════════════════════════════════════════════════
  // Now accepts an explicit coldThreshold (from Otsu) instead of computing
  // its own mean - 0.8σ. Also computes cluster compactness and ΔT.
  //
  // Compactness = 4π·area / perimeter²
  //   1.0 = perfect circle (most compact possible)
  //   0.3–0.8 = blobby (moisture signature)
  //   0.05–0.15 = long thin strip (perspective band artifact)
  //   Very irregular = reflection artifact
  //
  // ΔT = warm class mean - cluster average temp (on detrended grid)
  //   >2°C = significant (per ASTM E1934)
  //   >5°C = strong moisture signal
  findColdClusters(grid, meanTemp, stdDev, roiMask = null, coldThreshold = null) {
    const R = grid.length;
    const C = grid[0].length;

    // Use provided threshold or fall back to mean - 1.0σ
    const threshold = coldThreshold ?? (meanTemp - 1.0 * (stdDev || 1));

    const visited = Array.from({ length: R }, () => new Array(C).fill(false));
    const inROI = (r, c) => !roiMask || roiMask[r][c];
    const isCold = (r, c) => inROI(r, c) && grid[r][c] < threshold;
    const clusters = [];
    let totalColdPixels = 0;

    // Warm class mean for ΔT computation
    let warmSum = 0, warmCount = 0;
    for (let r = 0; r < R; r++) {
      for (let c = 0; c < C; c++) {
        if (inROI(r, c) && grid[r][c] >= threshold) {
          warmSum += grid[r][c];
          warmCount++;
        }
      }
    }
    const warmMean = warmCount > 0 ? warmSum / warmCount : meanTemp;

    for (let r = 0; r < R; r++) {
      for (let c = 0; c < C; c++) {
        if (!visited[r][c] && isCold(r, c)) {
          const cluster = [];
          const queue = [[r, c]];
          visited[r][c] = true;

          // Track boundary pixels for perimeter computation
          let perimeterCount = 0;

          while (queue.length > 0) {
            const [cr, cc] = queue.shift();
            cluster.push({ r: cr, c: cc, temp: grid[cr][cc] });

            // Count boundary edges (4-connected neighbours that are NOT cold)
            let isBoundary = false;
            for (const [dr, dc] of [[0,1],[0,-1],[1,0],[-1,0]]) {
              const nr = cr+dr, nc = cc+dc;
              if (nr < 0 || nr >= R || nc < 0 || nc >= C || !isCold(nr, nc)) {
                isBoundary = true;
              } else if (!visited[nr][nc]) {
                visited[nr][nc] = true;
                queue.push([nr, nc]);
              }
            }
            if (isBoundary) perimeterCount++;
          }

          // Minimum cluster size: 20 cells
          // Small clusters (< 20 cells) are almost always noise, single-pixel decode
          // artifacts on the 8-bit IR colormap, or minor reflections, NOT real moisture.
          // Real moisture puddles on a scrap vessel cover at least a few pixels visibly.
          if (cluster.length >= 20) {
            const area = cluster.length;
            const avgTemp = cluster.reduce((s,p) => s+p.temp, 0) / area;
            const coldnessScore = Math.min(3, (meanTemp - avgTemp) / (stdDev || 1));

            // Width-span check
            const cols = cluster.map(p => p.c);
            const rows = cluster.map(p => p.r);
            const widthSpan = (Math.max(...cols) - Math.min(...cols) + 1) / C;
            const heightSpan = (Math.max(...rows) - Math.min(...rows) + 1) / R;

            // Compactness = 4π·area / perimeter²
            // Perimeter = number of boundary pixels (minimum 1 to avoid division by zero)
            const perimeter = Math.max(1, perimeterCount);
            const compactness = (4 * Math.PI * area) / (perimeter * perimeter);

            // ΔT from warm class mean
            const deltaT = warmMean - avgTemp;

            clusters.push({
              size: area,
              avgTemp: parseFloat(avgTemp.toFixed(2)),
              minTemp: Math.min(...cluster.map(p => p.temp)),
              coldnessScore: parseFloat(coldnessScore.toFixed(3)),
              widthSpan: parseFloat(widthSpan.toFixed(3)),
              heightSpan: parseFloat(heightSpan.toFixed(3)),
              compactness: parseFloat(Math.min(1, compactness).toFixed(3)), // cap at 1.0
              deltaT: parseFloat(deltaT.toFixed(2)),
              perimeter,
              centroidR: Math.round(cluster.reduce((s,p) => s+p.r, 0) / area),
              centroidC: Math.round(cluster.reduce((s,p) => s+p.c, 0) / area),
            });
            totalColdPixels += area;
          }
        }
      }
    }

    clusters.sort((a, b) => b.size - a.size);
    const avgColdness = clusters.length > 0
      ? clusters.reduce((s, cl) => s + cl.coldnessScore, 0) / clusters.length : 0;

    // Perspective band ratio
    const bandPixels = clusters.filter(cl => cl.widthSpan > 0.80 && cl.compactness < 0.15)
      .reduce((s,cl) => s+cl.size, 0);
    const perspectiveBandRatio = totalColdPixels > 0 ? bandPixels / totalColdPixels : 0;

    return {
      count: clusters.length,
      clusters: clusters.slice(0, 10),
      totalColdPixels,
      largestCluster: clusters.length > 0 ? clusters[0].size : 0,
      largestCompactness: clusters.length > 0 ? clusters[0].compactness : 0,
      largestDeltaT: clusters.length > 0 ? clusters[0].deltaT : 0,
      avgColdnessScore: parseFloat(avgColdness.toFixed(3)),
      perspectiveBandRatio: parseFloat(perspectiveBandRatio.toFixed(3)),
      warmClassMean: parseFloat(warmMean.toFixed(2)),
      coldThresholdUsed: parseFloat(threshold.toFixed(3)),
    };
  }

  // ════════════════════════════════════════════════════════════════════════
  // TEXTURE ANALYSIS
  // ════════════════════════════════════════════════════════════════════════
  analyzeTexture(grid) {
    const R = grid.length;
    const C = grid[0].length;
    let smoothCount = 0;
    let sharpCount = 0;
    let totalContrast = 0;
    let count = 0;

    for (let r = 1; r < R - 1; r++) {
      for (let c = 1; c < C - 1; c++) {
        const center = grid[r][c];
        const neighbors = [
          grid[r - 1][c], grid[r + 1][c],
          grid[r][c - 1], grid[r][c + 1],
        ];
        const avgNeighbor = neighbors.reduce((a, b) => a + b, 0) / 4;
        const contrast = Math.abs(center - avgNeighbor);
        totalContrast += contrast;
        count++;

        if (contrast < 1.5) smoothCount++;
        else if (contrast > 4) sharpCount++;
      }
    }

    if (count === 0) {
      return { avgContrast: 0, smoothRatio: 0, sharpRatio: 0, moistureLikelihood: 0, textureType: 'UNKNOWN' };
    }

    const avgContrast = totalContrast / count;
    const smoothRatio = smoothCount / count;
    const sharpRatio = sharpCount / count;
    const moistureLikelihood = smoothRatio / (smoothRatio + sharpRatio + 0.001);

    return {
      avgContrast: parseFloat(avgContrast.toFixed(3)),
      smoothRatio: parseFloat(smoothRatio.toFixed(3)),
      sharpRatio: parseFloat(sharpRatio.toFixed(3)),
      moistureLikelihood: parseFloat(moistureLikelihood.toFixed(3)),
      textureType: moistureLikelihood > 0.6 ? 'DIFFUSE' : moistureLikelihood > 0.4 ? 'MIXED' : 'SHARP',
    };
  }

  // ════════════════════════════════════════════════════════════════════════
  // HISTOGRAM
  // ════════════════════════════════════════════════════════════════════════
  computeHistogram(values, bins = 20) {
    const min = Math.min(...values);
    const max = Math.max(...values);
    const binWidth = (max - min) / bins || 1;
    const histogram = new Array(bins).fill(0);

    values.forEach(v => {
      const bin = Math.min(bins - 1, Math.floor((v - min) / binWidth));
      histogram[bin]++;
    });

    return {
      bins: histogram,
      binWidth: parseFloat(binWidth.toFixed(2)),
      min: parseFloat(min.toFixed(1)),
      max: parseFloat(max.toFixed(1)),
    };
  }

  // ════════════════════════════════════════════════════════════════════════
  // IR COLORMAP DECODE + HEAT COLOR
  // ════════════════════════════════════════════════════════════════════════
  getHeatColor(temp, minT, maxT) {
    const t = Math.max(0, Math.min(1, (temp - minT) / (maxT - minT) || 0));
    const stops = [
      [0.00, 0, 0, 12],
      [0.12, 28, 12, 80],
      [0.25, 72, 12, 140],
      [0.37, 130, 20, 150],
      [0.50, 180, 40, 120],
      [0.62, 210, 70, 60],
      [0.75, 240, 120, 15],
      [0.87, 252, 180, 20],
      [1.00, 252, 250, 80],
    ];
    let i = 0;
    while (i < stops.length - 2 && t > stops[i + 1][0]) i++;
    const [t0, r0, g0, b0] = stops[i];
    const [t1, r1, g1, b1] = stops[i + 1];
    const f = (t - t0) / (t1 - t0);
    return `rgb(${Math.round(r0 + f * (r1 - r0))},${Math.round(g0 + f * (g1 - g0))},${Math.round(b0 + f * (b1 - b0))})`;
  }

  // Convert IR camera image (ironbow colormap) RGB → temperature estimate
  decodeIRColor(r, g, b) {
    const rf = r / 255, gf = g / 255, bf = b / 255;
    const coldIndicator = bf * (1 - rf);
    const hotness = Math.max(0, Math.min(1,
      rf * 0.45 + gf * 0.55 - coldIndicator * 0.50
    ));
    return parseFloat((10 + hotness * 45).toFixed(1));
  }

  // ════════════════════════════════════════════════════════════════════════
  // ROI DETECTION (vessel interior via flood-fill)
  // ════════════════════════════════════════════════════════════════════════
  detectVesselROI(grid) {
    const R = grid.length, C = grid[0].length;
    const flat = grid.flat();
    const mean = flat.reduce((a, b) => a + b, 0) / flat.length;
    const stdDev = Math.sqrt(flat.reduce((s, v) => s + (v - mean) ** 2, 0) / flat.length);
    const wallThreshold = mean + (stdDev || 1) * 0.75;
    const isWall = grid.map(row => row.map(t => t >= wallThreshold));

    const outside = Array.from({ length: R }, () => new Array(C).fill(false));
    const queue = [];
    for (let r = 0; r < R; r++) {
      for (let c = 0; c < C; c++) {
        if ((r === 0 || r === R - 1 || c === 0 || c === C - 1) && !isWall[r][c] && !outside[r][c]) {
          outside[r][c] = true;
          queue.push([r, c]);
        }
      }
    }
    while (queue.length) {
      const [r, c] = queue.shift();
      for (const [dr, dc] of [[0, 1], [0, -1], [1, 0], [-1, 0]]) {
        const nr = r + dr, nc = c + dc;
        if (nr >= 0 && nr < R && nc >= 0 && nc < C && !outside[nr][nc] && !isWall[nr][nc]) {
          outside[nr][nc] = true;
          queue.push([nr, nc]);
        }
      }
    }

    return grid.map((row, r) => row.map((t, c) => !outside[r][c]));
  }

  applyROIMask(grid, roiMask) {
    const maxT = Math.max(...grid.flat());
    return grid.map((row, r) => row.map((t, c) => roiMask[r][c] ? t : maxT + 10));
  }

  // ════════════════════════════════════════════════════════════════════════
  // COLD MASK — for overlay rendering (uses Otsu threshold)
  // ════════════════════════════════════════════════════════════════════════
  getColdMask(grid) {
    const detrended = this.removePerspectiveGradient2D(grid);
    const flat = detrended.flat();
    const otsu = this.computeOtsuThreshold(flat);

    // If strongly bimodal, use Otsu threshold; otherwise use tighter mean - 1.5σ
    const mean = flat.reduce((a, b) => a + b, 0) / flat.length;
    const variance = flat.reduce((s, v) => s + (v - mean) ** 2, 0) / flat.length;
    const stdDev = Math.sqrt(variance);

    const threshold = otsu.bimodality > 0.25
      ? otsu.threshold
      : mean - 1.5 * stdDev;

    return detrended.map(row => row.map(t => t < threshold));
  }

  // ════════════════════════════════════════════════════════════════════════
  // CONTENT INDICATOR — is the vessel empty or has scrap?
  // ════════════════════════════════════════════════════════════════════════
  computeContentIndicator(grid, stats) {
    if (stats.range < 3.0) return 0.02;  // Very uniform = definitely empty
    if (stats.stdDev < 1.0) return 0.05;  // Near-uniform = likely empty
    if (stats.range < 5.0) return 0.10;  // Low variation = probably empty/light load
    if (stats.stdDev < 1.5) return 0.12;

    const R = grid.length, C = grid[0].length;
    const rH = Math.floor(R / 2), cH = Math.floor(C / 2);
    const quadMeans = [
      this._quadMean(grid, 0, rH, 0, cH),
      this._quadMean(grid, 0, rH, cH, C),
      this._quadMean(grid, rH, R, 0, cH),
      this._quadMean(grid, rH, R, cH, C),
    ];
    const quadRange = Math.max(...quadMeans) - Math.min(...quadMeans);
    const spatialScore = Math.min(1, quadRange / 6);
    const rangeScore = Math.min(1, stats.range / 15);
    const stdScore = Math.min(1, stats.stdDev / 3.5);

    return parseFloat(Math.min(1, (spatialScore * 0.4 + rangeScore * 0.35 + stdScore * 0.25)).toFixed(3));
  }

  _quadMean(grid, r0, r1, c0, c1) {
    let sum = 0, count = 0;
    for (let r = r0; r < r1; r++)
      for (let c = c0; c < c1; c++) { sum += grid[r][c]; count++; }
    return count ? sum / count : 0;
  }

  // ════════════════════════════════════════════════════════════════════════
  // CSV TEMPERATURE GRID INPUT — for future integration with camera system
  // ════════════════════════════════════════════════════════════════════════
  // Parses a CSV string of temperature values into a 2D grid.
  // Expected format: rows separated by newlines, columns by commas.
  // Each cell is a temperature in °C (e.g., "25.3,26.1,24.8,...\n25.1,...")
  //
  // This bypasses the lossy RGB→temperature decode entirely,
  // giving us the actual radiometric data from the camera.
  parseCSVGrid(csvString) {
    const lines = csvString.trim().split(/\r?\n/);
    const grid = [];
    for (const line of lines) {
      if (!line.trim()) continue;
      const row = line.split(',').map(cell => {
        const val = parseFloat(cell.trim());
        return isNaN(val) ? 0 : val;
      });
      if (row.length > 0) grid.push(row);
    }
    if (grid.length === 0) return null;

    // Ensure all rows have the same length (pad or trim)
    const maxCols = Math.max(...grid.map(r => r.length));
    for (const row of grid) {
      while (row.length < maxCols) row.push(row[row.length - 1] || 0);
    }

    return grid;
  }
}
