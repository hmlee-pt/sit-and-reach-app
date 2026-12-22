/**
 * 背部外輪廓擷取模組（Dorsal Contour Extractor）
 * 結合 MediaPipe Pose Landmarks 與 Person Segmentation Mask，
 * 沿「髖→肩」中軸法線方向（向背部外側）精準追蹤背部曲線，
 * 抽出肩關節與髖關節之間的 4 個等距背部節點：下腰、上腰、中背、上背。
 */

export function sampleMaskBilinear(maskData, width, height, nx, ny) {
  if (!maskData || width <= 0 || height <= 0) return 0;
  if (nx < 0 || nx > 1 || ny < 0 || ny > 1) return 0;

  const fx = nx * (width - 1);
  const fy = ny * (height - 1);
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const x1 = Math.min(x0 + 1, width - 1);
  const y1 = Math.min(y0 + 1, height - 1);
  const dx = fx - x0;
  const dy = fy - y0;

  const v00 = maskData[y0 * width + x0] ?? 0;
  const v10 = maskData[y0 * width + x1] ?? 0;
  const v01 = maskData[y1 * width + x0] ?? 0;
  const v11 = maskData[y1 * width + x1] ?? 0;

  const top = v00 * (1 - dx) + v10 * dx;
  const bottom = v01 * (1 - dx) + v11 * dx;
  return top * (1 - dy) + bottom * dy;
}

function medianFilter(values, radius = 1) {
  const out = new Array(values.length);
  for (let i = 0; i < values.length; i++) {
    const win = [];
    for (let k = -radius; k <= radius; k++) {
      const idx = Math.max(0, Math.min(values.length - 1, i + k));
      win.push(values[idx]);
    }
    win.sort((a, b) => a - b);
    out[i] = win[Math.floor(win.length / 2)];
  }
  return out;
}

function smoothArray(values, radius = 2) {
  const out = new Array(values.length);
  for (let i = 0; i < values.length; i++) {
    let sum = 0;
    let count = 0;
    for (let k = -radius; k <= radius; k++) {
      const idx = i + k;
      if (idx >= 0 && idx < values.length) {
        sum += values[idx];
        count++;
      }
    }
    out[i] = count > 0 ? sum / count : values[i];
  }
  return out;
}

/**
 * 從人物遮罩擷取背部外輪廓曲線與肩髖之間 4 個背部控制點
 * @returns {{
 *   points: Array<{x:number, y:number, t:number}>,
 *   trunkPoints: { lowLumbar:{x,y}, upperLumbar:{x,y}, midBack:{x,y}, upperBack:{x,y} },
 *   quality: 'good' | 'fair' | 'low',
 *   coverageRatio: number
 * } | null}
 */
export function extractDorsalContour({
  maskData,
  maskWidth,
  maskHeight,
  hip,
  shoulder,
  facingDir,
  aspectRatio = 1,
}) {
  if (!maskData || !hip || !shoulder || maskWidth < 8 || maskHeight < 8) {
    return null;
  }

  const toIso = (p) => ({ x: p.x * aspectRatio, y: p.y });
  const fromIso = (p) => ({ x: p.x / aspectRatio, y: p.y });

  const hIso = toIso(hip);
  const sIso = toIso(shoulder);
  const chordX = sIso.x - hIso.x;
  const chordY = sIso.y - hIso.y;
  const chordLen = Math.hypot(chordX, chordY);

  if (chordLen < 0.04) return null;

  const ux = chordX / chordLen;
  const uy = chordY / chordLen;

  // 指向背部外側（dorsal）的單位法線向量（自動適配朝右 +1 與朝左 -1）
  const nx = facingDir >= 0 ? uy : -uy;
  const ny = facingDir >= 0 ? -ux : ux;

  const numStations = 25;
  const tStart = -0.04;
  const tEnd = 0.96;
  const threshold = 0.48;

  const minOffset = -0.18 * chordLen;
  const maxOffset = 0.65 * chordLen;
  const numSteps = 44;
  const stepSize = (maxOffset - minOffset) / numSteps;

  const rawOffsets = new Array(numStations).fill(null);
  const stationTs = new Array(numStations);
  let validCount = 0;

  for (let i = 0; i < numStations; i++) {
    const t = tStart + (tEnd - tStart) * (i / (numStations - 1));
    stationTs[i] = t;
    const baseX = hIso.x + t * chordX;
    const baseY = hIso.y + t * chordY;

    let insideBody = false;
    let lastInsideOffset = null;
    let consecutiveOutside = 0;

    for (let step = 0; step <= numSteps; step++) {
      const d = minOffset + step * stepSize;
      const isoX = baseX + d * nx;
      const isoY = baseY + d * ny;
      const pNorm = fromIso({ x: isoX, y: isoY });
      const prob = sampleMaskBilinear(maskData, maskWidth, maskHeight, pNorm.x, pNorm.y);

      if (prob >= threshold) {
        insideBody = true;
        lastInsideOffset = d;
        consecutiveOutside = 0;
      } else if (insideBody) {
        consecutiveOutside++;
        if (consecutiveOutside >= 2) {
          const prevD = lastInsideOffset;
          const prevP = fromIso({ x: baseX + prevD * nx, y: baseY + prevD * ny });
          const nextD = prevD + stepSize;
          const nextP = fromIso({ x: baseX + nextD * nx, y: baseY + nextD * ny });
          const p1 = sampleMaskBilinear(maskData, maskWidth, maskHeight, prevP.x, prevP.y);
          const p2 = sampleMaskBilinear(maskData, maskWidth, maskHeight, nextP.x, nextP.y);
          const frac = p1 !== p2 ? Math.max(0, Math.min(1, (p1 - threshold) / (p1 - p2))) : 0.5;
          lastInsideOffset = prevD + frac * stepSize;
          break;
        }
      }
    }

    if (lastInsideOffset !== null) {
      rawOffsets[i] = lastInsideOffset;
      validCount++;
    }
  }

  const coverageRatio = validCount / numStations;
  if (validCount < 8) {
    return null;
  }

  const filledOffsets = [...rawOffsets];
  for (let i = 0; i < numStations; i++) {
    if (filledOffsets[i] !== null) continue;
    let left = i - 1;
    while (left >= 0 && filledOffsets[left] === null) left--;
    let right = i + 1;
    while (right < numStations && filledOffsets[right] === null) right++;
    if (left >= 0 && right < numStations) {
      const ratio = (i - left) / (right - left);
      filledOffsets[i] = filledOffsets[left] * (1 - ratio) + filledOffsets[right] * ratio;
    } else if (left >= 0) {
      filledOffsets[i] = filledOffsets[left];
    } else if (right < numStations) {
      filledOffsets[i] = filledOffsets[right];
    } else {
      filledOffsets[i] = 0.1 * chordLen;
    }
  }

  const denoised = smoothArray(medianFilter(filledOffsets, 1), 2);

  const points = denoised.map((d, i) => {
    const t = stationTs[i];
    const isoX = hIso.x + t * chordX + d * nx;
    const isoY = hIso.y + t * chordY + d * ny;
    const norm = fromIso({ x: isoX, y: isoY });
    return {
      x: Math.max(0, Math.min(1, norm.x)),
      y: Math.max(0, Math.min(1, norm.y)),
      t,
    };
  });

  // 抽出肩與髖之間 4 個背部節點（由下而上）：下腰(idx=3)、上腰(idx=9)、中背(idx=16)、上背(idx=22)
  const pickPoint = (idx) => ({ x: points[idx].x, y: points[idx].y });
  const trunkPoints = {
    lowLumbar: pickPoint(3),
    upperLumbar: pickPoint(9),
    midBack: pickPoint(16),
    upperBack: pickPoint(22),
  };

  let quality = 'good';
  if (coverageRatio < 0.7) quality = 'low';
  else if (coverageRatio < 0.88) quality = 'fair';

  return {
    points,
    trunkPoints,
    quality,
    coverageRatio,
  };
}

/**
 * 當無法取得遮罩時的備援肩髖間 4 個背部控制點
 */
export function buildFallbackTrunkPoints(hip, shoulder, facingDir, aspectRatio = 1) {
  const toIso = (p) => ({ x: p.x * aspectRatio, y: p.y });
  const fromIso = (p) => ({ x: p.x / aspectRatio, y: p.y });

  const hIso = toIso(hip);
  const sIso = toIso(shoulder);
  const dx = sIso.x - hIso.x;
  const dy = sIso.y - hIso.y;
  const len = Math.hypot(dx, dy) || 0.2;
  const ux = dx / len;
  const uy = dy / len;
  const nx = facingDir >= 0 ? uy : -uy;
  const ny = facingDir >= 0 ? -ux : ux;

  const makePt = (t, dorsalOffset) => {
    const p = fromIso({
      x: hIso.x + t * dx + dorsalOffset * len * nx,
      y: hIso.y + t * dy + dorsalOffset * len * ny,
    });
    return { x: Math.max(0, Math.min(1, p.x)), y: Math.max(0, Math.min(1, p.y)) };
  };

  return {
    lowLumbar: makePt(0.12, 0.15),
    upperLumbar: makePt(0.38, 0.19),
    midBack: makePt(0.64, 0.19),
    upperBack: makePt(0.88, 0.13),
  };
}
