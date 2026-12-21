/**
 * 背部外輪廓擷取模組（Dorsal Contour Extractor）
 * 結合 MediaPipe Pose Landmarks 與 Person Segmentation Mask，
 * 沿「髖→肩」中軸法線方向（向背部外側）精準追蹤背部曲線，
 * 針對合身衣著優化去噪與四關鍵點（薦骨 S、腰椎 L、胸椎 T、頸胸 C）抽取。
 */

/**
 * 將 Float32Array 人物遮罩在指定歸一化座標 (nx, ny) 進行雙線性內插取樣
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

/**
 * 一維中值濾波（抗頭髮/邊緣突波雜訊）
 */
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

/**
 * 移動平均平滑（保留真實腰椎/胸椎曲度，同時消除鋸齒）
 */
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
 * 從人物遮罩擷取背部外輪廓曲線
 * @param {object} params
 * @param {Float32Array} params.maskData - 0..1 人物機率遮罩
 * @param {number} params.maskWidth
 * @param {number} params.maskHeight
 * @param {{x:number, y:number}} params.hip - 歸一化影像座標 (0..1)
 * @param {{x:number, y:number}} params.shoulder - 歸一化影像座標 (0..1)
 * @param {number} params.facingDir - +1 表示面朝右，-1 表示面朝左
 * @param {number} [params.aspectRatio=1] - 影像寬高比 (width / height)，確保法線垂直於真實幾何
 * @returns {{
 *   points: Array<{x:number, y:number, t:number}>,
 *   controlPoints: { sacrum: {x:number,y:number}, lumbar: {x:number,y:number}, thoracic: {x:number,y:number}, cervical: {x:number,y:number} },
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

  // 轉換到等比例空間（以影像高度為基準，x 乘上 aspectRatio）
  const toIso = (p) => ({ x: p.x * aspectRatio, y: p.y });
  const fromIso = (p) => ({ x: p.x / aspectRatio, y: p.y });

  const hIso = toIso(hip);
  const sIso = toIso(shoulder);
  const chordX = sIso.x - hIso.x;
  const chordY = sIso.y - hIso.y;
  const chordLen = Math.hypot(chordX, chordY);

  if (chordLen < 0.04) return null;

  // 單位切線向量 u（由髖指向肩，影像空間 y 向下）
  const ux = chordX / chordLen;
  const uy = chordY / chordLen;

  // 計算指向背部外側（dorsal）的單位法線向量：
  // 影像空間 y 向下；在等比例空間中，兩條垂直線分別為 (uy, -ux) 與 (-uy, ux)
  // 若面朝右 (facingDir = +1)：直立時 u=(0,-1)，背在左側 (-1, 0)，對應 (uy, -ux) = (-1, 0)
  // 若面朝左 (facingDir = -1)：直立時 u=(0,-1)，背在右側 (+1, 0)，對應 (-uy, ux) = (+1, 0)
  // 驗證前彎 90°（面朝右）：u=(1, 0)，背在上方 (0, -1)，對應 (uy, -ux) = (0, -1) -> 正確！
  // 驗證前彎 90°（面朝左）：u=(-1, 0)，背在上方 (0, -1)，對應 (-uy, ux) = (0, -1) -> 正確！
  const nx = facingDir >= 0 ? uy : -uy;
  const ny = facingDir >= 0 ? -ux : ux;

  const numStations = 25;
  const tStart = -0.05;
  const tEnd = 0.98;
  const threshold = 0.48;

  // 沿法線掃描範圍（相對於軀幹弦長）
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

    // 從內側往背部外側尋找「連續前景的最後邊界」，避免零星背景雜訊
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
        // 離開人物邊界連續 2 步後即鎖定精準亞像素交界
        if (consecutiveOutside >= 2) {
          // 細微亞像素內插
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

  // 線性填補少數遺漏站點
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

  // 中值濾波 + 平滑濾波（合身衣著下精準還原腰椎平直/圓弧/前凸凹陷）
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

  // 抽出四個核心解剖控制點：薦骨 S(idx=2), 腰椎 L(idx=9), 胸椎 T(idx=17), 頸胸 C(idx=23)
  const pickPoint = (idx) => ({ x: points[idx].x, y: points[idx].y });
  const controlPoints = {
    sacrum: pickPoint(2),
    lumbar: pickPoint(9),
    thoracic: pickPoint(17),
    cervical: pickPoint(23),
  };

  let quality = 'good';
  if (coverageRatio < 0.7) quality = 'low';
  else if (coverageRatio < 0.88) quality = 'fair';

  return {
    points,
    controlPoints,
    quality,
    coverageRatio,
  };
}

/**
 * 當無法取得遮罩時的備援預設 4 點（供定格手動拖曳微調初始化使用）
 */
export function buildFallbackControlPoints(hip, shoulder, facingDir, aspectRatio = 1) {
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
    sacrum: makePt(0.05, 0.14),
    lumbar: makePt(0.36, 0.18),
    thoracic: makePt(0.7, 0.18),
    cervical: makePt(0.95, 0.1),
  };
}
