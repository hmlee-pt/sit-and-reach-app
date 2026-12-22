/**
 * 坐姿體前屈（Type A–H）核心生物力學特徵提取與分類引擎（v6）
 * 純函式設計，100% 於手機瀏覽器本機運算，零網路請求。
 *
 * v6 更新重點：
 * 1. 多特徵加權面向判斷（雙腿＋手臂＋鼻耳＋足部）＋ FacingDirectionStabilizer 遲滯防抖動，徹底消除「朝左／朝右」來回跳動。
 * 2. 移除會把腳尖推飛到空氣中的過度外推，改為「遮罩前景回吸（Snap-to-Foreground）」與人體合理足長範圍校準。
 * 3. 新增 unpadLandmarks() 與 cropPaddedMask()，支援橫向大畫面靜態偵測前自動加 10% 緩衝邊距，提升邊緣腳尖／指尖精準度。
 */

import { TYPE_ORDER, TYPES_DATA } from './types-data.js';
import { sampleMaskBilinear } from './contour.js';

export const LANDMARK = {
  NOSE: 0,
  LEFT_EAR: 7,
  RIGHT_EAR: 8,
  LEFT_SHOULDER: 11,
  RIGHT_SHOULDER: 12,
  LEFT_ELBOW: 13,
  RIGHT_ELBOW: 14,
  LEFT_WRIST: 15,
  RIGHT_WRIST: 16,
  LEFT_PINKY: 17,
  RIGHT_PINKY: 18,
  LEFT_INDEX: 19,
  RIGHT_INDEX: 20,
  LEFT_HIP: 23,
  RIGHT_HIP: 24,
  LEFT_KNEE: 25,
  RIGHT_KNEE: 26,
  LEFT_ANKLE: 27,
  RIGHT_ANKLE: 28,
  LEFT_HEEL: 29,
  RIGHT_HEEL: 30,
  LEFT_FOOT_INDEX: 31,
  RIGHT_FOOT_INDEX: 32,
};

const RAD_TO_DEG = 180 / Math.PI;
const DEG_TO_RAD = Math.PI / 180;

export const HEEL_TOE_ANATOMICAL_OFFSET_DEG = 16;
export const ANKLE_TOE_OFFSET_DEG = 6;
export const CALF_TIGHT_THRESHOLD_DEG = 116;

function clamp(val, min, max) {
  return Math.max(min, Math.min(max, val));
}

function angleBetweenDeg(ax, ay, bx, by) {
  const la = Math.hypot(ax, ay);
  const lb = Math.hypot(bx, by);
  if (la < 1e-6 || lb < 1e-6) return 0;
  const cos = clamp((ax * bx + ay * by) / (la * lb), -1, 1);
  return Math.acos(cos) * RAD_TO_DEG;
}

export function signedFlexionTurnDeg(ax, ay, bx, by) {
  const la = Math.hypot(ax, ay);
  const lb = Math.hypot(bx, by);
  if (la < 1e-6 || lb < 1e-6) return 0;
  const dot = ax * bx + ay * by;
  const cross = -(ax * by - ay * bx);
  return Math.atan2(cross, dot) * RAD_TO_DEG;
}

/**
 * 將補白緩衝畫布上偵測到的歸一化關鍵點座標精準還原至原圖座標系 (0..1)
 */
export function unpadLandmarks(landmarks, padInfo) {
  if (!Array.isArray(landmarks) || !padInfo) return landmarks;
  const { padX, padY, origW, origH, paddedW, paddedH } = padInfo;
  if (!origW || !origH || !paddedW || !paddedH) return landmarks;

  return landmarks.map((lm) => ({
    ...lm,
    x: clamp((lm.x * paddedW - padX) / origW, 0.002, 0.998),
    y: clamp((lm.y * paddedH - padY) / origH, 0.002, 0.998),
  }));
}

/**
 * 將補白緩衝畫布上產出的人物遮罩裁切回與原圖等比例對齊之遮罩陣列
 */
export function cropPaddedMask(maskData, maskW, maskH, padInfo) {
  if (!maskData || !padInfo || maskW < 4 || maskH < 4) {
    return { data: maskData, width: maskW, height: maskH };
  }
  const { padX, padY, origW, origH, paddedW, paddedH } = padInfo;
  if (!origW || !origH || !paddedW || !paddedH) {
    return { data: maskData, width: maskW, height: maskH };
  }

  const x0 = Math.max(0, Math.round((padX / paddedW) * maskW));
  const y0 = Math.max(0, Math.round((padY / paddedH) * maskH));
  const outW = Math.max(4, Math.min(maskW - x0, Math.round((origW / paddedW) * maskW)));
  const outH = Math.max(4, Math.min(maskH - y0, Math.round((origH / paddedH) * maskH)));

  const out = new Float32Array(outW * outH);
  for (let y = 0; y < outH; y++) {
    const srcRow = (y0 + y) * maskW + x0;
    const dstRow = y * outW;
    for (let x = 0; x < outW; x++) {
      out[dstRow + x] = maskData[srcRow + x];
    }
  }
  return { data: out, width: outW, height: outH };
}

/**
 * 判斷匯入照片是否旋轉了 ±90°（雙腿垂直），並回傳建議的順時針旋轉角度（0 / 90 / 270）
 */
export function suggestAutoRotationDeg(joints, aspectRatio = 1) {
  if (!joints?.hip || !joints?.ankle || !joints?.shoulder) return 0;
  const legDx = (joints.ankle.x - joints.hip.x) * aspectRatio;
  const legDy = joints.ankle.y - joints.hip.y;
  const legLen = Math.hypot(legDx, legDy);
  if (legLen < 0.05) return 0;

  const angleFromHorizontalDeg = Math.atan2(Math.abs(legDy), Math.abs(legDx)) * RAD_TO_DEG;
  if (angleFromHorizontalDeg <= 50) return 0;

  const trunkDx = (joints.shoulder.x - joints.hip.x) * aspectRatio;
  return trunkDx >= 0 ? 270 : 90;
}

/**
 * 四特徵加權投票判斷受測者面向（+1 朝右，-1 朝左），並回傳信心強度
 */
export function computeFacingVote(landmarks, joints) {
  let score = 0;

  // 1. 雙腿方向（髖 → 踝，最具決定性）
  if (joints.ankle && joints.hip) {
    const dxLeg = joints.ankle.x - joints.hip.x;
    if (Math.abs(dxLeg) > 0.03) {
      score += Math.sign(dxLeg) * Math.min(3.2, Math.abs(dxLeg) * 14);
    }
  }

  // 2. 手臂前伸方向（肩 → 手腕/指尖）
  const handRef = joints.index || joints.wrist;
  if (handRef && joints.shoulder) {
    const dxArm = handRef.x - joints.shoulder.x;
    if (Math.abs(dxArm) > 0.03) {
      score += Math.sign(dxArm) * Math.min(2.2, Math.abs(dxArm) * 10);
    }
  }

  // 3. 臉部朝向（耳 → 鼻）
  const nose = landmarks?.[LANDMARK.NOSE];
  if (nose && joints.ear && (nose.visibility ?? 1) >= 0.35 && (joints.ear.visibility ?? 1) >= 0.35) {
    const dxFace = nose.x - joints.ear.x;
    if (Math.abs(dxFace) > 0.012) {
      score += Math.sign(dxFace) * 1.8;
    }
  }

  // 4. 足部朝向（足跟 → 腳尖）
  if (
    joints.footIndex &&
    joints.heel &&
    (joints.footIndex.visibility ?? 1) >= 0.35 &&
    (joints.heel.visibility ?? 1) >= 0.35
  ) {
    const dxFoot = joints.footIndex.x - joints.heel.x;
    if (Math.abs(dxFoot) > 0.012) {
      score += Math.sign(dxFoot) * 1.2;
    }
  }

  return {
    facingDir: score >= 0 ? 1 : -1,
    confidence: Math.abs(score),
  };
}

/**
 * 即時鏡頭面向遲滯防抖動器（需連續多幀明確反轉才切換朝左／朝右，杜絕閃跳）
 */
export class FacingDirectionStabilizer {
  constructor({ minFlipFrames = 6, minFlipConfidence = 1.2 } = {}) {
    this.minFlipFrames = minFlipFrames;
    this.minFlipConfidence = minFlipConfidence;
    this.lockedDir = null;
    this.pendingDir = null;
    this.pendingCount = 0;
  }

  reset() {
    this.lockedDir = null;
    this.pendingDir = null;
    this.pendingCount = 0;
  }

  update(rawDir, confidence = 2.0) {
    const dir = rawDir >= 0 ? 1 : -1;
    if (this.lockedDir === null) {
      this.lockedDir = dir;
      this.pendingDir = null;
      this.pendingCount = 0;
      return this.lockedDir;
    }

    if (dir === this.lockedDir) {
      this.pendingDir = null;
      this.pendingCount = 0;
      return this.lockedDir;
    }

    // 只有當反方向具足夠信心且連續達 minFlipFrames 幀時才切換
    if (confidence >= this.minFlipConfidence) {
      if (this.pendingDir === dir) {
        this.pendingCount++;
      } else {
        this.pendingDir = dir;
        this.pendingCount = 1;
      }
      if (this.pendingCount >= this.minFlipFrames) {
        this.lockedDir = dir;
        this.pendingDir = null;
        this.pendingCount = 0;
      }
    }

    return this.lockedDir;
  }
}

/**
 * 從 33 個骨架關鍵點自動選擇最清楚的側面（左或右），不依賴膝關節
 */
export function selectProfileSide(landmarks) {
  if (!Array.isArray(landmarks) || landmarks.length < 33) {
    return null;
  }

  const leftKeys = [
    LANDMARK.LEFT_SHOULDER,
    LANDMARK.LEFT_HIP,
    LANDMARK.LEFT_ANKLE,
    LANDMARK.LEFT_FOOT_INDEX,
    LANDMARK.LEFT_WRIST,
  ];
  const rightKeys = [
    LANDMARK.RIGHT_SHOULDER,
    LANDMARK.RIGHT_HIP,
    LANDMARK.RIGHT_ANKLE,
    LANDMARK.RIGHT_FOOT_INDEX,
    LANDMARK.RIGHT_WRIST,
  ];

  const sumVis = (keys) =>
    keys.reduce((acc, idx) => acc + (landmarks[idx]?.visibility ?? 1), 0);

  const side = sumVis(leftKeys) >= sumVis(rightKeys) ? 'left' : 'right';
  const pick = (lIdx, rIdx) => landmarks[side === 'left' ? lIdx : rIdx];

  const joints = {
    nose: landmarks[LANDMARK.NOSE],
    ear: pick(LANDMARK.LEFT_EAR, LANDMARK.RIGHT_EAR),
    shoulder: pick(LANDMARK.LEFT_SHOULDER, LANDMARK.RIGHT_SHOULDER),
    elbow: pick(LANDMARK.LEFT_ELBOW, LANDMARK.RIGHT_ELBOW),
    wrist: pick(LANDMARK.LEFT_WRIST, LANDMARK.RIGHT_WRIST),
    pinky: pick(LANDMARK.LEFT_PINKY, LANDMARK.RIGHT_PINKY),
    index: pick(LANDMARK.LEFT_INDEX, LANDMARK.RIGHT_INDEX),
    hip: pick(LANDMARK.LEFT_HIP, LANDMARK.RIGHT_HIP),
    ankle: pick(LANDMARK.LEFT_ANKLE, LANDMARK.RIGHT_ANKLE),
    heel: pick(LANDMARK.LEFT_HEEL, LANDMARK.RIGHT_HEEL),
    footIndex: pick(LANDMARK.LEFT_FOOT_INDEX, LANDMARK.RIGHT_FOOT_INDEX),
  };

  const coreJoints = [joints.shoulder, joints.hip, joints.ankle, joints.footIndex];
  const minVisibility = Math.min(...coreJoints.map((j) => j?.visibility ?? 1));
  const outOfFrame = coreJoints.some(
    (j) => !j || j.x < 0.01 || j.x > 0.99 || j.y < 0.01 || j.y > 0.99
  );

  const vote = computeFacingVote(landmarks, joints);

  return {
    side,
    facingDir: vote.facingDir,
    facingConfidence: vote.confidence,
    joints,
    minVisibility,
    outOfFrame,
  };
}

/**
 * 遮罩前景回吸：若末端點落在背景空白空氣中（maskProb < 0.38），沿點→參考關節方向收回貼緊真實前景輪廓
 */
function snapPointIntoForeground(pt, anchorPt, maskData, maskW, maskH) {
  if (!pt || !anchorPt || !maskData || maskW < 8 || maskH < 8) return pt;
  const prob0 = sampleMaskBilinear(maskData, maskW, maskH, pt.x, pt.y);
  if (prob0 >= 0.38) return pt;

  // 沿 pt -> anchorPt 尋找第一個真實前景邊界點
  const steps = 24;
  for (let i = 1; i <= steps; i++) {
    const t = i / steps;
    const tx = pt.x + (anchorPt.x - pt.x) * t;
    const ty = pt.y + (anchorPt.y - pt.y) * t;
    const p = sampleMaskBilinear(maskData, maskW, maskH, tx, ty);
    if (p >= 0.46) {
      return { ...pt, x: clamp(tx, 0.005, 0.995), y: clamp(ty, 0.005, 0.995) };
    }
  }
  return pt;
}

/**
 * 末端關節防內縮與前景回吸校準（v6：移除過度外推，確保腳尖貼緊真實腳掌不浮空）
 */
export function refineDistalLandmarks(landmarks, profile, options = {}) {
  if (!profile?.joints || !Array.isArray(landmarks) || landmarks.length < 33) {
    return profile;
  }

  const { maskData = null, maskWidth = 0, maskHeight = 0, aspectRatio = 1 } = options;
  const facingDir = profile.facingDir;
  const joints = { ...profile.joints };
  const toIso = (p) => ({ x: p.x * aspectRatio, y: p.y });

  const shoulder = joints.shoulder;
  const hip = joints.hip;
  if (!shoulder || !hip) return profile;

  const shIso = toIso(shoulder);
  const hipIso = toIso(hip);

  // 1. 指尖防內縮校準（絕不落在手腕後方；若落於背景空氣則回吸至手部前景）
  const armCandidates = [];
  const collectArm = (eIdx, wIdx, iIdx, pIdx) => {
    const e = landmarks[eIdx];
    const w = landmarks[wIdx];
    const ind = landmarks[iIdx];
    const pnk = landmarks[pIdx];
    if (!w || (w.visibility ?? 1) < 0.3) return;

    const wIso = toIso(w);
    const armDistW = Math.hypot(wIso.x - shIso.x, wIso.y - shIso.y);

    let extTip = null;
    if (e && (e.visibility ?? 1) >= 0.3) {
      const eIso = toIso(e);
      const foreLen = Math.hypot(wIso.x - eIso.x, wIso.y - eIso.y);
      if (foreLen > 0.03) {
        extTip = {
          x: clamp(w.x + 0.30 * (w.x - e.x), 0.01, 0.99),
          y: clamp(w.y + 0.30 * (w.y - e.y), 0.01, 0.99),
          visibility: w.visibility ?? 0.9,
        };
      }
    }

    for (const tip of [ind, pnk]) {
      if (!tip || (tip.visibility ?? 1) < 0.35) continue;
      const tIso = toIso(tip);
      const tDistFromSh = Math.hypot(tIso.x - shIso.x, tIso.y - shIso.y);
      const tDistFromW = Math.hypot(tIso.x - wIso.x, tIso.y - wIso.y);
      if (tDistFromSh >= armDistW * 0.97 && tDistFromW <= Math.max(0.18, armDistW * 0.45)) {
        armCandidates.push({
          pt: { ...tip },
          wrist: w,
          score: (tIso.x - shIso.x) * facingDir + tDistFromSh * 0.35,
        });
      }
    }

    if (extTip) {
      const exIso = toIso(extTip);
      armCandidates.push({
        pt: extTip,
        wrist: w,
        score: (exIso.x - shIso.x) * facingDir + Math.hypot(exIso.x - shIso.x, exIso.y - shIso.y) * 0.35,
      });
    }
  };

  collectArm(LANDMARK.LEFT_ELBOW, LANDMARK.LEFT_WRIST, LANDMARK.LEFT_INDEX, LANDMARK.LEFT_PINKY);
  collectArm(LANDMARK.RIGHT_ELBOW, LANDMARK.RIGHT_WRIST, LANDMARK.RIGHT_INDEX, LANDMARK.RIGHT_PINKY);

  if (armCandidates.length > 0) {
    armCandidates.sort((a, b) => b.score - a.score);
    const chosen = armCandidates[0];
    joints.index = snapPointIntoForeground(chosen.pt, chosen.wrist, maskData, maskWidth, maskHeight);
  }

  // 2. 雙側踝／腳尖交叉擇優（取較完整延伸且高度一致側，但絕不盲目外推超過真實腳掌）
  const lAnk = landmarks[LANDMARK.LEFT_ANKLE];
  const rAnk = landmarks[LANDMARK.RIGHT_ANKLE];
  const lToe = landmarks[LANDMARK.LEFT_FOOT_INDEX];
  const rToe = landmarks[LANDMARK.RIGHT_FOOT_INDEX];
  const lHeel = landmarks[LANDMARK.LEFT_HEEL];
  const rHeel = landmarks[LANDMARK.RIGHT_HEEL];

  const legSpan = (ank) => (ank ? (toIso(ank).x - hipIso.x) * facingDir : -Infinity);
  const lSpan = lAnk && (lAnk.visibility ?? 1) >= 0.45 ? legSpan(lAnk) : -Infinity;
  const rSpan = rAnk && (rAnk.visibility ?? 1) >= 0.45 ? legSpan(rAnk) : -Infinity;

  if (
    lAnk &&
    rAnk &&
    Math.abs(lAnk.y - rAnk.y) < 0.08 &&
    Math.abs(lSpan - rSpan) > 0.05
  ) {
    if (lSpan > rSpan && lToe && (lToe.visibility ?? 1) >= 0.4) {
      joints.ankle = { ...lAnk };
      joints.footIndex = { ...lToe };
      if (lHeel) joints.heel = { ...lHeel };
    } else if (rSpan > lSpan && rToe && (rToe.visibility ?? 1) >= 0.4) {
      joints.ankle = { ...rAnk };
      joints.footIndex = { ...rToe };
      if (rHeel) joints.heel = { ...rHeel };
    }
  }

  // 3. 腳尖前景回吸＋合理足長範圍限制（徹底解決腳尖飄到右側空氣中的 Bug）
  if (joints.ankle && joints.footIndex) {
    // 步驟 A：若腳尖浮在背景空氣中，沿腳尖→腳踝方向回吸貼緊真實腳尖邊緣
    joints.footIndex = snapPointIntoForeground(
      joints.footIndex,
      joints.ankle,
      maskData,
      maskWidth,
      maskHeight
    );

    const aIso = toIso(joints.ankle);
    const fIso = toIso(joints.footIndex);
    const legLen = Math.hypot(aIso.x - hipIso.x, aIso.y - hipIso.y) || 0.3;
    const footDx = fIso.x - aIso.x;
    const footDy = fIso.y - aIso.y;
    const footDist = Math.hypot(footDx, footDy);

    // 步驟 B：限制腳尖距腳踝不超過合理人體足長（最大 legLen * 0.35）
    const maxFootLen = legLen * 0.35;
    if (footDist > maxFootLen) {
      const ratio = maxFootLen / footDist;
      joints.footIndex = {
        ...joints.footIndex,
        x: clamp(joints.ankle.x + (footDx * ratio) / aspectRatio, 0.01, 0.99),
        y: clamp(joints.ankle.y + footDy * ratio, 0.01, 0.99),
      };
    }

    // 步驟 C：防內縮檢查（若腳尖異常落在腳踝後方或幾乎重疊，放回腳踝前上方合理位置）
    const fIso2 = toIso(joints.footIndex);
    const dist2 = Math.hypot(fIso2.x - aIso.x, fIso2.y - aIso.y);
    const footBackward = (fIso2.x - aIso.x) * facingDir < -legLen * 0.06;
    if (dist2 < legLen * 0.04 || footBackward) {
      joints.footIndex = {
        ...joints.footIndex,
        x: clamp(joints.ankle.x + (facingDir * legLen * 0.04) / aspectRatio, 0.01, 0.99),
        y: clamp(joints.ankle.y - legLen * 0.18, 0.01, 0.99),
      };
    }
  }

  return {
    ...profile,
    joints,
  };
}

export class StabilityCaptureTracker {
  constructor({ holdMs = 1200, maxJitter = 0.018 } = {}) {
    this.holdMs = holdMs;
    this.maxJitter = maxJitter;
    this.anchorPoints = null;
    this.stableStartMs = null;
    this.captured = false;
  }

  reset() {
    this.anchorPoints = null;
    this.stableStartMs = null;
    this.captured = false;
  }

  update({ joints, valid, nowMs }) {
    if (!valid || !joints?.shoulder || !joints?.hip || !joints?.ankle || !joints?.footIndex) {
      this.anchorPoints = null;
      this.stableStartMs = null;
      return { progress: 0, shouldCapture: false, jitter: Infinity };
    }

    const curr = [joints.shoulder, joints.hip, joints.ankle, joints.footIndex];

    if (!this.anchorPoints) {
      this.anchorPoints = curr.map((p) => ({ x: p.x, y: p.y }));
      this.stableStartMs = nowMs;
      return { progress: 0, shouldCapture: false, jitter: 0 };
    }

    let sumDist = 0;
    for (let i = 0; i < curr.length; i++) {
      sumDist += Math.hypot(curr[i].x - this.anchorPoints[i].x, curr[i].y - this.anchorPoints[i].y);
    }
    const avgJitter = sumDist / curr.length;

    if (avgJitter > this.maxJitter) {
      this.anchorPoints = curr.map((p) => ({ x: p.x, y: p.y }));
      this.stableStartMs = nowMs;
      return { progress: 0, shouldCapture: false, jitter: avgJitter };
    }

    for (let i = 0; i < curr.length; i++) {
      this.anchorPoints[i].x = this.anchorPoints[i].x * 0.85 + curr[i].x * 0.15;
      this.anchorPoints[i].y = this.anchorPoints[i].y * 0.85 + curr[i].y * 0.15;
    }

    const elapsed = Math.max(0, nowMs - this.stableStartMs);
    const progress = clamp(elapsed / this.holdMs, 0, 1);
    const shouldCapture = !this.captured && elapsed >= this.holdMs;
    if (shouldCapture) {
      this.captured = true;
    }

    return { progress, shouldCapture, jitter: avgJitter };
  }
}

function normalizeTrunkPoints(pts) {
  if (!pts) return null;
  const p0 = pts.lowLumbar || pts.sacrum;
  const p1 = pts.upperLumbar || pts.lumbar;
  const p2 = pts.midBack || pts.thoracic;
  const p3 = pts.upperBack || pts.cervical;
  if (!p0 || !p1 || !p2 || !p3) return null;
  return { p0, p1, p2, p3 };
}

export function extractBiomechanicalMetrics({
  joints,
  facingDir,
  trunkPoints = null,
  spineControlPoints = null,
  aspectRatio = 1,
  isManualPoints = false,
}) {
  if (!joints || !joints.hip || !joints.shoulder || !joints.ankle || !joints.footIndex) {
    return null;
  }

  const toIso = (p) => ({ x: p.x * aspectRatio, y: p.y });
  const hIso = toIso(joints.hip);
  const aIso = toIso(joints.ankle);

  const rawLegDx = (aIso.x - hIso.x) * facingDir;
  const rawLegDy = -(aIso.y - hIso.y);
  const legLength = Math.hypot(rawLegDx, rawLegDy);
  if (legLength < 0.05) return null;

  const rawTiltRad = Math.atan2(rawLegDy, rawLegDx);
  const phoneTiltDeg = rawTiltRad * RAD_TO_DEG;
  const isHorizontalLegs = Math.abs(phoneTiltDeg) <= 35;

  const clampedTiltRad = clamp(rawTiltRad, -18 * DEG_TO_RAD, 18 * DEG_TO_RAD);
  const cosT = Math.cos(-clampedTiltRad);
  const sinT = Math.sin(-clampedTiltRad);

  const toLocal = (p) => {
    const iso = toIso(p);
    const x0 = (iso.x - hIso.x) * facingDir;
    const y0 = -(iso.y - hIso.y);
    return {
      x: (x0 * cosT - y0 * sinT) / legLength,
      y: (x0 * sinT + y0 * cosT) / legLength,
    };
  };

  const hip = toLocal(joints.hip);
  const shoulder = toLocal(joints.shoulder);
  const ankle = toLocal(joints.ankle);
  const heel =
    !isManualPoints && joints.heel && (joints.heel.visibility ?? 1) > 0.35
      ? toLocal(joints.heel)
      : null;
  const footIndex = toLocal(joints.footIndex);
  const wrist = joints.wrist ? toLocal(joints.wrist) : null;
  const elbow = joints.elbow ? toLocal(joints.elbow) : null;
  const indexFinger =
    joints.index && (joints.index.visibility ?? 1) > 0.35 ? toLocal(joints.index) : null;

  const legBackX = hip.x - ankle.x;
  const legBackY = hip.y - ankle.y;

  let rawAnkleAngleDeg;
  let ankleAngleDeg;
  if (heel) {
    rawAnkleAngleDeg = angleBetweenDeg(
      legBackX,
      legBackY,
      footIndex.x - heel.x,
      footIndex.y - heel.y
    );
    ankleAngleDeg = clamp(rawAnkleAngleDeg - HEEL_TOE_ANATOMICAL_OFFSET_DEG, 60, 175);
  } else {
    rawAnkleAngleDeg = angleBetweenDeg(
      legBackX,
      legBackY,
      footIndex.x - ankle.x,
      footIndex.y - ankle.y
    );
    ankleAngleDeg = clamp(rawAnkleAngleDeg - ANKLE_TOE_OFFSET_DEG, 60, 175);
  }

  let handTip = indexFinger;
  if (!handTip && wrist && elbow) {
    handTip = {
      x: wrist.x + 0.30 * (wrist.x - elbow.x),
      y: wrist.y + 0.30 * (wrist.y - elbow.y),
    };
  } else if (!handTip && wrist) {
    handTip = wrist;
  }

  const targetFootX = Math.max(0.5, footIndex.x);
  const reachRatio = handTip ? handTip.x / targetFootX : 0;
  const trunkAngleDeg = Math.atan2(shoulder.y - hip.y, shoulder.x - hip.x) * RAD_TO_DEG;

  const normTrunk = normalizeTrunkPoints(trunkPoints || spineControlPoints);
  let pelvicTiltDeg = 0;
  let lumbarBendDeg = 0;
  let thoracicBendDeg = 0;
  let hasSpineContour = false;

  if (normTrunk) {
    hasSpineContour = true;
    const P0 = toLocal(normTrunk.p0);
    const P1 = toLocal(normTrunk.p1);
    const P2 = toLocal(normTrunk.p2);
    const P3 = toLocal(normTrunk.p3);

    pelvicTiltDeg = Math.atan2(P1.x - P0.x, P1.y - P0.y) * RAD_TO_DEG;
    lumbarBendDeg = signedFlexionTurnDeg(P1.x - P0.x, P1.y - P0.y, P2.x - P1.x, P2.y - P1.y);
    thoracicBendDeg = signedFlexionTurnDeg(P2.x - P1.x, P2.y - P1.y, P3.x - P2.x, P3.y - P2.y);
  } else {
    pelvicTiltDeg = clamp(72 - trunkAngleDeg, -25, 25);
    lumbarBendDeg = trunkAngleDeg < 60 ? 20 : 8;
    thoracicBendDeg = trunkAngleDeg < 60 ? 24 : 16;
  }

  const warnings = [];
  let postureValid = true;
  let invalidReason = null;

  if (!isHorizontalLegs) {
    postureValid = false;
    invalidReason = 'NOT_HORIZONTAL_LEGS';
    warnings.push({
      code: 'NOT_HORIZONTAL_LEGS',
      severity: 'warn',
      message: `偵測到雙腿呈傾斜／垂直方向（${Math.round(phoneTiltDeg)}°）；請點「⟳ 旋轉 90°」使雙腿水平朝左或朝右`,
    });
  } else {
    if (Math.abs(phoneTiltDeg) > 12) {
      warnings.push({
        code: 'PHONE_TILT',
        severity: 'info',
        message: `畫面略微傾斜（${Math.round(phoneTiltDeg)}°），建議保持水平拍攝`,
      });
    }
    if (trunkAngleDeg > 98) {
      warnings.push({
        code: 'NOT_BENT_YET',
        severity: 'info',
        message: '受測者軀幹尚未前傾，請先請受測者向前伸展至最大幅度',
      });
    }
    if (!hasSpineContour) {
      warnings.push({
        code: 'NO_CONTOUR',
        severity: 'warn',
        message: '背部輪廓訊號較弱，建議微調背部 4 點後再確認計算',
      });
    }
  }

  return {
    postureValid,
    invalidReason,
    ankleAngleDeg,
    rawAnkleAngleDeg,
    reachRatio,
    trunkAngleDeg,
    pelvicTiltDeg,
    lumbarBendDeg,
    thoracicBendDeg,
    phoneTiltDeg,
    hasSpineContour,
    warnings,
  };
}

const TYPE_PROFILES = {
  A: {
    ankleAngleDeg: { mu: 92, sigma: 12, w: 2.0 },
    pelvicTiltDeg: { mu: 15, sigma: 11, w: 1.6 },
    lumbarBendDeg: { mu: 28, sigma: 10, w: 2.1 },
    thoracicBendDeg: { mu: 28, sigma: 11, w: 1.4 },
    trunkAngleDeg: { mu: 37, sigma: 10, w: 1.3 },
    reachRatio: { mu: 0.99, sigma: 0.08, w: 1.3 },
  },
  B: {
    ankleAngleDeg: { mu: 128, sigma: 12, w: 2.8 },
    pelvicTiltDeg: { mu: 13, sigma: 12, w: 1.5 },
    lumbarBendDeg: { mu: 26, sigma: 10, w: 1.7 },
    thoracicBendDeg: { mu: 28, sigma: 11, w: 1.2 },
    trunkAngleDeg: { mu: 40, sigma: 11, w: 1.3 },
    reachRatio: { mu: 0.90, sigma: 0.10, w: 0.9 },
  },
  C: {
    ankleAngleDeg: { mu: 92, sigma: 12, w: 2.0 },
    pelvicTiltDeg: { mu: -15, sigma: 10, w: 2.4 },
    lumbarBendDeg: { mu: 24, sigma: 10, w: 2.0 },
    thoracicBendDeg: { mu: 26, sigma: 11, w: 1.5 },
    trunkAngleDeg: { mu: 54, sigma: 12, w: 1.2 },
    reachRatio: { mu: 0.80, sigma: 0.10, w: 1.1 },
  },
  D: {
    ankleAngleDeg: { mu: 92, sigma: 12, w: 2.0 },
    pelvicTiltDeg: { mu: 2, sigma: 9, w: 1.7 },
    lumbarBendDeg: { mu: 3, sigma: 7, w: 2.1 },
    thoracicBendDeg: { mu: 15, sigma: 10, w: 1.7 },
    trunkAngleDeg: { mu: 76, sigma: 10, w: 1.9 },
    reachRatio: { mu: 0.66, sigma: 0.12, w: 1.2 },
  },
  E: {
    ankleAngleDeg: { mu: 92, sigma: 12, w: 2.0 },
    pelvicTiltDeg: { mu: -12, sigma: 9, w: 2.1 },
    lumbarBendDeg: { mu: 4, sigma: 7, w: 2.0 },
    thoracicBendDeg: { mu: 52, sigma: 12, w: 2.3 },
    trunkAngleDeg: { mu: 55, sigma: 11, w: 1.1 },
    reachRatio: { mu: 0.81, sigma: 0.08, w: 1.3 },
  },
  F: {
    ankleAngleDeg: { mu: 92, sigma: 12, w: 2.0 },
    pelvicTiltDeg: { mu: 16, sigma: 10, w: 2.0 },
    lumbarBendDeg: { mu: 4, sigma: 7, w: 2.2 },
    thoracicBendDeg: { mu: 52, sigma: 12, w: 2.3 },
    trunkAngleDeg: { mu: 40, sigma: 10, w: 1.2 },
    reachRatio: { mu: 0.98, sigma: 0.08, w: 1.6 },
  },
  G: {
    ankleAngleDeg: { mu: 128, sigma: 12, w: 2.8 },
    pelvicTiltDeg: { mu: -14, sigma: 10, w: 2.0 },
    lumbarBendDeg: { mu: 3, sigma: 7, w: 1.9 },
    thoracicBendDeg: { mu: 16, sigma: 11, w: 1.3 },
    trunkAngleDeg: { mu: 74, sigma: 11, w: 1.7 },
    reachRatio: { mu: 0.66, sigma: 0.12, w: 1.1 },
  },
  H: {
    ankleAngleDeg: { mu: 92, sigma: 12, w: 2.0 },
    pelvicTiltDeg: { mu: 30, sigma: 13, w: 1.8 },
    lumbarBendDeg: { mu: -15, sigma: 8, w: 3.2 },
    thoracicBendDeg: { mu: 12, sigma: 11, w: 1.4 },
    trunkAngleDeg: { mu: 46, sigma: 12, w: 1.0 },
    reachRatio: { mu: 0.94, sigma: 0.10, w: 0.9 },
  },
};

const FEATURE_KEYS = [
  'ankleAngleDeg',
  'pelvicTiltDeg',
  'lumbarBendDeg',
  'thoracicBendDeg',
  'trunkAngleDeg',
  'reachRatio',
];

export function classifySitAndReach(metrics) {
  if (!metrics || metrics.postureValid === false) return null;

  const calfTightProb = clamp((metrics.ankleAngleDeg - 108) / 16, 0, 1);
  const isLordotic = metrics.lumbarBendDeg <= -5.5;
  const isPosteriorPelvis = metrics.pelvicTiltDeg <= -5;

  const rawEnergies = {};

  for (const code of TYPE_ORDER) {
    const prof = TYPE_PROFILES[code];
    let weightedSqDist = 0;
    let totalWeight = 0;

    for (const key of FEATURE_KEYS) {
      const { mu, sigma, w } = prof[key];
      const val = metrics[key];
      const z = (val - mu) / sigma;
      const clampedSq = Math.min(z * z, 9.0);
      weightedSqDist += w * clampedSq;
      totalWeight += w;
    }

    let energy = weightedSqDist / totalWeight;

    const isPlantarType = code === 'B' || code === 'G';
    if (isPlantarType) {
      energy += 1.45 * (1 - calfTightProb);
    } else {
      energy += 1.45 * calfTightProb;
    }

    if (isLordotic && code === 'H') {
      energy = Math.max(0, energy - 0.55);
    } else if (isLordotic && (code === 'A' || code === 'B' || code === 'C')) {
      energy += 1.5;
    } else if (metrics.lumbarBendDeg > 8 && code === 'H') {
      energy += 2.2;
    }

    if (code === 'F' && (metrics.reachRatio < 0.85 || isPosteriorPelvis)) {
      energy += 1.1;
    }
    if (code === 'E' && metrics.pelvicTiltDeg > 8 && metrics.reachRatio > 0.94) {
      energy += 1.0;
    }

    rawEnergies[code] = energy;
  }

  const temperature = 0.45;
  const minEnergy = Math.min(...Object.values(rawEnergies));
  const expScores = {};
  let expSum = 0;

  for (const code of TYPE_ORDER) {
    const v = Math.exp(-(rawEnergies[code] - minEnergy) / temperature);
    expScores[code] = v;
    expSum += v;
  }

  const rankings = TYPE_ORDER.map((code) => ({
    code,
    confidence: expSum > 0 ? expScores[code] / expSum : 1 / TYPE_ORDER.length,
    energy: rawEnergies[code],
    info: TYPES_DATA[code],
  })).sort((a, b) => b.confidence - a.confidence);

  const primary = rankings[0];
  const secondary = rankings[1];

  const liveMuscleAssessment = {
    calves: metrics.ankleAngleDeg >= CALF_TIGHT_THRESHOLD_DEG ? '緊繃（足背屈受限）' : '正常',
    hamstrings:
      metrics.pelvicTiltDeg <= -6
        ? '緊繃（骨盆後傾）'
        : metrics.pelvicTiltDeg >= 16 && metrics.reachRatio >= 0.92
          ? '柔軟／微拉長'
          : '正常',
    lowBack:
      metrics.lumbarBendDeg <= -5.5
        ? '極度緊繃（維持前凸）'
        : metrics.lumbarBendDeg <= 11
          ? '緊繃／偏平直'
          : '正常圓弧',
    upperBack:
      metrics.thoracicBendDeg >= 38 && metrics.lumbarBendDeg <= 12
        ? '過度拉長（圓背代償）'
        : '正常',
  };

  return {
    type: primary.code,
    confidence: primary.confidence,
    secondaryType: secondary.code,
    secondaryConfidence: secondary.confidence,
    rankings,
    info: primary.info,
    metrics,
    liveMuscleAssessment,
  };
}

export class TemporalSmoother {
  constructor({ alpha = 0.35, minStableFrames = 5 } = {}) {
    this.alpha = alpha;
    this.minStableFrames = minStableFrames;
    this.smoothedMetrics = null;
    this.lastType = null;
    this.stableCount = 0;
  }

  reset() {
    this.smoothedMetrics = null;
    this.lastType = null;
    this.stableCount = 0;
  }

  update(rawMetrics) {
    if (!rawMetrics || rawMetrics.postureValid === false) {
      this.reset();
      return null;
    }

    if (!this.smoothedMetrics) {
      this.smoothedMetrics = { ...rawMetrics };
    } else {
      const a = this.alpha;
      const prev = this.smoothedMetrics;
      this.smoothedMetrics = {
        ...rawMetrics,
        ankleAngleDeg: a * rawMetrics.ankleAngleDeg + (1 - a) * prev.ankleAngleDeg,
        reachRatio: a * rawMetrics.reachRatio + (1 - a) * prev.reachRatio,
        trunkAngleDeg: a * rawMetrics.trunkAngleDeg + (1 - a) * prev.trunkAngleDeg,
        pelvicTiltDeg: a * rawMetrics.pelvicTiltDeg + (1 - a) * prev.pelvicTiltDeg,
        lumbarBendDeg: a * rawMetrics.lumbarBendDeg + (1 - a) * prev.lumbarBendDeg,
        thoracicBendDeg: a * rawMetrics.thoracicBendDeg + (1 - a) * prev.thoracicBendDeg,
        phoneTiltDeg: a * rawMetrics.phoneTiltDeg + (1 - a) * prev.phoneTiltDeg,
      };
    }

    const result = classifySitAndReach(this.smoothedMetrics);
    if (!result) return null;

    if (result.type === this.lastType) {
      this.stableCount++;
    } else {
      this.lastType = result.type;
      this.stableCount = 1;
    }

    return {
      ...result,
      isStable: this.stableCount >= this.minStableFrames,
      stableCount: this.stableCount,
    };
  }
}
