/**
 * 坐姿體前屈（Type A–H）核心生物力學特徵提取與分類引擎（v4）
 * 純函式設計，100% 於手機瀏覽器本機運算，零網路請求。
 *
 * v4 更新重點：
 * 1. 新增 suggestAutoRotationDeg()：偵測旋轉 ±90° 照片並算出精準轉正方向（讓肩朝上、雙腿水平）。
 * 2. 新增 refineDistalLandmarks()：針對指尖內縮（跑到前臂/手肘）與踝／腳尖縮短進行解剖＋遮罩邊界校準。
 * 3. 新增 StabilityCaptureTracker：即時鏡頭畫面穩定約 1.2 秒自動觸發拍照。
 * 4. 維持精簡 9 點（肩、髖、踝、腳尖、指尖 ＋ 背部 4 點）、完全忽略膝蓋伸直與朝左／朝右雙向分辨。
 */

import { TYPE_ORDER, TYPES_DATA } from './types-data.js';
import { sampleMaskBilinear } from './contour.js';

export const LANDMARK = {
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

/**
 * 計算從向量 A 旋轉到向量 B 的有號前屈轉角（病患局部座標：+X 朝腳尖，+Y 朝上）
 * 正值 = 向前圓弧彎曲（flexion）
 * 零值 = 平直（flat）
 * 負值 = 向內凹陷前凸（lordosis, Type H）
 */
export function signedFlexionTurnDeg(ax, ay, bx, by) {
  const la = Math.hypot(ax, ay);
  const lb = Math.hypot(bx, by);
  if (la < 1e-6 || lb < 1e-6) return 0;
  const dot = ax * bx + ay * by;
  const cross = -(ax * by - ay * bx);
  return Math.atan2(cross, dot) * RAD_TO_DEG;
}

/**
 * 判斷匯入照片是否旋轉了 ±90°（雙腿垂直），並回傳建議的順時針旋轉角度（0 / 90 / 270）
 * 旋轉後保證肩部在雙腿上方、地板在下方、雙腿呈水平長坐方向。
 */
export function suggestAutoRotationDeg(joints, aspectRatio = 1) {
  if (!joints?.hip || !joints?.ankle || !joints?.shoulder) return 0;
  const legDx = (joints.ankle.x - joints.hip.x) * aspectRatio;
  const legDy = joints.ankle.y - joints.hip.y;
  const legLen = Math.hypot(legDx, legDy);
  if (legLen < 0.05) return 0;

  const angleFromHorizontalDeg = Math.atan2(Math.abs(legDy), Math.abs(legDx)) * RAD_TO_DEG;
  if (angleFromHorizontalDeg <= 50) return 0;

  // 雙腿呈垂直方向，依肩相對於髖的水平方向決定轉 90°（順時針）或 270°（逆時針 90°）
  // 旋轉 +90°（順時針）後，新肩 y 相對於髖為 +(shoulder.x - hip.x)；要讓肩在上方（y 較小）：
  // 若肩目前在髖左側（trunkDx < 0）-> 順時針 90°；若肩在髖右側（trunkDx > 0）-> 逆時針 90°（即 270°）
  const trunkDx = (joints.shoulder.x - joints.hip.x) * aspectRatio;
  return trunkDx >= 0 ? 270 : 90;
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

  const dxFoot = joints.ankle.x - joints.hip.x;
  const dxToe = joints.footIndex.x - joints.hip.x;
  const facingDir = (Math.abs(dxFoot) > 0.04 ? dxFoot : dxToe) >= 0 ? 1 : -1;

  return {
    side,
    facingDir,
    joints,
    minVisibility,
    outOfFrame,
  };
}

/**
 * 末端關節解剖防內縮與遮罩邊界校準（解決指尖縮到前臂、踝縮到小腿肚、腳尖回縮問題）
 * @param {Array} landmarks - MediaPipe 33 關鍵點
 * @param {object} profile - selectProfileSide() 回傳物件
 * @param {object} [options] - { maskData, maskWidth, maskHeight, aspectRatio }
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

  // 1. 指尖防內縮校準：結合左右手可見度、食指/小指與手肘→手腕延長線，絕不讓指尖落在手腕後方
  const armCandidates = [];
  const collectArm = (eIdx, wIdx, iIdx, pIdx) => {
    const e = landmarks[eIdx];
    const w = landmarks[wIdx];
    const ind = landmarks[iIdx];
    const pnk = landmarks[pIdx];
    if (!w || (w.visibility ?? 1) < 0.3) return;

    const wIso = toIso(w);
    const wReach = (wIso.x - shIso.x) * facingDir;
    const armDistW = Math.hypot(wIso.x - shIso.x, wIso.y - shIso.y);

    // 候選 A：前臂延伸估算指尖（手腕沿手肘→手腕方向外推 32%）
    let extTip = null;
    if (e && (e.visibility ?? 1) >= 0.3) {
      const eIso = toIso(e);
      const foreLen = Math.hypot(wIso.x - eIso.x, wIso.y - eIso.y);
      if (foreLen > 0.03) {
        const dx = w.x - e.x;
        const dy = w.y - e.y;
        extTip = {
          x: clamp(w.x + 0.32 * dx, 0.01, 0.99),
          y: clamp(w.y + 0.32 * dy, 0.01, 0.99),
          visibility: w.visibility ?? 0.9,
        };
      }
    }

    // 候選 B：MediaPipe 食指 / 小指（僅在未內縮至手腕後方時採用）
    for (const tip of [ind, pnk]) {
      if (!tip || (tip.visibility ?? 1) < 0.35) continue;
      const tIso = toIso(tip);
      const tDistFromSh = Math.hypot(tIso.x - shIso.x, tIso.y - shIso.y);
      const tDistFromW = Math.hypot(tIso.x - wIso.x, tIso.y - wIso.y);
      // 合法指尖必須比手腕更遠離肩膀，且距離手腕不超過合理手掌長度
      if (tDistFromSh >= armDistW * 0.97 && tDistFromW <= Math.max(0.18, armDistW * 0.45)) {
        armCandidates.push({
          pt: { ...tip },
          score: (tIso.x - shIso.x) * facingDir + tDistFromSh * 0.35,
        });
      }
    }

    if (extTip) {
      const exIso = toIso(extTip);
      armCandidates.push({
        pt: extTip,
        score: (exIso.x - shIso.x) * facingDir + Math.hypot(exIso.x - shIso.x, exIso.y - shIso.y) * 0.35,
      });
    } else if (wReach > 0) {
      armCandidates.push({
        pt: { ...w },
        score: wReach,
      });
    }
  };

  collectArm(LANDMARK.LEFT_ELBOW, LANDMARK.LEFT_WRIST, LANDMARK.LEFT_INDEX, LANDMARK.LEFT_PINKY);
  collectArm(LANDMARK.RIGHT_ELBOW, LANDMARK.RIGHT_WRIST, LANDMARK.RIGHT_INDEX, LANDMARK.RIGHT_PINKY);

  if (armCandidates.length > 0) {
    armCandidates.sort((a, b) => b.score - a.score);
    joints.index = armCandidates[0].pt;
  }

  // 2. 雙側踝／腳尖交叉擇優（避免單側花紋褲子造成腳踝嚴重縮回小腿中段）
  const lAnk = landmarks[LANDMARK.LEFT_ANKLE];
  const rAnk = landmarks[LANDMARK.RIGHT_ANKLE];
  const lToe = landmarks[LANDMARK.LEFT_FOOT_INDEX];
  const rToe = landmarks[LANDMARK.RIGHT_FOOT_INDEX];
  const lHeel = landmarks[LANDMARK.LEFT_HEEL];
  const rHeel = landmarks[LANDMARK.RIGHT_HEEL];

  const legSpan = (ank) => (ank ? (toIso(ank).x - hipIso.x) * facingDir : -Infinity);
  const lSpan = lAnk && (lAnk.visibility ?? 1) >= 0.4 ? legSpan(lAnk) : -Infinity;
  const rSpan = rAnk && (rAnk.visibility ?? 1) >= 0.4 ? legSpan(rAnk) : -Infinity;

  // 若另一側腳踝更完整延伸且高度相近（未抬腳），採用更遠端合理的腳踝與足部組合
  if (
    lAnk &&
    rAnk &&
    Math.abs(lAnk.y - rAnk.y) < 0.08 &&
    Math.abs(lSpan - rSpan) > 0.04
  ) {
    if (lSpan > rSpan && lToe && (lToe.visibility ?? 1) >= 0.35) {
      joints.ankle = { ...lAnk };
      joints.footIndex = { ...lToe };
      if (lHeel) joints.heel = { ...lHeel };
    } else if (rSpan > lSpan && rToe && (rToe.visibility ?? 1) >= 0.35) {
      joints.ankle = { ...rAnk };
      joints.footIndex = { ...rToe };
      if (rHeel) joints.heel = { ...rHeel };
    }
  }

  // 3. 若有水平人物遮罩，檢查踝關節是否異常縮回小腿肚（僅在腿呈水平時執行安全外推）
  if (maskData && maskWidth >= 8 && maskHeight >= 8 && joints.ankle && joints.footIndex) {
    const ankIso = toIso(joints.ankle);
    const legDx = (ankIso.x - hipIso.x) * facingDir;
    const legDy = ankIso.y - hipIso.y;
    const legLen = Math.hypot(legDx, legDy);
    const isHoriz = legLen > 0.08 && Math.abs(Math.atan2(legDy, legDx) * RAD_TO_DEG) <= 28;

    if (isHoriz) {
      // 沿髖→踝方向往腳底外側掃描遮罩，尋找真實足底邊界
      const ux = (ankIso.x - hipIso.x) / legLen;
      const uy = (ankIso.y - hipIso.y) / legLen;
      let lastInsideDist = 0;
      let consecutiveOut = 0;
      const maxExtend = legLen * 0.45;
      const steps = 28;

      for (let s = 1; s <= steps; s++) {
        const d = (s / steps) * maxExtend;
        const px = (ankIso.x + d * ux) / aspectRatio;
        const py = ankIso.y + d * uy;
        const prob = sampleMaskBilinear(maskData, maskWidth, maskHeight, px, py);
        if (prob >= 0.45) {
          lastInsideDist = d;
          consecutiveOut = 0;
        } else {
          consecutiveOut++;
          if (consecutiveOut >= 2) break;
        }
      }

      // 若真實腳底在踝關節外側超過腿長 15%（代表踝關節明顯縮在小腿上），溫和校正前移
      const footThicknessReserve = legLen * 0.07;
      if (lastInsideDist > legLen * 0.16) {
        const shift = Math.min(lastInsideDist - footThicknessReserve, legLen * 0.25);
        if (shift > 0.01) {
          const dNormX = (shift * ux) / aspectRatio;
          const dNormY = shift * uy;
          joints.ankle = {
            ...joints.ankle,
            x: clamp(joints.ankle.x + dNormX, 0.01, 0.99),
            y: clamp(joints.ankle.y + dNormY, 0.01, 0.99),
          };
          joints.footIndex = {
            ...joints.footIndex,
            x: clamp(joints.footIndex.x + dNormX, 0.01, 0.99),
            y: clamp(joints.footIndex.y + dNormY, 0.01, 0.99),
          };
          if (joints.heel) {
            joints.heel = {
              ...joints.heel,
              x: clamp(joints.heel.x + dNormX, 0.01, 0.99),
              y: clamp(joints.heel.y + dNormY, 0.01, 0.99),
            };
          }
        }
      }
    }
  }

  // 4. 腳尖防內縮檢查：若腳尖落在腳踝後方或與腳踝重疊，推至腳踝正上方合理位置
  if (joints.ankle && joints.footIndex) {
    const aIso = toIso(joints.ankle);
    const fIso = toIso(joints.footIndex);
    const legLen = Math.hypot(aIso.x - hipIso.x, aIso.y - hipIso.y) || 0.3;
    const footDist = Math.hypot(fIso.x - aIso.x, fIso.y - aIso.y);
    const footBackward = (fIso.x - aIso.x) * facingDir < -legLen * 0.06;

    if (footDist < legLen * 0.04 || footBackward) {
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

/**
 * 畫面穩定度自動拍照追蹤器（步驟 ① 專用）
 * 當受測者完整入鏡、雙腿水平且關鍵關節連續穩定達 holdMs（預設 1200ms），自動觸發拍照。
 */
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

  /**
   * @param {{ joints: object, valid: boolean, nowMs: number }} input
   * @returns {{ progress: number, shouldCapture: boolean, jitter: number }}
   */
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
      // 畫面仍有明顯晃動，重設穩定基準點
      this.anchorPoints = curr.map((p) => ({ x: p.x, y: p.y }));
      this.stableStartMs = nowMs;
      return { progress: 0, shouldCapture: false, jitter: avgJitter };
    }

    // 緩慢滑動基準點以允許極微小呼吸起伏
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

/**
 * 提取六項標準化生物力學指標（完全忽略膝關節是否伸直）
 */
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
      x: wrist.x + 0.32 * (wrist.x - elbow.x),
      y: wrist.y + 0.32 * (wrist.y - elbow.y),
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
