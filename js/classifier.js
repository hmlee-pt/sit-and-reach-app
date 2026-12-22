/**
 * 坐姿體前屈（Type A–H）核心生物力學特徵提取與分類引擎（v3）
 * 純函式設計，100% 於手機瀏覽器本機運算，零網路請求。
 *
 * v3 更新重點：
 * 1. 簡化關節依賴：僅需肩、髖、踝、腳尖、指尖，完全忽略膝關節是否伸直。
 * 2. 軀幹背部統一以肩髖之間 4 個背部節點（下腰、上腰、中背、上背）計算骨盆傾角、腰椎曲度與胸椎曲度。
 * 3. 小腿基準軸改由「髖 → 踝」建立，同時支援自動模式（足跟→腳尖）與手動 9 點模式（踝→腳尖）精準校準。
 * 4. 完整支援朝右（+1）與朝左（-1）雙向鏡像分辨與水平雙腿防呆。
 */

import { TYPE_ORDER, TYPES_DATA } from './types-data.js';

export const LANDMARK = {
  LEFT_EAR: 7,
  RIGHT_EAR: 8,
  LEFT_SHOULDER: 11,
  RIGHT_SHOULDER: 12,
  LEFT_ELBOW: 13,
  RIGHT_ELBOW: 14,
  LEFT_WRIST: 15,
  RIGHT_WRIST: 16,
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

// 自動偵測（MediaPipe 足跟→腳尖）固有解剖斜角偏移校正
export const HEEL_TOE_ANATOMICAL_OFFSET_DEG = 16;
// 踝關節→腳尖（無足跟，含手動 9 點模式）之解剖偏移校正
export const ANKLE_TOE_OFFSET_DEG = 6;
// 明確小腿緊繃（蹠屈）之校正後踝角參考門檻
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
    index: pick(LANDMARK.LEFT_INDEX, LANDMARK.RIGHT_INDEX),
    hip: pick(LANDMARK.LEFT_HIP, LANDMARK.RIGHT_HIP),
    ankle: pick(LANDMARK.LEFT_ANKLE, LANDMARK.RIGHT_ANKLE),
    heel: pick(LANDMARK.LEFT_HEEL, LANDMARK.RIGHT_HEEL),
    footIndex: pick(LANDMARK.LEFT_FOOT_INDEX, LANDMARK.RIGHT_FOOT_INDEX),
  };

  // 核心關節僅檢核肩、髖、踝、腳尖（忽略膝關節）
  const coreJoints = [joints.shoulder, joints.hip, joints.ankle, joints.footIndex];
  const minVisibility = Math.min(...coreJoints.map((j) => j?.visibility ?? 1));
  const outOfFrame = coreJoints.some(
    (j) => !j || j.x < 0.01 || j.x > 0.99 || j.y < 0.01 || j.y > 0.99
  );

  // 自動偵測受測者面向（+1 臉朝右，-1 臉朝左）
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
 * 正規化 4 個軀幹背部節點格式（支援新命名 lowLumbar/upperLumbar/midBack/upperBack 與舊命名）
 */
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
 * @param {object} params
 * @param {object} params.joints - 需包含 shoulder, hip, ankle, footIndex（可選 heel, index, wrist, elbow）
 * @param {number} params.facingDir - +1 朝右，-1 朝左
 * @param {object|null} params.trunkPoints - { lowLumbar, upperLumbar, midBack, upperBack }（或舊版 spineControlPoints）
 * @param {number} [params.aspectRatio=1] - 畫面寬高比 width / height
 * @param {boolean} [params.isManualPoints=false] - 手動 9 點模式（僅有踝→腳尖，不含足跟）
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

  // 以「髖 → 踝」建立水平腿軸基準線（忽略膝蓋角度）
  const rawLegDx = (aIso.x - hIso.x) * facingDir;
  const rawLegDy = -(aIso.y - hIso.y); // +Y 向上
  const legLength = Math.hypot(rawLegDx, rawLegDy);
  if (legLength < 0.05) return null;

  const rawTiltRad = Math.atan2(rawLegDy, rawLegDx);
  const phoneTiltDeg = rawTiltRad * RAD_TO_DEG;
  const isHorizontalLegs = Math.abs(phoneTiltDeg) <= 35;

  const clampedTiltRad = clamp(rawTiltRad, -18 * DEG_TO_RAD, 18 * DEG_TO_RAD);
  const cosT = Math.cos(-clampedTiltRad);
  const sinT = Math.sin(-clampedTiltRad);

  // 病患局部座標：原點=髖、+X=沿腿朝踝/腳尖、+Y=垂直地板向上、長度以髖-踝長歸一化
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

  // (1) 踝關節背屈／蹠屈角度（以 踝→髖 為小腿軸，忽略膝蓋）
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
    // 僅以「踝 → 腳尖」計算（手動 9 點模式或足跟遮擋）
    rawAnkleAngleDeg = angleBetweenDeg(
      legBackX,
      legBackY,
      footIndex.x - ankle.x,
      footIndex.y - ankle.y
    );
    ankleAngleDeg = clamp(rawAnkleAngleDeg - ANKLE_TOE_OFFSET_DEG, 60, 175);
  }

  // (2) 指尖距腳尖比例（reachRatio >= 0.92 表示可碰觸或超過腳尖）
  let handTip = indexFinger;
  if (!handTip && wrist && elbow) {
    handTip = {
      x: wrist.x + 0.28 * (wrist.x - elbow.x),
      y: wrist.y + 0.28 * (wrist.y - elbow.y),
    };
  } else if (!handTip && wrist) {
    handTip = wrist;
  }

  const targetFootX = Math.max(0.5, footIndex.x);
  const reachRatio = handTip ? handTip.x / targetFootX : 0;

  // (3) 整體軀幹前屈角度（hip->shoulder 與水平腿軸 +X 夾角：小=深彎，大=直立）
  const trunkAngleDeg = Math.atan2(shoulder.y - hip.y, shoulder.x - hip.x) * RAD_TO_DEG;

  // (4) 肩髖之間 4 個背部節點曲度分析（下腰 P0 -> 上腰 P1 -> 中背 P2 -> 上背 P3）
  const normTrunk = normalizeTrunkPoints(trunkPoints || spineControlPoints);
  let pelvicTiltDeg = 0;
  let lumbarBendDeg = 0;
  let thoracicBendDeg = 0;
  let hasSpineContour = false;

  if (normTrunk) {
    hasSpineContour = true;
    const P0 = toLocal(normTrunk.p0); // 下腰
    const P1 = toLocal(normTrunk.p1); // 上腰
    const P2 = toLocal(normTrunk.p2); // 中背
    const P3 = toLocal(normTrunk.p3); // 上背

    // 骨盆／下腰傾角：P0->P1 與垂直向上 (+Y) 之夾角
    pelvicTiltDeg = Math.atan2(P1.x - P0.x, P1.y - P0.y) * RAD_TO_DEG;

    // 下背（腰椎）彎曲角：P0->P1 轉至 P1->P2 之有號前屈角
    lumbarBendDeg = signedFlexionTurnDeg(P1.x - P0.x, P1.y - P0.y, P2.x - P1.x, P2.y - P1.y);

    // 上背（胸椎）彎曲角：P1->P2 轉至 P2->P3 之有號前屈角
    thoracicBendDeg = signedFlexionTurnDeg(P2.x - P1.x, P2.y - P1.y, P3.x - P2.x, P3.y - P2.y);
  } else {
    pelvicTiltDeg = clamp(72 - trunkAngleDeg, -25, 25);
    lumbarBendDeg = trunkAngleDeg < 60 ? 20 : 8;
    thoracicBendDeg = trunkAngleDeg < 60 ? 24 : 16;
  }

  // 防呆警告（已依需求移除膝蓋彎曲檢查）
  const warnings = [];
  let postureValid = true;
  let invalidReason = null;

  if (!isHorizontalLegs) {
    postureValid = false;
    invalidReason = 'NOT_HORIZONTAL_LEGS';
    warnings.push({
      code: 'NOT_HORIZONTAL_LEGS',
      severity: 'warn',
      message: `偵測到雙腿呈傾斜／垂直方向（${Math.round(phoneTiltDeg)}°），可能為照片旋轉 90° 或站姿；請點「⟳ 旋轉 90°」使雙腿水平朝左或朝右`,
    });
  } else {
    if (Math.abs(phoneTiltDeg) > 12) {
      warnings.push({
        code: 'PHONE_TILT',
        severity: 'info',
        message: `手機鏡頭略微傾斜（${Math.round(phoneTiltDeg)}°），建議保持水平拍攝`,
      });
    }
    if (trunkAngleDeg > 98) {
      warnings.push({
        code: 'NOT_BENT_YET',
        severity: 'info',
        message: '受測者軀幹向後傾，請先請受測者向前伸展至最大舒適幅度再判讀',
      });
    }
    if (!hasSpineContour) {
      warnings.push({
        code: 'NO_CONTOUR',
        severity: 'warn',
        message: '背部輪廓訊號較弱，建議點「定格微調」或「手動標點」調整背部 4 點',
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
