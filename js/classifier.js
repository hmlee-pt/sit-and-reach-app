/**
 * 坐姿體前屈（Type A–H）核心生物力學特徵提取與分類引擎
 * 純函式設計，100% 於手機瀏覽器本機運算，零網路請求。
 *
 * v2 演算法校準重點：
 * 1. 校正 MediaPipe 足跟(heel)→腳尖(footIndex) 之固有解剖斜角（~16°），
 *    避免正常 90° 足背屈被誤判為小腿緊繃（Type B / Type G）。
 * 2. 以平滑連續權重取代生硬門檻跳躍，提升邊界姿勢之信心度合理性。
 * 3. 新增雙腿水平防呆閘門（|legAngle| > 35° 時攔截旋轉 90° 照片或站姿，避免輸出錯誤 Type）。
 */

import { TYPE_ORDER, TYPES_DATA } from './types-data.js';

// MediaPipe Pose 33 關鍵點索引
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

// 真人足部解剖校正：足跟位於腳底後方、腳尖位於腳背前方，
// 即使腳底完全垂直於小腿（90° 正常背屈），heel->footIndex 斜線夾角仍約 106°~112°。
export const HEEL_TOE_ANATOMICAL_OFFSET_DEG = 16;

// 明確小腿緊繃（蹠屈）之校正後踝角參考門檻
export const CALF_TIGHT_THRESHOLD_DEG = 116;

function clamp(val, min, max) {
  return Math.max(min, Math.min(max, val));
}

/**
 * 計算兩向量間夾角（0..180°）
 */
function angleBetweenDeg(ax, ay, bx, by) {
  const la = Math.hypot(ax, ay);
  const lb = Math.hypot(bx, by);
  if (la < 1e-6 || lb < 1e-6) return 0;
  const cos = clamp((ax * bx + ay * by) / (la * lb), -1, 1);
  return Math.acos(cos) * RAD_TO_DEG;
}

/**
 * 計算從向量 A 旋轉到向量 B 的有號前屈轉角（病患局部座標：+X 朝腳尖，+Y 朝上）
 * 正值 = 順時針向前彎曲（凸圓弧 flexion）
 * 零值 = 直線（平直 flat）
 * 負值 = 逆時針向內凹陷（前凸 lordosis）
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
 * 從 33 個骨架關鍵點自動選擇最清楚的側面（左或右）
 */
export function selectProfileSide(landmarks) {
  if (!Array.isArray(landmarks) || landmarks.length < 33) {
    return null;
  }

  const leftKeys = [
    LANDMARK.LEFT_SHOULDER,
    LANDMARK.LEFT_HIP,
    LANDMARK.LEFT_KNEE,
    LANDMARK.LEFT_ANKLE,
    LANDMARK.LEFT_FOOT_INDEX,
    LANDMARK.LEFT_WRIST,
  ];
  const rightKeys = [
    LANDMARK.RIGHT_SHOULDER,
    LANDMARK.RIGHT_HIP,
    LANDMARK.RIGHT_KNEE,
    LANDMARK.RIGHT_ANKLE,
    LANDMARK.RIGHT_FOOT_INDEX,
    LANDMARK.RIGHT_WRIST,
  ];

  const sumVis = (keys) =>
    keys.reduce((acc, idx) => acc + (landmarks[idx]?.visibility ?? 1), 0);

  const leftScore = sumVis(leftKeys);
  const rightScore = sumVis(rightKeys);

  const side = leftScore >= rightScore ? 'left' : 'right';
  const pick = (lIdx, rIdx) => landmarks[side === 'left' ? lIdx : rIdx];

  const joints = {
    ear: pick(LANDMARK.LEFT_EAR, LANDMARK.RIGHT_EAR),
    shoulder: pick(LANDMARK.LEFT_SHOULDER, LANDMARK.RIGHT_SHOULDER),
    elbow: pick(LANDMARK.LEFT_ELBOW, LANDMARK.RIGHT_ELBOW),
    wrist: pick(LANDMARK.LEFT_WRIST, LANDMARK.RIGHT_WRIST),
    index: pick(LANDMARK.LEFT_INDEX, LANDMARK.RIGHT_INDEX),
    hip: pick(LANDMARK.LEFT_HIP, LANDMARK.RIGHT_HIP),
    knee: pick(LANDMARK.LEFT_KNEE, LANDMARK.RIGHT_KNEE),
    ankle: pick(LANDMARK.LEFT_ANKLE, LANDMARK.RIGHT_ANKLE),
    heel: pick(LANDMARK.LEFT_HEEL, LANDMARK.RIGHT_HEEL),
    footIndex: pick(LANDMARK.LEFT_FOOT_INDEX, LANDMARK.RIGHT_FOOT_INDEX),
  };

  const coreJoints = [joints.shoulder, joints.hip, joints.knee, joints.ankle, joints.footIndex];
  const minVisibility = Math.min(...coreJoints.map((j) => j?.visibility ?? 1));
  const outOfFrame = coreJoints.some(
    (j) => !j || j.x < 0.01 || j.x > 0.99 || j.y < 0.01 || j.y > 0.99
  );

  // 偵測面向方向（+1 面朝右，-1 面朝左）；若腿偏垂直則退回肩/腳尖水平差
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
 * 提取六項標準化生物力學指標
 * @param {object} params
 * @param {object} params.joints - 側面關節點（歸一化座標 0..1）
 * @param {number} params.facingDir - +1 面朝右，-1 面朝左
 * @param {object|null} params.spineControlPoints - { sacrum, lumbar, thoracic, cervical }
 * @param {number} [params.aspectRatio=1] - 畫面寬高比 width / height
 * @param {boolean} [params.isManualPoints=false] - 是否為手動標點（手動標足底垂直時不套用 MediaPipe 斜角偏移）
 */
export function extractBiomechanicalMetrics({
  joints,
  facingDir,
  spineControlPoints = null,
  aspectRatio = 1,
  isManualPoints = false,
}) {
  if (!joints || !joints.hip || !joints.shoulder || !joints.knee || !joints.ankle || !joints.footIndex) {
    return null;
  }

  // 1. 轉入等比例空間（修正直式/橫式/平板寬高比）
  const toIso = (p) => ({ x: p.x * aspectRatio, y: p.y });
  const hIso = toIso(joints.hip);
  const aIso = toIso(joints.ankle);

  // 2. 檢查雙腿是否大致水平（防呆：攔截旋轉 90° 照片或站姿體前屈）
  const rawLegDx = (aIso.x - hIso.x) * facingDir;
  const rawLegDy = -(aIso.y - hIso.y); // +Y 向上
  const legLength = Math.hypot(rawLegDx, rawLegDy);
  if (legLength < 0.05) return null;

  const rawTiltRad = Math.atan2(rawLegDy, rawLegDx);
  const phoneTiltDeg = rawTiltRad * RAD_TO_DEG;

  const isHorizontalLegs = Math.abs(phoneTiltDeg) <= 35;

  // 在合理傾角內自動水平補償
  const clampedTiltRad = clamp(rawTiltRad, -18 * DEG_TO_RAD, 18 * DEG_TO_RAD);
  const cosT = Math.cos(-clampedTiltRad);
  const sinT = Math.sin(-clampedTiltRad);

  // 病患局部座標：原點=髖、+X=沿腿朝腳尖、+Y=垂直地板向上、長度以腿長歸一化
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
  const knee = toLocal(joints.knee);
  const ankle = toLocal(joints.ankle);
  const heel = joints.heel && (joints.heel.visibility ?? 1) > 0.35 ? toLocal(joints.heel) : null;
  const footIndex = toLocal(joints.footIndex);
  const wrist = joints.wrist ? toLocal(joints.wrist) : null;
  const elbow = joints.elbow ? toLocal(joints.elbow) : null;
  const indexFinger =
    joints.index && (joints.index.visibility ?? 1) > 0.35 ? toLocal(joints.index) : null;

  // (1) 膝關節伸直角度（180° = 完全打直）
  const kneeAngleDeg = angleBetweenDeg(
    hip.x - knee.x,
    hip.y - knee.y,
    ankle.x - knee.x,
    ankle.y - knee.y
  );

  // (2) 踝關節背屈／蹠屈角度（已校準 MediaPipe 足部斜角）
  // 正常足背屈：約 75°~108°；明確小腿緊繃呈蹠屈：>= 116°
  let rawAnkleAngleDeg;
  let ankleAngleDeg;
  if (heel) {
    rawAnkleAngleDeg = angleBetweenDeg(
      knee.x - ankle.x,
      knee.y - ankle.y,
      footIndex.x - heel.x,
      footIndex.y - heel.y
    );
    const offset = isManualPoints ? 0 : HEEL_TOE_ANATOMICAL_OFFSET_DEG;
    ankleAngleDeg = clamp(rawAnkleAngleDeg - offset, 60, 175);
  } else {
    rawAnkleAngleDeg = angleBetweenDeg(
      knee.x - ankle.x,
      knee.y - ankle.y,
      footIndex.x - ankle.x,
      footIndex.y - ankle.y
    );
    const offset = isManualPoints ? 0 : 12;
    ankleAngleDeg = clamp(rawAnkleAngleDeg - offset, 60, 175);
  }

  // (3) 指尖距腳尖比例（reachRatio >= 0.92 表示可碰觸或超過腳尖）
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

  // (4) 整體軀幹前屈角度（hip->shoulder 與水平腿軸 +X 夾角：小=深彎，大=直立）
  const trunkAngleDeg = Math.atan2(shoulder.y - hip.y, shoulder.x - hip.x) * RAD_TO_DEG;

  // (5) 背部曲線指標（薦骨/骨盆傾角、下背腰椎曲度、上背胸椎曲度）
  let pelvicTiltDeg = 0;
  let lumbarBendDeg = 0;
  let thoracicBendDeg = 0;
  let hasSpineContour = false;

  if (
    spineControlPoints &&
    spineControlPoints.sacrum &&
    spineControlPoints.lumbar &&
    spineControlPoints.thoracic &&
    spineControlPoints.cervical
  ) {
    hasSpineContour = true;
    const S = toLocal(spineControlPoints.sacrum);
    const L = toLocal(spineControlPoints.lumbar);
    const T = toLocal(spineControlPoints.thoracic);
    const C = toLocal(spineControlPoints.cervical);

    // 薦骨/骨盆傾角：S->L 與垂直向上 (+Y) 之夾角
    // 正值 = 前傾（腿後肌正常/柔軟）；負值 = 後傾（腿後肌緊繃）
    pelvicTiltDeg = Math.atan2(L.x - S.x, L.y - S.y) * RAD_TO_DEG;

    // 下背（腰椎）彎曲角：正值 = 正常圓弧；~0 = 平直緊繃；負值 = 內凹前凸（Type H）
    lumbarBendDeg = signedFlexionTurnDeg(L.x - S.x, L.y - S.y, T.x - L.x, T.y - L.y);

    // 上背（胸椎）彎曲角：過大正值（>=38°）= 上背過度圓拱拉長代償（Type E, F）
    thoracicBendDeg = signedFlexionTurnDeg(T.x - L.x, T.y - L.y, C.x - T.x, C.y - T.y);
  } else {
    // 無輪廓遮罩時採中性估算（不再強制偏向平直/G型）
    pelvicTiltDeg = clamp(72 - trunkAngleDeg, -25, 25);
    lumbarBendDeg = trunkAngleDeg < 60 ? 20 : 8;
    thoracicBendDeg = trunkAngleDeg < 60 ? 24 : 16;
  }

  // 防呆警告與姿勢有效性判斷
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
    if (kneeAngleDeg < 160) {
      warnings.push({
        code: 'KNEE_BENT',
        severity: 'warn',
        message: `膝蓋略為彎曲（${Math.round(kneeAngleDeg)}°），請提醒受測者雙膝完全伸直貼地`,
      });
    }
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
        message: '背部輪廓訊號較弱，建議點「定格微調」或「手動標點」調整背部 4 個控制點',
      });
    }
  }

  return {
    postureValid,
    invalidReason,
    kneeAngleDeg,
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

/**
 * 各 Type A–H 在六維生物力學特徵空間的原型中心 (mu)、容許標準差 (sigma) 與臨床權重 (w)
 */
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

/**
 * 依據六維生物力學指標進行 Type A–H 分類，回傳最佳判定、信心度與完整排名
 */
export function classifySitAndReach(metrics) {
  if (!metrics || metrics.postureValid === false) return null;

  // 平滑連續小腿緊繃機率：<= 108° 為 0，>= 124° 為 1（徹底消除 109° 懸崖誤判）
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

    // 臨床平滑區辨加權（符合 Kendall 定義之決定性特徵）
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

    // Type F 必須明顯前伸接近/觸及腳尖且骨盆未嚴重後傾
    if (code === 'F' && (metrics.reachRatio < 0.85 || isPosteriorPelvis)) {
      energy += 1.1;
    }
    // Type E 通常因腿後肌緊繃導致骨盆後傾且未達腳尖
    if (code === 'E' && metrics.pelvicTiltDeg > 8 && metrics.reachRatio > 0.94) {
      energy += 1.0;
    }

    rawEnergies[code] = energy;
  }

  // Softmax 轉為直覺信心度百分比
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

/**
 * 時間平滑濾波器（Temporal Smoother）
 */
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
        kneeAngleDeg: a * rawMetrics.kneeAngleDeg + (1 - a) * prev.kneeAngleDeg,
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
