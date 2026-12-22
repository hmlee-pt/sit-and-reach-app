/**
 * 坐姿體前屈 Type A–H 完整自動化測試套件（v3）
 * 驗證：
 * 1. Type A–H 八型端對端分類準確度（面向右＋含 MediaPipe 足部解剖斜角）
 * 2. 臉部朝左鏡像不變性（Type A–H 全 8 型面向左自動辨識與分類）
 * 3. 精簡 9 點手動標點模式（肩、髖、踝、腳尖、指尖 ＋ 背部 4 點，無膝蓋與足跟）朝右與朝左全 8 型驗證
 * 4. 回歸測試：正常腳踝（MediaPipe raw 112°）不會被誤判成 Type G / B
 * 5. 回歸測試：完全忽略膝關節是否伸直（即使膝蓋彎曲或省略膝關節，不跳 KNEE_BENT 且分類不受影響）
 * 6. 手機直式 9:16 寬高比不變性
 * 7. 旋轉 90° 垂直雙腿防呆閘門（NOT_HORIZONTAL_LEGS）與平滑濾波清空
 * 8. 人物遮罩背部外輪廓擷取（圓弧 vs 腰椎前凸凹陷 Lordosis）
 * 9. 鏡頭傾斜補償／警告、TemporalSmoother 收斂重設與異常空值容錯
 */

import {
  LANDMARK,
  HEEL_TOE_ANATOMICAL_OFFSET_DEG,
  ANKLE_TOE_OFFSET_DEG,
  unpadLandmarks,
  cropPaddedMask,
  suggestAutoRotationDeg,
  FacingDirectionStabilizer,
  selectProfileSide,
  refineDistalLandmarks,
  StabilityCaptureTracker,
  extractBiomechanicalMetrics,
  classifySitAndReach,
  TemporalSmoother,
} from '../js/classifier.js';
import { extractDorsalContour, buildFallbackTrunkPoints } from '../js/contour.js';
import {
  createDefaultView,
  clampView,
  imageToViewport,
  viewportToImage,
  zoomAtViewportPoint,
  panViewByViewportDelta,
  computeSubjectFocusView,
} from '../js/viewport.js';
import { TYPE_ORDER, TYPES_DATA } from '../js/types-data.js';

function buildSyntheticPose({
  facingDir = 1,
  aspectRatio = 16 / 9,
  hipScreen = { x: 0.3, y: 0.78 },
  legScale = 0.42,
  phoneTiltDeg = 0,
  kneeY = 0.0,
  ankleAngleDeg = 92,
  mode = 'auto', // 'auto' (含足跟 + 16° 解剖斜角) | 'manual9' (僅踝->腳尖 + 6° 偏移，無膝/無足跟)
  reachRatio = 0.98,
  trunkAngleDeg = 38,
  trunkLocal,
}) {
  const tiltRad = (phoneTiltDeg * Math.PI) / 180;
  const cosT = Math.cos(tiltRad);
  const sinT = Math.sin(tiltRad);

  const fromLocal = (pt) => {
    const rx = pt.x * cosT - pt.y * sinT;
    const ry = pt.x * sinT + pt.y * cosT;
    const isoX = hipScreen.x * aspectRatio + rx * legScale * facingDir;
    const isoY = hipScreen.y - ry * legScale;
    return {
      x: isoX / aspectRatio,
      y: isoY,
      z: 0,
      visibility: 0.96,
    };
  };

  const hipLocal = { x: 0, y: 0 };
  const kneeLocal = { x: 0.5, y: kneeY };
  const ankleLocal = { x: 1.0, y: 0 };
  const heelLocal = { x: 0.99, y: -0.06 };

  const footLen = 0.22;
  let footIndexLocal;
  if (mode === 'manual9') {
    const rawAnkleDeg = ankleAngleDeg + ANKLE_TOE_OFFSET_DEG;
    const thetaRad = ((rawAnkleDeg - 90) * Math.PI) / 180;
    footIndexLocal = {
      x: ankleLocal.x + Math.sin(thetaRad) * footLen,
      y: ankleLocal.y + Math.cos(thetaRad) * footLen,
    };
  } else {
    const rawAnkleDeg = ankleAngleDeg + HEEL_TOE_ANATOMICAL_OFFSET_DEG;
    const thetaRad = ((rawAnkleDeg - 90) * Math.PI) / 180;
    footIndexLocal = {
      x: heelLocal.x + Math.sin(thetaRad) * footLen,
      y: heelLocal.y + Math.cos(thetaRad) * footLen,
    };
  }

  const trunkLen = 0.62;
  const trunkRad = (trunkAngleDeg * Math.PI) / 180;
  const shoulderLocal = {
    x: Math.cos(trunkRad) * trunkLen,
    y: Math.sin(trunkRad) * trunkLen,
  };
  const earLocal = { x: shoulderLocal.x + 0.12, y: shoulderLocal.y + 0.1 };

  const targetHandX = reachRatio * footIndexLocal.x;
  const indexLocal = { x: targetHandX, y: Math.max(0.08, footIndexLocal.y * 0.9) };
  const wristLocal = { x: targetHandX - 0.07, y: indexLocal.y + 0.03 };
  const elbowLocal = {
    x: (shoulderLocal.x + wristLocal.x) / 2,
    y: (shoulderLocal.y + wristLocal.y) / 2,
  };

  const landmarks = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, z: 0, visibility: 0.1 }));
  const assignLeft = (idx, loc) => {
    landmarks[idx] = fromLocal(loc);
  };
  assignLeft(LANDMARK.LEFT_EAR, earLocal);
  assignLeft(LANDMARK.LEFT_SHOULDER, shoulderLocal);
  assignLeft(LANDMARK.LEFT_ELBOW, elbowLocal);
  assignLeft(LANDMARK.LEFT_WRIST, wristLocal);
  assignLeft(LANDMARK.LEFT_INDEX, indexLocal);
  assignLeft(LANDMARK.LEFT_HIP, hipLocal);
  assignLeft(LANDMARK.LEFT_KNEE, kneeLocal);
  assignLeft(LANDMARK.LEFT_ANKLE, ankleLocal);
  assignLeft(LANDMARK.LEFT_HEEL, heelLocal);
  assignLeft(LANDMARK.LEFT_FOOT_INDEX, footIndexLocal);

  // 純 9 點手動模式關節物件（不含 knee 與 heel）
  const manualJoints = {
    shoulder: fromLocal(shoulderLocal),
    hip: fromLocal(hipLocal),
    ankle: fromLocal(ankleLocal),
    footIndex: fromLocal(footIndexLocal),
    index: fromLocal(indexLocal),
  };

  const trunkPoints = trunkLocal
    ? {
        lowLumbar: fromLocal(trunkLocal.lowLumbar),
        upperLumbar: fromLocal(trunkLocal.upperLumbar),
        midBack: fromLocal(trunkLocal.midBack),
        upperBack: fromLocal(trunkLocal.upperBack),
      }
    : null;

  return { landmarks, manualJoints, trunkPoints };
}

function makeTrunkLocal(pelvicTiltDeg, lumbarBendDeg, thoracicBendDeg) {
  const seg = 0.22;
  const a1 = ((90 - pelvicTiltDeg) * Math.PI) / 180;
  const a2 = a1 - (lumbarBendDeg * Math.PI) / 180;
  const a3 = a2 - (thoracicBendDeg * Math.PI) / 180;

  const lowLumbar = { x: -0.08, y: 0.04 };
  const upperLumbar = { x: lowLumbar.x + Math.cos(a1) * seg, y: lowLumbar.y + Math.sin(a1) * seg };
  const midBack = { x: upperLumbar.x + Math.cos(a2) * seg, y: upperLumbar.y + Math.sin(a2) * seg };
  const upperBack = { x: midBack.x + Math.cos(a3) * seg, y: midBack.y + Math.sin(a3) * seg };
  return { lowLumbar, upperLumbar, midBack, upperBack };
}

const CANONICAL_CASES = [
  {
    expected: 'A',
    ankleAngleDeg: 90,
    reachRatio: 1.0,
    trunkAngleDeg: 36,
    trunkLocal: makeTrunkLocal(16, 28, 28),
  },
  {
    expected: 'B',
    ankleAngleDeg: 128,
    reachRatio: 0.9,
    trunkAngleDeg: 40,
    trunkLocal: makeTrunkLocal(14, 26, 28),
  },
  {
    expected: 'C',
    ankleAngleDeg: 92,
    reachRatio: 0.8,
    trunkAngleDeg: 55,
    trunkLocal: makeTrunkLocal(-15, 24, 26),
  },
  {
    expected: 'D',
    ankleAngleDeg: 90,
    reachRatio: 0.65,
    trunkAngleDeg: 76,
    trunkLocal: makeTrunkLocal(2, 3, 14),
  },
  {
    expected: 'E',
    ankleAngleDeg: 92,
    reachRatio: 0.8,
    trunkAngleDeg: 54,
    trunkLocal: makeTrunkLocal(-12, 4, 52),
  },
  {
    expected: 'F',
    ankleAngleDeg: 91,
    reachRatio: 0.99,
    trunkAngleDeg: 39,
    trunkLocal: makeTrunkLocal(16, 4, 54),
  },
  {
    expected: 'G',
    ankleAngleDeg: 129,
    reachRatio: 0.66,
    trunkAngleDeg: 75,
    trunkLocal: makeTrunkLocal(-14, 3, 16),
  },
  {
    expected: 'H',
    ankleAngleDeg: 92,
    reachRatio: 0.95,
    trunkAngleDeg: 45,
    trunkLocal: makeTrunkLocal(30, -16, 12),
  },
];

function buildSyntheticMask({ width = 160, height = 120, hip, shoulder, offsetFn, aspectRatio }) {
  const data = new Float32Array(width * height);
  const hIso = { x: hip.x * aspectRatio, y: hip.y };
  const sIso = { x: shoulder.x * aspectRatio, y: shoulder.y };
  const dx = sIso.x - hIso.x;
  const dy = sIso.y - hIso.y;
  const chordLen = Math.hypot(dx, dy);
  const ux = dx / chordLen;
  const uy = dy / chordLen;
  const nx = uy;
  const ny = -ux;

  for (let py = 0; py < height; py++) {
    const nyCoord = py / (height - 1);
    for (let px = 0; px < width; px++) {
      const nxCoord = px / (width - 1);
      const isoX = nxCoord * aspectRatio;
      const isoY = nyCoord;
      const rx = isoX - hIso.x;
      const ry = isoY - hIso.y;
      const t = (rx * ux + ry * uy) / chordLen;
      const d = (rx * nx + ry * ny) / chordLen;

      if (t >= -0.1 && t <= 1.05) {
        const dorsalBoundary = offsetFn(t);
        if (d >= -0.22 && d <= dorsalBoundary) {
          data[py * width + px] = 0.95;
        }
      }
    }
  }
  return data;
}

export function runAllTests() {
  const results = [];

  const test = (name, fn) => {
    try {
      fn();
      results.push({ name, passed: true });
    } catch (err) {
      results.push({ name, passed: false, error: err?.message || String(err) });
    }
  };

  const assert = (cond, msg) => {
    if (!cond) throw new Error(msg || 'Assertion failed');
  };

  // 1. 臨床資料完整性
  test('TYPES_DATA 包含完整 Type A–H 與向量 SVG', () => {
    assert(TYPE_ORDER.length === 8, '預期應有 8 種分類');
    for (const code of TYPE_ORDER) {
      const item = TYPES_DATA[code];
      assert(item && item.code === code, `缺少 Type ${code}`);
      assert(item.svg.includes('<svg') && item.svg.includes('</svg>'), `Type ${code} 缺少有效 SVG`);
      assert(item.keyCues.length >= 2, `Type ${code} 缺少臨床特徵說明`);
    }
  });

  // 2. Type A–H 端對端自動分類準確度（面向右）
  for (const c of CANONICAL_CASES) {
    test(`自動模式分類準確度：Type ${c.expected}（臉朝右，16:9）`, () => {
      const { landmarks, trunkPoints } = buildSyntheticPose({
        ...c,
        facingDir: 1,
        aspectRatio: 16 / 9,
      });
      const profile = selectProfileSide(landmarks);
      assert(profile && profile.facingDir === 1, '面向右偵測錯誤');
      const metrics = extractBiomechanicalMetrics({
        joints: profile.joints,
        facingDir: profile.facingDir,
        trunkPoints,
        aspectRatio: 16 / 9,
      });
      assert(metrics.postureValid === true, '標準坐姿應判定為有效姿勢');
      const res = classifySitAndReach(metrics);
      assert(res.type === c.expected, `預期 Type ${c.expected}，實得 Type ${res.type}`);
      assert(res.confidence >= 0.45, `Type ${c.expected} 信心度過低：${res.confidence}`);
    });
  }

  // 3. 臉部朝左鏡像不變性（全 8 型自動辨識）
  for (const c of CANONICAL_CASES) {
    test(`臉部朝左鏡像辨識：Type ${c.expected}（自動偵測 facingDir=-1）`, () => {
      const { landmarks, trunkPoints } = buildSyntheticPose({
        ...c,
        facingDir: -1,
        hipScreen: { x: 0.72, y: 0.78 },
        aspectRatio: 16 / 9,
      });
      const profile = selectProfileSide(landmarks);
      assert(profile && profile.facingDir === -1, '臉部朝左偵測失敗');
      const metrics = extractBiomechanicalMetrics({
        joints: profile.joints,
        facingDir: profile.facingDir,
        trunkPoints,
        aspectRatio: 16 / 9,
      });
      const res = classifySitAndReach(metrics);
      assert(res.type === c.expected, `臉朝左預期 Type ${c.expected}，實得 Type ${res.type}`);
    });
  }

  // 4. 精簡 9 點手動標點模式（無膝蓋、無足跟，僅 3 關節 + 腳尖/指尖 + 4 背部點）朝右與朝左全 8 型驗證
  test('精簡 9 點手動模式（朝右 & 朝左，無膝蓋與足跟）：Type A–H 全 8 型皆準確判定', () => {
    for (const facingDir of [1, -1]) {
      for (const c of CANONICAL_CASES) {
        const { manualJoints, trunkPoints } = buildSyntheticPose({
          ...c,
          facingDir,
          hipScreen: facingDir === 1 ? { x: 0.28, y: 0.78 } : { x: 0.72, y: 0.78 },
          mode: 'manual9',
        });
        const metrics = extractBiomechanicalMetrics({
          joints: manualJoints,
          facingDir,
          trunkPoints,
          aspectRatio: 16 / 9,
          isManualPoints: true,
        });
        assert(metrics && metrics.postureValid === true, `9 點模式 Type ${c.expected} 失敗`);
        const res = classifySitAndReach(metrics);
        assert(
          res.type === c.expected,
          `9 點模式（facing=${facingDir}）預期 Type ${c.expected}，實得 Type ${res.type}（踝=${metrics.ankleAngleDeg.toFixed(1)}°）`
        );
      }
    }
  });

  // 5. 回歸驗證：正常腳踝（MediaPipe raw 112°）不會被誤判成 Type G
  test('回歸驗證：正常腳踝（MediaPipe raw 112°）之 Type C 與 Type D 不誤判為 Type G', () => {
    for (const code of ['C', 'D']) {
      const c = CANONICAL_CASES.find((x) => x.expected === code);
      const { landmarks, trunkPoints } = buildSyntheticPose({
        ...c,
        ankleAngleDeg: 112 - HEEL_TOE_ANATOMICAL_OFFSET_DEG,
      });
      const profile = selectProfileSide(landmarks);
      const metrics = extractBiomechanicalMetrics({
        joints: profile.joints,
        facingDir: profile.facingDir,
        trunkPoints,
        aspectRatio: 16 / 9,
      });
      const res = classifySitAndReach(metrics);
      assert(res.type === code, `預期 Type ${code}，實得 Type ${res.type}`);
    }
  });

  // 6. 回歸驗證：完全忽略膝關節是否伸直
  test('忽略膝關節伸直檢查：膝蓋大幅彎曲仍不跳 KNEE_BENT 警告且正常分類 Type A', () => {
    const { landmarks, trunkPoints } = buildSyntheticPose({
      ...CANONICAL_CASES[0],
      kneeY: 0.22, // 膝蓋大幅彎曲離地
    });
    const profile = selectProfileSide(landmarks);
    const metrics = extractBiomechanicalMetrics({
      joints: profile.joints,
      facingDir: profile.facingDir,
      trunkPoints,
      aspectRatio: 16 / 9,
    });
    assert(
      !metrics.warnings.some((w) => w.code === 'KNEE_BENT'),
      '不應再發出 KNEE_BENT 警告'
    );
    assert(classifySitAndReach(metrics).type === 'A', '膝蓋彎曲不應影響 Type A 判定');
  });

  // 7. 直式手機（9:16）寬高比不變性
  test('直式手機（9:16）寬高比不變性：Type A / C / F / G / H', () => {
    for (const code of ['A', 'C', 'F', 'G', 'H']) {
      const c = CANONICAL_CASES.find((x) => x.expected === code);
      const { landmarks, trunkPoints } = buildSyntheticPose({
        ...c,
        facingDir: 1,
        hipScreen: { x: 0.22, y: 0.75 },
        legScale: 0.28,
        aspectRatio: 9 / 16,
      });
      const profile = selectProfileSide(landmarks);
      const metrics = extractBiomechanicalMetrics({
        joints: profile.joints,
        facingDir: profile.facingDir,
        trunkPoints,
        aspectRatio: 9 / 16,
      });
      const res = classifySitAndReach(metrics);
      assert(res.type === code, `直式 9:16 預期 Type ${code}，實得 Type ${res.type}`);
    }
  });

  // 8. 旋轉 90° 照片 / 站姿防呆閘門
  test('防呆閘門：旋轉 90° 垂直雙腿被攔截（NOT_HORIZONTAL_LEGS）且清空平滑濾波', () => {
    const c = CANONICAL_CASES.find((x) => x.expected === 'C');
    const { landmarks, trunkPoints } = buildSyntheticPose({
      ...c,
      hipScreen: { x: 0.35, y: 0.3 },
      phoneTiltDeg: -88,
    });
    const profile = selectProfileSide(landmarks);
    const metrics = extractBiomechanicalMetrics({
      joints: profile.joints,
      facingDir: profile.facingDir,
      trunkPoints,
      aspectRatio: 16 / 9,
    });
    assert(metrics.postureValid === false && metrics.invalidReason === 'NOT_HORIZONTAL_LEGS');
    assert(classifySitAndReach(metrics) === null);

    const smoother = new TemporalSmoother({ alpha: 0.4, minStableFrames: 2 });
    const valid = buildSyntheticPose(c);
    const vp = selectProfileSide(valid.landmarks);
    const vm = extractBiomechanicalMetrics({
      joints: vp.joints,
      facingDir: vp.facingDir,
      trunkPoints: valid.trunkPoints,
      aspectRatio: 16 / 9,
    });
    assert(smoother.update(vm)?.type === 'C');
    assert(smoother.update(metrics) === null && smoother.smoothedMetrics === null);
  });

  // 9. 人物遮罩背部外輪廓擷取（圓弧 vs 前凸凹陷）
  test('遮罩輪廓擷取：正確抽出肩髖間 4 個背部點並分辨圓弧與腰椎前凸（Lordosis）', () => {
    const aspectRatio = 16 / 9;
    const hip = { x: 0.3, y: 0.78 };
    const shoulder = { x: 0.5, y: 0.45 };

    const convexMask = buildSyntheticMask({
      hip,
      shoulder,
      aspectRatio,
      offsetFn: (t) => 0.14 + 0.16 * Math.sin(Math.PI * Math.max(0, Math.min(1, t))),
    });
    const convexRes = extractDorsalContour({
      maskData: convexMask,
      maskWidth: 160,
      maskHeight: 120,
      hip,
      shoulder,
      facingDir: 1,
      aspectRatio,
    });
    assert(convexRes && convexRes.quality === 'good' && convexRes.trunkPoints.lowLumbar);

    const lordosisMask = buildSyntheticMask({
      hip,
      shoulder,
      aspectRatio,
      offsetFn: (t) => 0.24 - 0.14 * Math.sin(Math.PI * Math.max(0, Math.min(1, t))),
    });
    const lordosisRes = extractDorsalContour({
      maskData: lordosisMask,
      maskWidth: 160,
      maskHeight: 120,
      hip,
      shoulder,
      facingDir: 1,
      aspectRatio,
    });
    assert(lordosisRes && lordosisRes.quality === 'good');

    const { landmarks } = buildSyntheticPose({ ...CANONICAL_CASES[0], aspectRatio });
    const profile = selectProfileSide(landmarks);
    const convexMetrics = extractBiomechanicalMetrics({
      joints: profile.joints,
      facingDir: 1,
      trunkPoints: convexRes.trunkPoints,
      aspectRatio,
    });
    const lordosisMetrics = extractBiomechanicalMetrics({
      joints: profile.joints,
      facingDir: 1,
      trunkPoints: lordosisRes.trunkPoints,
      aspectRatio,
    });

    assert(convexMetrics.lumbarBendDeg > 10, `凸圓弧腰彎應 > 10°`);
    assert(lordosisMetrics.lumbarBendDeg < -6, `前凸凹陷腰彎應 < -6°`);
  });

  // 10. 手機傾斜補償與警告
  test('防呆檢查：手機傾斜 ±9° 仍正確判定，傾斜 15° 觸發 PHONE_TILT 警告', () => {
    const c = CANONICAL_CASES.find((x) => x.expected === 'D');
    const tiltedOk = buildSyntheticPose({ ...c, phoneTiltDeg: 9 });
    const p1 = selectProfileSide(tiltedOk.landmarks);
    const m1 = extractBiomechanicalMetrics({
      joints: p1.joints,
      facingDir: p1.facingDir,
      trunkPoints: tiltedOk.trunkPoints,
      aspectRatio: 16 / 9,
    });
    assert(classifySitAndReach(m1).type === 'D');

    const tiltedWarn = buildSyntheticPose({ ...c, phoneTiltDeg: 15 });
    const p2 = selectProfileSide(tiltedWarn.landmarks);
    const m2 = extractBiomechanicalMetrics({
      joints: p2.joints,
      facingDir: p2.facingDir,
      trunkPoints: tiltedWarn.trunkPoints,
      aspectRatio: 16 / 9,
    });
    assert(m2.warnings.some((w) => w.code === 'PHONE_TILT'));
  });

  // 11. 時間平滑濾波器收斂與重設
  test('TemporalSmoother 連續影格穩定收斂與重設', () => {
    const smoother = new TemporalSmoother({ alpha: 0.4, minStableFrames: 3 });
    const c = CANONICAL_CASES.find((x) => x.expected === 'E');
    const { landmarks, trunkPoints } = buildSyntheticPose(c);
    const profile = selectProfileSide(landmarks);
    const metrics = extractBiomechanicalMetrics({
      joints: profile.joints,
      facingDir: profile.facingDir,
      trunkPoints,
      aspectRatio: 16 / 9,
    });

    let out = null;
    for (let i = 0; i < 4; i++) {
      out = smoother.update(metrics);
    }
    assert(out.type === 'E' && out.isStable === true);
    smoother.reset();
    assert(smoother.smoothedMetrics === null && smoother.stableCount === 0);
  });

  // 12. 異常／空值輸入容錯
  test('異常與空值輸入容錯（不拋出未捕捉例外）', () => {
    assert(selectProfileSide(null) === null);
    assert(selectProfileSide([]) === null);
    assert(extractBiomechanicalMetrics({ joints: null, facingDir: 1 }) === null);
    assert(classifySitAndReach(null) === null);
    assert(extractDorsalContour({ maskData: null }) === null);
    const fb = buildFallbackTrunkPoints({ x: 0.3, y: 0.7 }, { x: 0.5, y: 0.4 }, 1, 16 / 9);
    assert(fb.lowLumbar && fb.upperLumbar && fb.midBack && fb.upperBack);
  });

  // 13. v4 新增：自動偵測 ±90° 旋轉方向（確保肩朝上、雙腿水平）
  test('v4 自動轉正 90°：精準判別水平（0°）、左側地板（270°）與右側地板（90°）', () => {
    // 正常水平長坐
    assert(
      suggestAutoRotationDeg(
        { hip: { x: 0.3, y: 0.75 }, ankle: { x: 0.75, y: 0.75 }, shoulder: { x: 0.45, y: 0.45 } },
        16 / 9
      ) === 0,
      '正常水平坐姿應回傳 0°'
    );
    // 左側垂直地墊（肩在髖右側、腳朝下，同實測截圖）=> 應逆時針轉 90°（270°）
    assert(
      suggestAutoRotationDeg(
        { hip: { x: 0.31, y: 0.37 }, ankle: { x: 0.32, y: 0.58 }, shoulder: { x: 0.6, y: 0.4 } },
        9 / 16
      ) === 270,
      '左側垂直地墊應回傳 270°'
    );
    // 右側垂直地墊（肩在髖左側、腳朝下）=> 應順時針轉 90°（90°）
    assert(
      suggestAutoRotationDeg(
        { hip: { x: 0.7, y: 0.37 }, ankle: { x: 0.69, y: 0.58 }, shoulder: { x: 0.4, y: 0.4 } },
        9 / 16
      ) === 90,
      '右側垂直地墊應回傳 90°'
    );
  });

  // 14. v4 新增：末端關節防內縮校準（指尖誤縮至手肘/前臂、腳尖誤縮至腳踝後方）
  test('v4 末端關節防內縮校準：自動修正縮回前臂的指尖與縮回腳踝後方的腳尖', () => {
    const c = CANONICAL_CASES[0];
    const { landmarks } = buildSyntheticPose({ ...c, facingDir: 1, aspectRatio: 16 / 9 });
    const trueWrist = { ...landmarks[LANDMARK.LEFT_WRIST] };
    // 故意把食指拉回手肘附近（模擬 lite 模型誤縮）
    landmarks[LANDMARK.LEFT_INDEX] = {
      ...landmarks[LANDMARK.LEFT_ELBOW],
      visibility: 0.9,
    };
    landmarks[LANDMARK.LEFT_PINKY] = {
      ...landmarks[LANDMARK.LEFT_ELBOW],
      visibility: 0.9,
    };
    // 故意把腳尖縮回腳踝後方
    landmarks[LANDMARK.LEFT_FOOT_INDEX] = {
      x: landmarks[LANDMARK.LEFT_ANKLE].x - 0.08,
      y: landmarks[LANDMARK.LEFT_ANKLE].y,
      visibility: 0.9,
    };

    const rawProfile = selectProfileSide(landmarks);
    const refined = refineDistalLandmarks(landmarks, rawProfile, { aspectRatio: 16 / 9 });

    assert(
      refined.joints.index.x > trueWrist.x,
      `修正後指尖 x(${refined.joints.index.x.toFixed(3)}) 應位於手腕 x(${trueWrist.x.toFixed(3)}) 前方`
    );
    assert(
      refined.joints.footIndex.x >= refined.joints.ankle.x &&
        refined.joints.footIndex.y < refined.joints.ankle.y,
      '修正後腳尖應位於腳踝前上方而非腳踝後方'
    );
  });

  // 15. v4 新增：畫面穩定 1.2 秒自動拍照偵測器
  test('v4 穩定自動拍照追蹤器：穩定滿 1200ms 觸發拍照、晃動立即歸零重計', () => {
    const tracker = new StabilityCaptureTracker({ holdMs: 1200, maxJitter: 0.018 });
    const baseJoints = {
      shoulder: { x: 0.45, y: 0.42 },
      hip: { x: 0.28, y: 0.76 },
      ankle: { x: 0.76, y: 0.76 },
      footIndex: { x: 0.78, y: 0.60 },
    };

    const s0 = tracker.update({ joints: baseJoints, valid: true, nowMs: 1000 });
    assert(s0.progress === 0 && s0.shouldCapture === false);

    const sMid = tracker.update({
      joints: { ...baseJoints, shoulder: { x: 0.452, y: 0.421 } },
      valid: true,
      nowMs: 1600,
    });
    assert(sMid.progress >= 0.49 && sMid.progress <= 0.51 && sMid.shouldCapture === false);

    // 突然大幅晃動 => 歸零重計
    const sShake = tracker.update({
      joints: { ...baseJoints, shoulder: { x: 0.56, y: 0.42 } },
      valid: true,
      nowMs: 1800,
    });
    assert(sShake.progress === 0 && sShake.shouldCapture === false, '晃動時應重設進度為 0');

    // 重新穩定滿 1200ms => 觸發自動拍照
    const stablePose = { ...baseJoints, shoulder: { x: 0.561, y: 0.42 } };
    const sDone = tracker.update({ joints: stablePose, valid: true, nowMs: 3050 });
    assert(sDone.progress === 1 && sDone.shouldCapture === true, '穩定滿 1.2 秒應觸發自動拍照');

    // 確認不會重複連拍
    const sAfter = tracker.update({ joints: stablePose, valid: true, nowMs: 3200 });
    assert(sAfter.shouldCapture === false, '觸發後不應重複連拍');
  });

  // 16. v5 新增：縮放與平移座標正逆轉換零漂移
  test('v5 相片縮放座標正逆轉換：2.5x 縮放與平移後誤差 < 1e-6 且不超出影像邊界', () => {
    const view = clampView({ zoom: 2.5, cx: 0.62, cy: 0.44 });
    const imgPt = { x: 0.71, y: 0.52 };
    const vp = imageToViewport(imgPt, view);
    const back = viewportToImage(vp, view);
    assert(
      Math.abs(back.x - imgPt.x) < 1e-6 && Math.abs(back.y - imgPt.y) < 1e-6,
      '縮放正逆轉換出現座標漂移'
    );

    // 過度平移應被安全限制於邊界內（不露出黑邊）
    const panned = panViewByViewportDelta(view, 5.0, -5.0);
    const half = 0.5 / panned.zoom;
    assert(panned.cx >= half - 1e-6 && panned.cy <= 1 - half + 1e-6, '平移未正確限制於影像邊界內');
  });

  // 17. v5 新增：雙指捏合焦點縮放不跑位
  test('v5 雙指捏合焦點縮放：放大前後焦點對應之原圖位置保持鎖定', () => {
    const startView = createDefaultView();
    const anchor = { x: 0.72, y: 0.38 };
    const beforeImg = viewportToImage(anchor, startView);
    const zoomed = zoomAtViewportPoint(startView, 3.0, anchor.x, anchor.y);
    const afterImg = viewportToImage(anchor, zoomed);
    assert(
      Math.abs(afterImg.x - beforeImg.x) < 1e-5 && Math.abs(afterImg.y - beforeImg.y) < 1e-5,
      '雙指焦點縮放後原圖焦點跑位'
    );
  });

  // 18. v5 新增：自動聚焦受測者（針對直式照片中僅佔中央區域的受測者自動放大）
  test('v5 自動聚焦受測者：直式畫面中央受測者自動放大聚焦且完整包含 9 點', () => {
    const joints = {
      shoulder: { x: 0.46, y: 0.50 },
      hip: { x: 0.30, y: 0.61 },
      ankle: { x: 0.72, y: 0.62 },
      footIndex: { x: 0.76, y: 0.56 },
      index: { x: 0.79, y: 0.55 },
    };
    const trunkPoints = {
      lowLumbar: { x: 0.28, y: 0.58 },
      upperLumbar: { x: 0.31, y: 0.55 },
      midBack: { x: 0.36, y: 0.52 },
      upperBack: { x: 0.42, y: 0.49 },
    };
    const focused = computeSubjectFocusView(joints, trunkPoints);
    assert(focused.zoom > 1.2, `預期自動聚焦倍率 > 1.2x，實得 ${focused.zoom.toFixed(2)}x`);
    // 確認所有 9 點均落在視口安全區內 (0.05..0.95)
    for (const pt of [...Object.values(joints), ...Object.values(trunkPoints)]) {
      const vp = imageToViewport(pt, focused);
      assert(vp.x > 0.05 && vp.x < 0.95 && vp.y > 0.05 && vp.y < 0.95, '自動聚焦裁切掉受測者節點');
    }
  });

  // 19. v6 新增：面向遲滯防抖動器（杜絕朝左／朝右來回跳動）
  test('v6 面向防抖動器：短暫反向雜訊不跳動，連續 6 幀明確反轉才切換方向', () => {
    const stab = new FacingDirectionStabilizer({ minFlipFrames: 6, minFlipConfidence: 1.2 });
    assert(stab.update(1, 2.5) === 1, '初始應鎖定朝右 (+1)');
    // 連續 4 幀偶發反向雜訊 -> 應維持 +1 不閃跳
    for (let i = 0; i < 4; i++) {
      assert(stab.update(-1, 2.0) === 1, '短暫雜訊不應翻轉方向');
    }
    // 回到正向一次 -> 計數歸零
    assert(stab.update(1, 2.0) === 1);
    // 連續 6 幀明確朝左 -> 第 6 幀才正式切換為 -1
    for (let i = 0; i < 5; i++) {
      assert(stab.update(-1, 2.5) === 1, '尚未滿 6 幀不應提前切換');
    }
    assert(stab.update(-1, 2.5) === -1, '連續滿 6 幀明確反轉應切換為朝左 (-1)');
  });

  // 20. v6 新增：腳尖浮空背景遮罩回吸校準（直接防範腳尖飄到右側空氣中）
  test('v6 腳尖前景回吸校準：浮在右側空氣中的腳尖自動收回貼緊腳掌前景邊界', () => {
    const c = CANONICAL_CASES[0];
    const { landmarks } = buildSyntheticPose({ ...c, facingDir: 1, aspectRatio: 16 / 9 });
    const ank = landmarks[LANDMARK.LEFT_ANKLE];
    // 建立合成遮罩：僅在 x <= ank.x + 0.04 區域有腳掌前景，其右側全為背景空氣 (0)
    const mw = 100;
    const mh = 80;
    const maskData = new Float32Array(mw * mh);
    const footRightEdgeX = ank.x + 0.04;
    for (let y = 0; y < mh; y++) {
      const ny = y / (mh - 1);
      for (let x = 0; x < mw; x++) {
        const nx = x / (mw - 1);
        if (nx >= ank.x - 0.15 && nx <= footRightEdgeX && ny >= ank.y - 0.18 && ny <= ank.y + 0.06) {
          maskData[y * mw + x] = 0.95;
        }
      }
    }

    // 故意讓腳尖飄到右側空氣中（footRightEdgeX + 0.09）
    landmarks[LANDMARK.LEFT_FOOT_INDEX] = {
      x: footRightEdgeX + 0.09,
      y: ank.y - 0.08,
      visibility: 0.9,
    };

    const rawProfile = selectProfileSide(landmarks);
    const refined = refineDistalLandmarks(landmarks, rawProfile, {
      maskData,
      maskWidth: mw,
      maskHeight: mh,
      aspectRatio: 16 / 9,
    });

    assert(
      refined.joints.footIndex.x <= footRightEdgeX + 0.015,
      `回吸後腳尖 x(${refined.joints.footIndex.x.toFixed(3)}) 應貼回真實腳掌邊界 (${footRightEdgeX.toFixed(3)}) 附近`
    );
  });

  // 21. v6 新增：10% 補白緩衝畫布座標與遮罩精準還原
  test('v6 10% 緩衝畫布座標與遮罩還原：原圖關鍵點與裁切遮罩誤差 < 1e-6', () => {
    const padInfo = { padX: 100, padY: 50, origW: 1000, origH: 500, paddedW: 1200, paddedH: 600 };
    // 原圖中心 (0.5, 0.5) 在補白畫布中亦為 (600/1200, 300/600) = (0.5, 0.5)
    // 原圖右下角 (0.9, 0.8) 在補白畫布中為 ((100+900)/1200, (50+400)/600) = (1000/1200, 450/600)
    const padded = [{ x: 1000 / 1200, y: 450 / 600, z: 0, visibility: 1 }];
    const restored = unpadLandmarks(padded, padInfo);
    assert(
      Math.abs(restored[0].x - 0.9) < 1e-6 && Math.abs(restored[0].y - 0.8) < 1e-6,
      '補白關鍵點還原誤差過大'
    );

    const mockMask = new Float32Array(120 * 60).fill(0.8);
    const cropped = cropPaddedMask(mockMask, 120, 60, padInfo);
    assert(cropped.width === 100 && cropped.height === 50, '補白遮罩裁切尺寸不符');
  });

  const passedCount = results.filter((r) => r.passed).length;
  return {
    total: results.length,
    passed: passedCount,
    failed: results.length - passedCount,
    allPassed: passedCount === results.length,
    results,
  };
}
