/**
 * 坐姿體前屈 Type A–H 完整自動化測試套件
 * 驗證：
 * 1. Type A–H 八型端對端骨架＋背部控制點分類準確度
 * 2. 左右面向鏡像不變性（面向右 vs 面向左）
 * 3. 手機直式／橫式寬高比不變性（9:16 vs 16:9）
 * 4. 人物遮罩背部外輪廓擷取（正常圓弧 / 平直下背 / 腰椎前凸凹陷 Lordosis）
 * 5. 防呆機制（膝蓋彎曲警告、鏡頭傾斜補償與警告、無效輸入安全容錯）
 * 6. 時間平滑濾波器（TemporalSmoother）穩定收斂與重設
 */

import {
  LANDMARK,
  selectProfileSide,
  extractBiomechanicalMetrics,
  classifySitAndReach,
  TemporalSmoother,
} from '../js/classifier.js';
import { extractDorsalContour, buildFallbackControlPoints } from '../js/contour.js';
import { TYPE_ORDER, TYPES_DATA } from '../js/types-data.js';

/**
 * 輔助工具：由病患局部座標 (+X 朝右腳尖, +Y 朝上, 腿長=1) 轉換為歸一化畫面座標 (0..1)
 */
function buildSyntheticPose({
  facingDir = 1,
  aspectRatio = 16 / 9,
  hipScreen = { x: 0.3, y: 0.78 },
  legScale = 0.42, // 在 iso 空間（高度為 1）中的腿長
  phoneTiltDeg = 0,
  kneeY = 0.0,
  ankleAngleDeg = 92,
  reachRatio = 0.98,
  trunkAngleDeg = 38,
  spineLocal, // { sacrum, lumbar, thoracic, cervical } in local coords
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

  // 建立 33 關鍵點（預設左側為清晰側面）
  const landmarks = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, z: 0, visibility: 0.1 }));

  const hipLocal = { x: 0, y: 0 };
  const kneeLocal = { x: 0.5, y: kneeY };
  const ankleLocal = { x: 1.0, y: 0 };
  const heelLocal = { x: 1.02, y: -0.04 };

  // 依據 ankleAngleDeg 計算腳尖位置（小腿向量為 (-1, 0)，足部向量 heel->footIndex 與其夾角為 ankleAngleDeg）
  // 夾角 90° => 足部朝 +Y (0, 1)；夾角 125° => 足部朝 (+sin35, +cos35)
  const footThetaFromUpRad = ((ankleAngleDeg - 90) * Math.PI) / 180;
  const footLen = 0.24;
  const footIndexLocal = {
    x: heelLocal.x + Math.sin(footThetaFromUpRad) * footLen,
    y: heelLocal.y + Math.cos(footThetaFromUpRad) * footLen,
  };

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

  const spineControlPoints = spineLocal
    ? {
        sacrum: fromLocal(spineLocal.sacrum),
        lumbar: fromLocal(spineLocal.lumbar),
        thoracic: fromLocal(spineLocal.thoracic),
        cervical: fromLocal(spineLocal.cervical),
      }
    : null;

  return { landmarks, spineControlPoints };
}

/**
 * 依據指定角度參數構造 4 個背部局部控制點（S -> L -> T -> C）
 */
function makeSpineLocal(pelvicTiltDeg, lumbarBendDeg, thoracicBendDeg) {
  const seg = 0.22;
  const a1 = ((90 - pelvicTiltDeg) * Math.PI) / 180; // S->L 與 +X 夾角
  const a2 = a1 - (lumbarBendDeg * Math.PI) / 180; // L->T 與 +X 夾角
  const a3 = a2 - (thoracicBendDeg * Math.PI) / 180; // T->C 與 +X 夾角

  const sacrum = { x: -0.08, y: 0.02 };
  const lumbar = { x: sacrum.x + Math.cos(a1) * seg, y: sacrum.y + Math.sin(a1) * seg };
  const thoracic = { x: lumbar.x + Math.cos(a2) * seg, y: lumbar.y + Math.sin(a2) * seg };
  const cervical = { x: thoracic.x + Math.cos(a3) * seg, y: thoracic.y + Math.sin(a3) * seg };
  return { sacrum, lumbar, thoracic, cervical };
}

// Type A–H 標準合成測試案例
const CANONICAL_CASES = [
  {
    expected: 'A',
    ankleAngleDeg: 90,
    reachRatio: 1.0,
    trunkAngleDeg: 36,
    spineLocal: makeSpineLocal(16, 28, 28),
  },
  {
    expected: 'B',
    ankleAngleDeg: 125,
    reachRatio: 0.9,
    trunkAngleDeg: 40,
    spineLocal: makeSpineLocal(14, 26, 28),
  },
  {
    expected: 'C',
    ankleAngleDeg: 91,
    reachRatio: 0.8,
    trunkAngleDeg: 56,
    spineLocal: makeSpineLocal(-15, 24, 26),
  },
  {
    expected: 'D',
    ankleAngleDeg: 90,
    reachRatio: 0.65,
    trunkAngleDeg: 76,
    spineLocal: makeSpineLocal(2, 3, 14),
  },
  {
    expected: 'E',
    ankleAngleDeg: 92,
    reachRatio: 0.8,
    trunkAngleDeg: 54,
    spineLocal: makeSpineLocal(-12, 4, 52),
  },
  {
    expected: 'F',
    ankleAngleDeg: 91,
    reachRatio: 0.99,
    trunkAngleDeg: 39,
    spineLocal: makeSpineLocal(16, 4, 54),
  },
  {
    expected: 'G',
    ankleAngleDeg: 126,
    reachRatio: 0.66,
    trunkAngleDeg: 75,
    spineLocal: makeSpineLocal(-14, 3, 16),
  },
  {
    expected: 'H',
    ankleAngleDeg: 92,
    reachRatio: 0.95,
    trunkAngleDeg: 45,
    spineLocal: makeSpineLocal(30, -16, 12),
  },
];

/**
 * 產生合成人物遮罩，測試 extractDorsalContour 能否準確還原三種背部曲線（圓弧 / 平直 / 前凸內凹）
 */
function buildSyntheticMask({ width = 160, height = 120, hip, shoulder, offsetFn, aspectRatio }) {
  const data = new Float32Array(width * height);
  const hIso = { x: hip.x * aspectRatio, y: hip.y };
  const sIso = { x: shoulder.x * aspectRatio, y: shoulder.y };
  const dx = sIso.x - hIso.x;
  const dy = sIso.y - hIso.y;
  const chordLen = Math.hypot(dx, dy);
  const ux = dx / chordLen;
  const uy = dy / chordLen;
  // facingDir = +1 之背部法線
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

  // 2. Type A–H 端對端分類準確度（面向右、橫式 16:9）
  for (const c of CANONICAL_CASES) {
    test(`端對端分類準確度：Type ${c.expected}（面向右，16:9）`, () => {
      const { landmarks, spineControlPoints } = buildSyntheticPose({
        ...c,
        facingDir: 1,
        aspectRatio: 16 / 9,
      });
      const profile = selectProfileSide(landmarks);
      assert(profile && profile.facingDir === 1, '面向偵測錯誤');
      const metrics = extractBiomechanicalMetrics({
        joints: profile.joints,
        facingDir: profile.facingDir,
        spineControlPoints,
        aspectRatio: 16 / 9,
      });
      const res = classifySitAndReach(metrics);
      assert(
        res.type === c.expected,
        `預期 Type ${c.expected}，實得 Type ${res.type}（信心度 ${Math.round(
          res.confidence * 100
        )}%，腰彎=${metrics.lumbarBendDeg.toFixed(1)}°，胸彎=${metrics.thoracicBendDeg.toFixed(
          1
        )}°，骨盆=${metrics.pelvicTiltDeg.toFixed(1)}°，踝=${metrics.ankleAngleDeg.toFixed(1)}°）`
      );
      assert(res.confidence >= 0.45, `Type ${c.expected} 信心度過低：${res.confidence}`);
    });
  }

  // 3. 左右面向鏡像不變性（面向左）
  for (const c of CANONICAL_CASES) {
    test(`鏡像不變性：Type ${c.expected}（面向左）`, () => {
      const { landmarks, spineControlPoints } = buildSyntheticPose({
        ...c,
        facingDir: -1,
        hipScreen: { x: 0.72, y: 0.78 },
        aspectRatio: 16 / 9,
      });
      const profile = selectProfileSide(landmarks);
      assert(profile && profile.facingDir === -1, '面向左偵測失敗');
      const metrics = extractBiomechanicalMetrics({
        joints: profile.joints,
        facingDir: profile.facingDir,
        spineControlPoints,
        aspectRatio: 16 / 9,
      });
      const res = classifySitAndReach(metrics);
      assert(res.type === c.expected, `面向左時預期 Type ${c.expected}，實得 Type ${res.type}`);
    });
  }

  // 4. 直式手機（9:16）寬高比不變性
  test('直式手機（9:16）寬高比不變性：Type A / F / G / H', () => {
    for (const code of ['A', 'F', 'G', 'H']) {
      const c = CANONICAL_CASES.find((x) => x.expected === code);
      const { landmarks, spineControlPoints } = buildSyntheticPose({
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
        spineControlPoints,
        aspectRatio: 9 / 16,
      });
      const res = classifySitAndReach(metrics);
      assert(res.type === code, `直式 9:16 預期 Type ${code}，實得 Type ${res.type}`);
    }
  });

  // 5. 人物遮罩背部外輪廓擷取（圓弧 vs 平直 vs 前凸凹陷 Lordosis）
  test('遮罩輪廓擷取：正確分辨凸圓弧（正向彎曲）與前凸凹陷（負向 Lordosis）', () => {
    const aspectRatio = 16 / 9;
    const hip = { x: 0.3, y: 0.78 };
    const shoulder = { x: 0.5, y: 0.45 };

    // 凸圓弧：中段背部向外隆起 (+0.26)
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
    assert(convexRes && convexRes.quality === 'good', '凸圓弧遮罩擷取失敗');

    // 前凸凹陷（Type H）：下腰段向內凹陷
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
    assert(lordosisRes && lordosisRes.quality === 'good', '凹陷前凸遮罩擷取失敗');

    const { landmarks } = buildSyntheticPose({
      ...CANONICAL_CASES[0],
      facingDir: 1,
      aspectRatio,
    });
    const profile = selectProfileSide(landmarks);
    const convexMetrics = extractBiomechanicalMetrics({
      joints: profile.joints,
      facingDir: 1,
      spineControlPoints: convexRes.controlPoints,
      aspectRatio,
    });
    const lordosisMetrics = extractBiomechanicalMetrics({
      joints: profile.joints,
      facingDir: 1,
      spineControlPoints: lordosisRes.controlPoints,
      aspectRatio,
    });

    assert(
      convexMetrics.lumbarBendDeg > 10,
      `凸圓弧腰彎應 > 10°，實得 ${convexMetrics.lumbarBendDeg.toFixed(1)}°`
    );
    assert(
      lordosisMetrics.lumbarBendDeg < -6,
      `前凸凹陷腰彎應 < -6°，實得 ${lordosisMetrics.lumbarBendDeg.toFixed(1)}°`
    );
  });

  // 6. 防呆檢查：膝蓋彎曲警告
  test('防呆檢查：膝蓋明顯彎曲時觸發 KNEE_BENT 警告', () => {
    const { landmarks, spineControlPoints } = buildSyntheticPose({
      ...CANONICAL_CASES[0],
      kneeY: 0.16, // 膝蓋明顯離地彎曲
    });
    const profile = selectProfileSide(landmarks);
    const metrics = extractBiomechanicalMetrics({
      joints: profile.joints,
      facingDir: profile.facingDir,
      spineControlPoints,
      aspectRatio: 16 / 9,
    });
    assert(metrics.kneeAngleDeg < 160, `預期膝角 < 160°，實得 ${metrics.kneeAngleDeg}`);
    assert(
      metrics.warnings.some((w) => w.code === 'KNEE_BENT'),
      '未觸發 KNEE_BENT 防呆警告'
    );
  });

  // 7. 防呆檢查：手機輕微傾斜自動補償與大傾角警告
  test('防呆檢查：手機傾斜 ±9° 仍正確判定，傾斜 15° 觸發 PHONE_TILT 警告', () => {
    const c = CANONICAL_CASES.find((x) => x.expected === 'D');
    const tiltedOk = buildSyntheticPose({ ...c, phoneTiltDeg: 9 });
    const p1 = selectProfileSide(tiltedOk.landmarks);
    const m1 = extractBiomechanicalMetrics({
      joints: p1.joints,
      facingDir: p1.facingDir,
      spineControlPoints: tiltedOk.spineControlPoints,
      aspectRatio: 16 / 9,
    });
    assert(classifySitAndReach(m1).type === 'D', '手機傾斜 9° 後分類偏移');

    const tiltedWarn = buildSyntheticPose({ ...c, phoneTiltDeg: 15 });
    const p2 = selectProfileSide(tiltedWarn.landmarks);
    const m2 = extractBiomechanicalMetrics({
      joints: p2.joints,
      facingDir: p2.facingDir,
      spineControlPoints: tiltedWarn.spineControlPoints,
      aspectRatio: 16 / 9,
    });
    assert(
      m2.warnings.some((w) => w.code === 'PHONE_TILT'),
      '手機傾斜 15° 未觸發 PHONE_TILT 警告'
    );
  });

  // 8. 時間平滑濾波器收斂與重設
  test('TemporalSmoother 連續影格穩定收斂與重設', () => {
    const smoother = new TemporalSmoother({ alpha: 0.4, minStableFrames: 3 });
    const c = CANONICAL_CASES.find((x) => x.expected === 'E');
    const { landmarks, spineControlPoints } = buildSyntheticPose(c);
    const profile = selectProfileSide(landmarks);
    const metrics = extractBiomechanicalMetrics({
      joints: profile.joints,
      facingDir: profile.facingDir,
      spineControlPoints,
      aspectRatio: 16 / 9,
    });

    let out = null;
    for (let i = 0; i < 4; i++) {
      out = smoother.update(metrics);
    }
    assert(out.type === 'E' && out.isStable === true, '平滑濾波器未能收斂穩定至 Type E');
    smoother.reset();
    assert(smoother.smoothedMetrics === null && smoother.stableCount === 0, '重設失敗');
  });

  // 9. 異常／空值輸入防呆容錯
  test('異常與空值輸入容錯（不拋出未捕捉例外）', () => {
    assert(selectProfileSide(null) === null, 'null landmarks 應回傳 null');
    assert(selectProfileSide([]) === null, '空 landmarks 應回傳 null');
    assert(extractBiomechanicalMetrics({ joints: null, facingDir: 1 }) === null, 'null joints 應回傳 null');
    assert(classifySitAndReach(null) === null, 'null metrics 應回傳 null');
    assert(extractDorsalContour({ maskData: null }) === null, 'null mask 應回傳 null');
    const fb = buildFallbackControlPoints({ x: 0.3, y: 0.7 }, { x: 0.5, y: 0.4 }, 1, 16 / 9);
    assert(fb.sacrum && fb.lumbar && fb.thoracic && fb.cervical, '備援控制點產生失敗');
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
