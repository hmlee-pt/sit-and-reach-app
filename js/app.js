/**
 * 坐姿體前屈 Type A–H 即時判定主控程式
 * - 100% 手機本機端推論（MediaPipe Pose Landmarker + Segmentation Mask）
 * - 支援即時鏡頭（前後鏡頭切換）、相簿圖片匯入、定格手動微調、PNG 報告匯出與 A–H 圖鑑
 */

import { TYPE_ORDER, TYPES_DATA } from './types-data.js';
import { extractDorsalContour, buildFallbackControlPoints } from './contour.js';
import {
  selectProfileSide,
  extractBiomechanicalMetrics,
  classifySitAndReach,
  TemporalSmoother,
} from './classifier.js';
import {
  drawAnalysisOverlay,
  getInteractiveHandles,
  exportReportPng,
} from './renderer.js';

// 固定明確套件版本與官方模型路徑（防止供應鏈漂移）
const MEDIAPIPE_VISION_CDN =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18';
const POSE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';

// DOM 元素
const els = {
  tabs: document.querySelectorAll('[data-tab]'),
  panels: document.querySelectorAll('[data-panel]'),
  video: document.getElementById('cameraVideo'),
  canvas: document.getElementById('stageCanvas'),
  stagePlaceholder: document.getElementById('stagePlaceholder'),
  statusBadge: document.getElementById('engineStatusBadge'),
  statusText: document.getElementById('engineStatusText'),
  facingBadge: document.getElementById('facingBadge'),
  warningStack: document.getElementById('warningStack'),
  errorBanner: document.getElementById('errorBanner'),
  errorText: document.getElementById('errorText'),
  // 控制按鍵
  btnStartCam: document.getElementById('btnStartCam'),
  btnStopCam: document.getElementById('btnStopCam'),
  btnFlipCam: document.getElementById('btnFlipCam'),
  btnFreeze: document.getElementById('btnFreeze'),
  btnResumeLive: document.getElementById('btnResumeLive'),
  btnResetPoints: document.getElementById('btnResetPoints'),
  btnExportPng: document.getElementById('btnExportPng'),
  btnToggleGuide: document.getElementById('btnToggleGuide'),
  photoInput: document.getElementById('photoInput'),
  // 結果儀表板
  resultEmpty: document.getElementById('resultEmpty'),
  resultContent: document.getElementById('resultContent'),
  resultTypeBadge: document.getElementById('resultTypeBadge'),
  resultNameZh: document.getElementById('resultNameZh'),
  resultNameEn: document.getElementById('resultNameEn'),
  resultConfidence: document.getElementById('resultConfidence'),
  resultRunnerUp: document.getElementById('resultRunnerUp'),
  resultSummary: document.getElementById('resultSummary'),
  resultAdvice: document.getElementById('resultAdvice'),
  resultSvgSlot: document.getElementById('resultSvgSlot'),
  muscleGrid: document.getElementById('muscleGrid'),
  metricsGrid: document.getElementById('metricsGrid'),
  refineTip: document.getElementById('refineTip'),
  // 圖鑑與詳情
  atlasGrid: document.getElementById('atlasGrid'),
  atlasDetail: document.getElementById('atlasDetail'),
};

const ctx = els.canvas.getContext('2d');

// 系統狀態
const appState = {
  landmarker: null,
  runningMode: 'VIDEO',
  isModelLoading: false,
  stream: null,
  facingMode: 'environment', // 預設後置鏡頭
  mode: 'idle', // 'idle' | 'live' | 'frozen'
  showGuide: true,
  rafId: null,
  lastVideoTime: -1,
  smoother: new TemporalSmoother({ alpha: 0.34, minStableFrames: 5 }),
  // 定格快照與互動狀態
  frozenImageCanvas: null,
  currentProfile: null,
  currentContourPoints: null,
  currentControlPoints: null,
  autoControlPoints: null,
  autoJoints: null,
  currentResult: null,
  activeHandleKey: null,
  aspectRatio: 16 / 9,
};

// ============================
// 初始化與分頁切換
// ============================
function init() {
  renderAtlas();
  bindEvents();
  checkSecureContextHint();
  setEngineStatus('idle', 'AI 引擎待命中（啟動鏡頭或匯入照片時自動載入）');
}

function checkSecureContextHint() {
  if (!window.isSecureContext && location.hostname !== 'localhost' && location.hostname !== '127.0.0.1') {
    showError(
      '偵測到目前為非 HTTPS 連線。手機瀏覽器強制要求 HTTPS（例如 GitHub Pages）才允許開啟鏡頭；您仍可先使用「匯入相簿照片」功能。'
    );
  }
}

function bindEvents() {
  els.tabs.forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.tab;
      els.tabs.forEach((b) => {
        const active = b.dataset.tab === target;
        b.classList.toggle('active', active);
        b.setAttribute('aria-selected', String(active));
      });
      els.panels.forEach((p) => {
        p.classList.toggle('hidden', p.dataset.panel !== target);
      });
    });
  });

  els.btnStartCam.addEventListener('click', () => startCamera());
  els.btnStopCam.addEventListener('click', () => stopCamera());
  els.btnFlipCam.addEventListener('click', async () => {
    appState.facingMode = appState.facingMode === 'environment' ? 'user' : 'environment';
    if (appState.stream) {
      await startCamera();
    }
  });

  els.btnFreeze.addEventListener('click', () => freezeCurrentFrame());
  els.btnResumeLive.addEventListener('click', () => resumeLiveCamera());
  els.btnResetPoints.addEventListener('click', () => resetManualPoints());
  els.btnExportPng.addEventListener('click', () => {
    if (appState.currentResult) {
      // 匯出前重繪乾淨畫面（不含拖曳高亮環）
      renderFrozenCanvas(false);
      exportReportPng({
        sourceCanvas: els.canvas,
        result: appState.currentResult,
      });
      renderFrozenCanvas(true);
    }
  });

  els.btnToggleGuide.addEventListener('click', () => {
    appState.showGuide = !appState.showGuide;
    els.btnToggleGuide.classList.toggle('active', appState.showGuide);
    if (appState.mode === 'frozen') renderFrozenCanvas(true);
  });

  els.photoInput.addEventListener('change', (e) => {
    const file = e.target.files?.[0];
    if (file) {
      handleUploadedPhoto(file);
      e.target.value = '';
    }
  });

  // Canvas 觸控／滑鼠微調事件
  els.canvas.addEventListener('pointerdown', onCanvasPointerDown);
  els.canvas.addEventListener('pointermove', onCanvasPointerMove);
  els.canvas.addEventListener('pointerup', onCanvasPointerUp);
  els.canvas.addEventListener('pointercancel', onCanvasPointerUp);
}

// ============================
// MediaPipe 模型載入（含 GPU → CPU 自動降級防呆）
// ============================
async function ensureLandmarker(requiredMode = 'VIDEO') {
  if (appState.landmarker) {
    if (appState.runningMode !== requiredMode) {
      await appState.landmarker.setOptions({ runningMode: requiredMode });
      appState.runningMode = requiredMode;
    }
    return appState.landmarker;
  }

  if (appState.isModelLoading) {
    throw new Error('模型正在載入中，請稍候...');
  }

  appState.isModelLoading = true;
  setEngineStatus('loading', '正在載入本機 AI 姿勢模型（首次約 5–8 秒）...');
  hideError();

  try {
    const visionModule = await import(`${MEDIAPIPE_VISION_CDN}/vision_bundle.mjs`);
    const { FilesetResolver, PoseLandmarker } = visionModule;
    const vision = await FilesetResolver.forVisionTasks(`${MEDIAPIPE_VISION_CDN}/wasm`);

    const createWithDelegate = async (delegate) =>
      PoseLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: POSE_MODEL_URL,
          delegate,
        },
        runningMode: requiredMode,
        numPoses: 1,
        minPoseDetectionConfidence: 0.45,
        minPosePresenceConfidence: 0.45,
        minTrackingConfidence: 0.45,
        outputSegmentationMasks: true,
      });

    try {
      appState.landmarker = await createWithDelegate('GPU');
    } catch {
      appState.landmarker = await createWithDelegate('CPU');
    }

    appState.runningMode = requiredMode;
    setEngineStatus('ready', '本機 AI 引擎就緒（影像零上傳）');
    return appState.landmarker;
  } catch (err) {
    setEngineStatus('error', 'AI 模型載入失敗');
    showError(
      `無法載入 MediaPipe 模型，請確認手機網路連線正常後重試。（詳細：${err?.message || '未知錯誤'}）`
    );
    throw err;
  } finally {
    appState.isModelLoading = false;
  }
}

// ============================
// 相機串流控制與防呆
// ============================
async function startCamera() {
  hideError();
  if (!navigator.mediaDevices?.getUserMedia) {
    showError('此瀏覽器不支援攝影機存取，請改用 iOS Safari 或 Android Chrome（並透過 HTTPS 開啟）。');
    return;
  }

  try {
    await ensureLandmarker('VIDEO');
  } catch {
    return;
  }

  stopCameraStreamOnly();

  try {
    const constraints = {
      audio: false,
      video: {
        facingMode: { ideal: appState.facingMode },
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
    };
    const stream = await navigator.mediaDevices.getUserMedia(constraints);
    appState.stream = stream;
    els.video.srcObject = stream;
    await els.video.play();

    const vw = els.video.videoWidth || 1280;
    const vh = els.video.videoHeight || 720;
    els.canvas.width = vw;
    els.canvas.height = vh;
    appState.aspectRatio = vw / vh;

    appState.mode = 'live';
    appState.smoother.reset();
    appState.lastVideoTime = -1;
    updateControlButtons();
    els.stagePlaceholder.classList.add('hidden');
    els.refineTip.classList.add('hidden');

    loopVideoInference();
  } catch (err) {
    let msg = '無法啟動攝影機。';
    if (err.name === 'NotAllowedError') {
      msg = '您拒絕了相機權限。請至瀏覽器網址列或手機系統設定允許此網站存取攝影機後重試。';
    } else if (err.name === 'NotFoundError') {
      msg = '找不到可用的攝影機裝置，請改用「匯入相簿照片」功能。';
    } else if (err.name === 'NotReadableError') {
      msg = '攝影機目前正被其他 App 佔用，請關閉後再試。';
    }
    showError(msg);
    stopCamera();
  }
}

function stopCameraStreamOnly() {
  if (appState.rafId) {
    cancelAnimationFrame(appState.rafId);
    appState.rafId = null;
  }
  if (appState.stream) {
    appState.stream.getTracks().forEach((t) => t.stop());
    appState.stream = null;
  }
  els.video.srcObject = null;
}

function stopCamera() {
  stopCameraStreamOnly();
  appState.mode = 'idle';
  appState.smoother.reset();
  ctx.clearRect(0, 0, els.canvas.width, els.canvas.height);
  els.stagePlaceholder.classList.remove('hidden');
  els.facingBadge.classList.add('hidden');
  els.refineTip.classList.add('hidden');
  renderWarnings([]);
  updateControlButtons();
}

function loopVideoInference() {
  if (appState.mode !== 'live' || !appState.stream) return;

  const video = els.video;
  if (video.readyState >= 2 && video.currentTime !== appState.lastVideoTime) {
    appState.lastVideoTime = video.currentTime;
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    if (vw > 0 && vh > 0) {
      if (els.canvas.width !== vw || els.canvas.height !== vh) {
        els.canvas.width = vw;
        els.canvas.height = vh;
        appState.aspectRatio = vw / vh;
      }

      // 繪製即時影像（前置自拍鏡頭水平鏡像顯示較自然，後置鏡頭維持真實方向）
      const isMirror = appState.facingMode === 'user';
      ctx.save();
      if (isMirror) {
        ctx.translate(vw, 0);
        ctx.scale(-1, 1);
      }
      ctx.drawImage(video, 0, 0, vw, vh);
      ctx.restore();

      const nowMs = performance.now();
      let mpResult = null;
      try {
        mpResult = appState.landmarker.detectForVideo(video, nowMs);
      } catch (err) {
        console.warn('Pose detectForVideo error:', err);
      }

      processMediaPipeOutput(mpResult, isMirror, false);
    }
  }

  appState.rafId = requestAnimationFrame(loopVideoInference);
}

// ============================
// 相簿照片匯入分析
// ============================
async function handleUploadedPhoto(file) {
  hideError();
  if (!file.type.startsWith('image/')) {
    showError('請選擇圖片檔案（JPG、PNG、WEBP 等）。');
    return;
  }

  stopCameraStreamOnly();

  try {
    await ensureLandmarker('IMAGE');
  } catch {
    return;
  }

  const objectUrl = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => {
    URL.revokeObjectURL(objectUrl);

    // 限制最大邊長 1280px 以保護手機記憶體與流暢度
    const maxDim = 1280;
    const scale = Math.min(1, maxDim / Math.max(img.naturalWidth, img.naturalHeight));
    const w = Math.max(1, Math.round(img.naturalWidth * scale));
    const h = Math.max(1, Math.round(img.naturalHeight * scale));

    const off = document.createElement('canvas');
    off.width = w;
    off.height = h;
    off.getContext('2d').drawImage(img, 0, 0, w, h);

    els.canvas.width = w;
    els.canvas.height = h;
    appState.aspectRatio = w / h;
    appState.frozenImageCanvas = off;
    appState.mode = 'frozen';
    appState.smoother.reset();
    els.stagePlaceholder.classList.add('hidden');

    let mpResult = null;
    try {
      mpResult = appState.landmarker.detect(off);
    } catch (err) {
      showError(`圖片分析發生錯誤：${err?.message || '無法偵測人體姿勢'}`);
      return;
    }

    ctx.drawImage(off, 0, 0, w, h);
    processMediaPipeOutput(mpResult, false, true);
    updateControlButtons();
  };
  img.onerror = () => {
    URL.revokeObjectURL(objectUrl);
    showError('無法讀取此圖片檔案，請更換其他照片重試。');
  };
  img.src = objectUrl;
}

// ============================
// 處理 MediaPipe 輸出（骨架 + 背部輪廓 + 分類）
// ============================
function processMediaPipeOutput(mpResult, isMirrored, isStaticPhoto) {
  const landmarksRaw = mpResult?.landmarks?.[0];
  const maskObj = mpResult?.segmentationMasks?.[0];

  try {
    if (!landmarksRaw || landmarksRaw.length < 33) {
      appState.currentProfile = null;
      appState.currentContourPoints = null;
      appState.currentControlPoints = null;
      if (isStaticPhoto) {
        appState.currentResult = null;
        renderResultDashboard(null);
        showError('照片中未偵測到完整側面坐姿受測者，請確認受測者全身側面清晰入鏡。');
      }
      drawAnalysisOverlay(ctx, els.canvas.width, els.canvas.height, {
        joints: null,
        showGuide: appState.showGuide,
      });
      renderWarnings([
        {
          code: 'NO_PERSON',
          severity: 'info',
          message: '請讓受測者採「純側面 90° 長坐姿前屈」完整入鏡',
        },
      ]);
      els.facingBadge.classList.add('hidden');
      return;
    }

    // 若前置自拍鏡像顯示，將關鍵點 X 座標同步翻轉對齊畫布
    const landmarks = isMirrored
      ? landmarksRaw.map((lm) => ({ ...lm, x: 1 - lm.x }))
      : landmarksRaw;

    const profile = selectProfileSide(landmarks);
    if (!profile) return;

    // 擷取背部外輪廓（人物遮罩）
    let contour = null;
    if (maskObj) {
      const rawMask = maskObj.getAsFloat32Array();
      const mw = maskObj.width;
      const mh = maskObj.height;

      // 若畫布已鏡像，遮罩也做水平翻轉對齊
      let alignedMask = rawMask;
      if (isMirrored) {
        alignedMask = new Float32Array(rawMask.length);
        for (let y = 0; y < mh; y++) {
          const rowOffset = y * mw;
          for (let x = 0; x < mw; x++) {
            alignedMask[rowOffset + x] = rawMask[rowOffset + (mw - 1 - x)];
          }
        }
      }

      contour = extractDorsalContour({
        maskData: alignedMask,
        maskWidth: mw,
        maskHeight: mh,
        hip: profile.joints.hip,
        shoulder: profile.joints.shoulder,
        facingDir: profile.facingDir,
        aspectRatio: appState.aspectRatio,
      });
    }

    const controlPoints =
      contour?.controlPoints ||
      buildFallbackControlPoints(
        profile.joints.hip,
        profile.joints.shoulder,
        profile.facingDir,
        appState.aspectRatio
      );

    const metrics = extractBiomechanicalMetrics({
      joints: profile.joints,
      facingDir: profile.facingDir,
      spineControlPoints: contour ? contour.controlPoints : null,
      aspectRatio: appState.aspectRatio,
    });

    if (!metrics) return;

    // 補入畫面邊界與可見度防呆警告
    if (profile.outOfFrame) {
      metrics.warnings.unshift({
        code: 'OUT_OF_FRAME',
        severity: 'warn',
        message: '部分關節接近畫面邊緣，請將手機稍微退後讓全身完整入鏡',
      });
    } else if (profile.minVisibility < 0.5) {
      metrics.warnings.push({
        code: 'LOW_VISIBILITY',
        severity: 'info',
        message: '部分關節辨識度偏低，請保持光線均勻且避免肢體遮擋',
      });
    }

    const result = isStaticPhoto
      ? classifySitAndReach(metrics)
      : appState.smoother.update(metrics);

    appState.currentProfile = profile;
    appState.currentContourPoints = contour?.points || null;
    appState.currentControlPoints = clonePoints(controlPoints);
    appState.currentResult = result;

    if (isStaticPhoto) {
      appState.autoControlPoints = clonePoints(controlPoints);
      appState.autoJoints = cloneJoints(profile.joints);
      els.refineTip.classList.remove('hidden');
    }

    // 顯示面向標籤
    els.facingBadge.textContent = profile.facingDir >= 0 ? '偵測面向：朝右 →' : '偵測面向：← 朝左';
    els.facingBadge.classList.remove('hidden');

    drawAnalysisOverlay(ctx, els.canvas.width, els.canvas.height, {
      joints: profile.joints,
      contourPoints: appState.currentContourPoints,
      controlPoints: appState.currentControlPoints,
      result,
      interactive: isStaticPhoto,
      showGuide: appState.showGuide && !isStaticPhoto,
    });

    renderWarnings(metrics.warnings);
    renderResultDashboard(result);
  } finally {
    // 務必釋放 MediaPipe 遮罩底層記憶體，避免手機瀏覽器 OOM
    if (maskObj && typeof maskObj.close === 'function') {
      maskObj.close();
    }
  }
}

// ============================
// 定格分析與觸控微調
// ============================
function freezeCurrentFrame() {
  if (appState.mode !== 'live' || !appState.stream) return;

  // 擷取純淨畫面（不含疊加層）作為定格底圖
  const vw = els.video.videoWidth || els.canvas.width;
  const vh = els.video.videoHeight || els.canvas.height;
  const off = document.createElement('canvas');
  off.width = vw;
  off.height = vh;
  const octx = off.getContext('2d');
  if (appState.facingMode === 'user') {
    octx.translate(vw, 0);
    octx.scale(-1, 1);
  }
  octx.drawImage(els.video, 0, 0, vw, vh);

  appState.frozenImageCanvas = off;
  appState.mode = 'frozen';
  if (appState.rafId) {
    cancelAnimationFrame(appState.rafId);
    appState.rafId = null;
  }

  if (appState.currentControlPoints) {
    appState.autoControlPoints = clonePoints(appState.currentControlPoints);
  }
  if (appState.currentProfile?.joints) {
    appState.autoJoints = cloneJoints(appState.currentProfile.joints);
  }

  els.refineTip.classList.remove('hidden');
  renderFrozenCanvas(true);
  updateControlButtons();
}

async function resumeLiveCamera() {
  if (appState.stream) {
    try {
      await ensureLandmarker('VIDEO');
    } catch {
      return;
    }
    appState.mode = 'live';
    appState.smoother.reset();
    appState.lastVideoTime = -1;
    els.refineTip.classList.add('hidden');
    updateControlButtons();
    loopVideoInference();
  } else {
    await startCamera();
  }
}

function resetManualPoints() {
  if (!appState.autoControlPoints || !appState.autoJoints || !appState.currentProfile) return;
  appState.currentControlPoints = clonePoints(appState.autoControlPoints);
  appState.currentProfile.joints = cloneJoints(appState.autoJoints);
  recomputeFromManualPoints();
}

function renderFrozenCanvas(interactive = true) {
  if (!appState.frozenImageCanvas) return;
  const w = els.canvas.width;
  const h = els.canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.drawImage(appState.frozenImageCanvas, 0, 0, w, h);
  drawAnalysisOverlay(ctx, w, h, {
    joints: appState.currentProfile?.joints,
    contourPoints: appState.currentContourPoints,
    controlPoints: appState.currentControlPoints,
    result: appState.currentResult,
    interactive,
    activeHandleKey: interactive ? appState.activeHandleKey : null,
    showGuide: false,
  });
}

function recomputeFromManualPoints() {
  if (!appState.currentProfile || !appState.currentControlPoints) return;
  const metrics = extractBiomechanicalMetrics({
    joints: appState.currentProfile.joints,
    facingDir: appState.currentProfile.facingDir,
    spineControlPoints: appState.currentControlPoints,
    aspectRatio: appState.aspectRatio,
  });
  if (!metrics) return;

  const result = classifySitAndReach(metrics);
  appState.currentResult = result;
  renderFrozenCanvas(true);
  renderWarnings(metrics.warnings);
  renderResultDashboard(result);
}

function getCanvasNormCoord(e) {
  const rect = els.canvas.getBoundingClientRect();
  return {
    x: Math.max(0.01, Math.min(0.99, (e.clientX - rect.left) / rect.width)),
    y: Math.max(0.01, Math.min(0.99, (e.clientY - rect.top) / rect.height)),
  };
}

function onCanvasPointerDown(e) {
  if (appState.mode !== 'frozen' || !appState.currentControlPoints || !appState.currentProfile) {
    return;
  }

  const pos = getCanvasNormCoord(e);
  const handles = getInteractiveHandles(
    appState.currentControlPoints,
    appState.currentProfile.joints
  );
  const rect = els.canvas.getBoundingClientRect();
  const hitRadiusPx = 30;

  let bestKey = null;
  let bestDist = Infinity;

  for (const [key, pt] of Object.entries(handles)) {
    if (!pt) continue;
    const dx = (pt.x - pos.x) * rect.width;
    const dy = (pt.y - pos.y) * rect.height;
    const d = Math.hypot(dx, dy);
    if (d <= hitRadiusPx && d < bestDist) {
      bestDist = d;
      bestKey = key;
    }
  }

  if (bestKey) {
    appState.activeHandleKey = bestKey;
    els.canvas.setPointerCapture(e.pointerId);
    renderFrozenCanvas(true);
  }
}

function onCanvasPointerMove(e) {
  if (!appState.activeHandleKey || appState.mode !== 'frozen') return;
  const pos = getCanvasNormCoord(e);
  const key = appState.activeHandleKey;

  if (key in appState.currentControlPoints) {
    appState.currentControlPoints[key] = pos;
  } else if (key === 'footIndex' && appState.currentProfile?.joints) {
    appState.currentProfile.joints.footIndex = {
      ...appState.currentProfile.joints.footIndex,
      ...pos,
    };
  } else if (key === 'handTip' && appState.currentProfile?.joints) {
    const j = appState.currentProfile.joints;
    if (j.index) {
      j.index = { ...j.index, ...pos };
    } else if (j.wrist) {
      j.wrist = { ...j.wrist, ...pos };
    }
  }

  recomputeFromManualPoints();
}

function onCanvasPointerUp(e) {
  if (!appState.activeHandleKey) return;
  appState.activeHandleKey = null;
  if (els.canvas.hasPointerCapture?.(e.pointerId)) {
    els.canvas.releasePointerCapture(e.pointerId);
  }
  renderFrozenCanvas(true);
}

// ============================
// UI 渲染函式（嚴格使用 textContent 防 XSS）
// ============================
function updateControlButtons() {
  const isLive = appState.mode === 'live';
  const isFrozen = appState.mode === 'frozen';

  els.btnStartCam.classList.toggle('hidden', isLive);
  els.btnStopCam.classList.toggle('hidden', !isLive);
  els.btnFlipCam.disabled = !isLive;
  els.btnFreeze.classList.toggle('hidden', !isLive);
  els.btnResumeLive.classList.toggle('hidden', !isFrozen);
  els.btnResetPoints.classList.toggle('hidden', !isFrozen || !appState.autoControlPoints);
  els.btnExportPng.disabled = !appState.currentResult;
}

function setEngineStatus(state, message) {
  els.statusBadge.dataset.state = state;
  els.statusText.textContent = message;
}

function showError(msg) {
  els.errorText.textContent = msg;
  els.errorBanner.classList.remove('hidden');
}

function hideError() {
  els.errorBanner.classList.add('hidden');
}

function renderWarnings(warnings) {
  els.warningStack.textContent = '';
  if (!warnings || warnings.length === 0) return;

  for (const w of warnings) {
    const item = document.createElement('div');
    item.className = `warning-chip ${w.severity === 'warn' ? 'warn' : 'info'}`;
    item.textContent = w.message;
    els.warningStack.appendChild(item);
  }
}

function renderResultDashboard(result) {
  if (!result) {
    els.resultEmpty.classList.remove('hidden');
    els.resultContent.classList.add('hidden');
    els.btnExportPng.disabled = true;
    return;
  }

  els.resultEmpty.classList.add('hidden');
  els.resultContent.classList.remove('hidden');
  els.btnExportPng.disabled = false;

  const info = result.info;
  els.resultTypeBadge.textContent = `Type ${result.type}`;
  els.resultTypeBadge.style.backgroundColor = info.accentColor;
  els.resultNameZh.textContent = info.nameZh;
  els.resultNameEn.textContent = info.nameEn;

  const confPct = Math.round(result.confidence * 100);
  const secPct = Math.round(result.secondaryConfidence * 100);
  els.resultConfidence.textContent = `信心度 ${confPct}%`;
  els.resultRunnerUp.textContent = `次可能：Type ${result.secondaryType} (${secPct}%)`;

  els.resultSummary.textContent = info.summaryZh;
  els.resultAdvice.textContent = info.clinicalAdvice;

  // 受控靜態 SVG 示意圖（來自 types-data.js，無使用者輸入）
  els.resultSvgSlot.innerHTML = info.svg;

  // 肌群狀態徽章
  els.muscleGrid.textContent = '';
  const muscleLabels = [
    ['hamstrings', '腿後肌'],
    ['lowBack', '下背豎脊肌'],
    ['upperBack', '上背肌群'],
    ['calves', '小腿後側'],
  ];

  for (const [key, title] of muscleLabels) {
    const mInfo = info.muscles[key];
    const card = document.createElement('div');
    card.className = `muscle-card status-${mInfo.status}`;
    const tEl = document.createElement('span');
    tEl.className = 'muscle-title';
    tEl.textContent = title;
    const sEl = document.createElement('strong');
    sEl.className = 'muscle-state';
    sEl.textContent = mInfo.label;
    card.append(tEl, sEl);
    els.muscleGrid.appendChild(card);
  }

  // 六項生物力學量測數值
  const m = result.metrics;
  const rows = [
    ['踝背屈角', `${Math.round(m.ankleAngleDeg)}°`, m.ankleAngleDeg >= 109 ? 'alert' : 'ok'],
    [
      '骨盆傾角',
      `${m.pelvicTiltDeg >= 0 ? '+' : ''}${Math.round(m.pelvicTiltDeg)}°`,
      m.pelvicTiltDeg <= -6 ? 'alert' : 'ok',
    ],
    [
      '腰椎曲度',
      `${m.lumbarBendDeg >= 0 ? '+' : ''}${Math.round(m.lumbarBendDeg)}°`,
      m.lumbarBendDeg <= 11 ? 'alert' : 'ok',
    ],
    [
      '胸椎曲度',
      `${m.thoracicBendDeg >= 0 ? '+' : ''}${Math.round(m.thoracicBendDeg)}°`,
      m.thoracicBendDeg >= 38 && m.lumbarBendDeg <= 12 ? 'stretch' : 'ok',
    ],
    ['指尖比例', `${Math.round(m.reachRatio * 100)}%`, m.reachRatio >= 0.92 ? 'ok' : 'warn'],
    ['膝伸直度', `${Math.round(m.kneeAngleDeg)}°`, m.kneeAngleDeg < 160 ? 'alert' : 'ok'],
  ];

  els.metricsGrid.textContent = '';
  for (const [label, val, tone] of rows) {
    const cell = document.createElement('div');
    cell.className = `metric-cell tone-${tone}`;
    const lEl = document.createElement('span');
    lEl.textContent = label;
    const vEl = document.createElement('strong');
    vEl.textContent = val;
    cell.append(lEl, vEl);
    els.metricsGrid.appendChild(cell);
  }
}

// ============================
// Type A–H 臨床向量圖鑑頁籤
// ============================
function renderAtlas() {
  els.atlasGrid.textContent = '';
  for (const code of TYPE_ORDER) {
    const item = TYPES_DATA[code];
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'atlas-card';
    btn.dataset.type = code;

    const head = document.createElement('div');
    head.className = 'atlas-card-head';
    const badge = document.createElement('span');
    badge.className = 'atlas-badge';
    badge.style.backgroundColor = item.accentColor;
    badge.textContent = `Type ${code}`;
    const tag = document.createElement('span');
    tag.className = 'atlas-tag';
    tag.textContent = item.shortTag;
    head.append(badge, tag);

    const svgWrap = document.createElement('div');
    svgWrap.className = 'atlas-svg';
    svgWrap.innerHTML = item.svg;

    const title = document.createElement('div');
    title.className = 'atlas-title';
    title.textContent = item.nameZh;

    btn.append(head, svgWrap, title);
    btn.addEventListener('click', () => selectAtlasType(code));
    els.atlasGrid.appendChild(btn);
  }

  selectAtlasType('A');
}

function selectAtlasType(code) {
  const item = TYPES_DATA[code];
  if (!item) return;

  els.atlasGrid.querySelectorAll('.atlas-card').forEach((c) => {
    c.classList.toggle('selected', c.dataset.type === code);
  });

  els.atlasDetail.textContent = '';

  const header = document.createElement('div');
  header.className = 'atlas-detail-head';
  const badge = document.createElement('span');
  badge.className = 'type-pill-lg';
  badge.style.backgroundColor = item.accentColor;
  badge.textContent = `Type ${item.code}`;

  const titles = document.createElement('div');
  const h3 = document.createElement('h3');
  h3.textContent = item.nameZh;
  const sub = document.createElement('p');
  sub.className = 'en-sub';
  sub.textContent = item.nameEn;
  titles.append(h3, sub);
  header.append(badge, titles);

  const summary = document.createElement('p');
  summary.className = 'detail-desc';
  summary.textContent = item.summaryZh;

  const cuesTitle = document.createElement('h4');
  cuesTitle.textContent = '關鍵視覺判定特徵';
  const ul = document.createElement('ul');
  ul.className = 'cue-list';
  for (const cue of item.keyCues) {
    const li = document.createElement('li');
    li.textContent = cue;
    ul.appendChild(li);
  }

  const adviceBox = document.createElement('div');
  adviceBox.className = 'advice-box';
  const advLabel = document.createElement('strong');
  advLabel.textContent = '臨床伸展與介入方向：';
  const advText = document.createElement('span');
  advText.textContent = item.clinicalAdvice;
  adviceBox.append(advLabel, advText);

  els.atlasDetail.append(header, summary, cuesTitle, ul, adviceBox);
}

// 輔助深拷貝
function clonePoints(pts) {
  if (!pts) return null;
  const out = {};
  for (const [k, v] of Object.entries(pts)) {
    out[k] = v ? { x: v.x, y: v.y } : null;
  }
  return out;
}

function cloneJoints(joints) {
  if (!joints) return null;
  const out = {};
  for (const [k, v] of Object.entries(joints)) {
    out[k] = v ? { ...v } : null;
  }
  return out;
}

init();
