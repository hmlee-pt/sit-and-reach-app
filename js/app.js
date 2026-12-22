/**
 * 坐姿體前屈 Type A–H 三步驟引導式評估主控程式（v5）
 * 新增：
 * - 步驟 2 支援 1x ~ 4.5x 雙指捏合縮放、滑鼠滾輪縮放、按鈕縮放、單指平移與一鍵「🎯 聚焦人物」
 * - 進入步驟 2 自動聚焦受測者並固定底部「✅ 確認節點並計算 Type」操作列（徹底解除卡住無法捲動問題）
 * - 拖曳任何節點時自動彈出 2.8x 十字準星放大鏡（Loupe），且 1x 空白區滑動不鎖死網頁捲動
 */

import { TYPE_ORDER, TYPES_DATA } from './types-data.js';
import { extractDorsalContour, buildFallbackTrunkPoints } from './contour.js';
import {
  CALF_TIGHT_THRESHOLD_DEG,
  unpadLandmarks,
  cropPaddedMask,
  suggestAutoRotationDeg,
  FacingDirectionStabilizer,
  selectProfileSide,
  refineDistalLandmarks,
  StabilityCaptureTracker,
  extractBiomechanicalMetrics,
  classifySitAndReach,
} from './classifier.js';
import {
  createDefaultView,
  clampView,
  imageToViewport,
  viewportToImage,
  zoomAtViewportPoint,
  panViewByViewportDelta,
  computeSubjectFocusView,
} from './viewport.js';
import {
  drawZoomedBaseImage,
  drawAnalysisOverlay,
  getInteractiveHandles,
  exportReportPng,
} from './renderer.js';

const MEDIAPIPE_VISION_CDN =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18';

const MODEL_URLS = {
  full: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task',
  heavy:
    'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task',
};

const els = {
  assessPanel: document.getElementById('assessPanel'),
  tabs: document.querySelectorAll('[data-tab]'),
  panels: document.querySelectorAll('[data-panel]'),
  stepIndicators: document.querySelectorAll('[data-step-indicator]'),
  video: document.getElementById('cameraVideo'),
  canvas: document.getElementById('stageCanvas'),
  shutterFlash: document.getElementById('shutterFlash'),
  stagePlaceholder: document.getElementById('stagePlaceholder'),
  btnModelTier: document.getElementById('btnModelTier'),
  statusBadge: document.getElementById('engineStatusBadge'),
  statusText: document.getElementById('engineStatusText'),
  facingBadge: document.getElementById('facingBadge'),
  stabilityHud: document.getElementById('stabilityHud'),
  stabilityText: document.getElementById('stabilityText'),
  stabilityPct: document.getElementById('stabilityPct'),
  stabilityFill: document.getElementById('stabilityFill'),
  warningStack: document.getElementById('warningStack'),
  errorBanner: document.getElementById('errorBanner'),
  errorText: document.getElementById('errorText'),
  infoBanner: document.getElementById('infoBanner'),
  infoText: document.getElementById('infoText'),
  // 縮放工具列
  zoomToolbar: document.getElementById('zoomToolbar'),
  btnZoomFocus: document.getElementById('btnZoomFocus'),
  btnZoomOut: document.getElementById('btnZoomOut'),
  btnZoomIn: document.getElementById('btnZoomIn'),
  btnZoomReset: document.getElementById('btnZoomReset'),
  zoomLevelText: document.getElementById('zoomLevelText'),
  refineTip: document.getElementById('refineTip'),
  controlsArea: document.getElementById('controlsArea'),
  // 分步驟控制群組
  controlsCapture: document.getElementById('controlsCapture'),
  liveSubControls: document.getElementById('liveSubControls'),
  controlsRefine: document.getElementById('controlsRefine'),
  controlsResult: document.getElementById('controlsResult'),
  // 步驟 1 按鈕
  btnStartCam: document.getElementById('btnStartCam'),
  btnManualShot: document.getElementById('btnManualShot'),
  btnFlipCam: document.getElementById('btnFlipCam'),
  btnToggleGuide: document.getElementById('btnToggleGuide'),
  btnStopCam: document.getElementById('btnStopCam'),
  photoInput: document.getElementById('photoInput'),
  // 步驟 2 按鈕
  btnConfirmCompute: document.getElementById('btnConfirmCompute'),
  btnRetake: document.getElementById('btnRetake'),
  btnRotatePhoto: document.getElementById('btnRotatePhoto'),
  btnFlipTemplate: document.getElementById('btnFlipTemplate'),
  btnResetPoints: document.getElementById('btnResetPoints'),
  photoInputRefine: document.getElementById('photoInputRefine'),
  // 步驟 3 按鈕
  btnExportPng: document.getElementById('btnExportPng'),
  btnBackToRefine: document.getElementById('btnBackToRefine'),
  btnNextPatient: document.getElementById('btnNextPatient'),
  // 結果／引導區
  stepGuideCapture: document.getElementById('stepGuideCapture'),
  stepGuideRefine: document.getElementById('stepGuideRefine'),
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
  // 圖鑑
  atlasGrid: document.getElementById('atlasGrid'),
  atlasDetail: document.getElementById('atlasDetail'),
};

const ctx = els.canvas.getContext('2d');

const appState = {
  step: 'capture', // 'capture' | 'refine' | 'result'
  modelTier: 'full',
  landmarker: null,
  loadedModelTier: null,
  runningMode: 'VIDEO',
  isModelLoading: false,
  stream: null,
  isCameraActive: false,
  facingMode: 'environment',
  showGuide: true,
  rafId: null,
  lastVideoTime: -1,
  stabilityTracker: new StabilityCaptureTracker({ holdMs: 1200, maxJitter: 0.018 }),
  facingStabilizer: new FacingDirectionStabilizer({ minFlipFrames: 6, minFlipConfidence: 1.2 }),
  // 拍照／匯入定格狀態
  frozenImageCanvas: null,
  currentProfile: null,
  currentContourPoints: null,
  currentTrunkPoints: null,
  autoTrunkPoints: null,
  autoJoints: null,
  isManualPoints: false,
  currentResult: null,
  aspectRatio: 16 / 9,
  // 縮放與平移視圖狀態（步驟 2 專用）
  view: createDefaultView(),
  activeHandleKey: null,
  activeTouchMode: null, // 'handle' | 'pan' | 'pinch' | null
  panLastViewport: null,
  pinchStartDist: 0,
  pinchStartView: null,
  isMousePanning: false,
};

function init() {
  renderAtlas();
  bindEvents();
  checkSecureContextHint();
  registerOfflineServiceWorker();
  setEngineStatus('idle', 'AI 待命中（標準 Full）');
  setStep('capture');
}

function registerOfflineServiceWorker() {
  if ('serviceWorker' in navigator && window.isSecureContext) {
    navigator.serviceWorker.register('./sw.js').catch(() => {});
  }
}

function checkSecureContextHint() {
  if (!window.isSecureContext && location.hostname !== 'localhost' && location.hostname !== '127.0.0.1') {
    showError(
      '偵測到目前為非 HTTPS 連線。手機瀏覽器強制要求 HTTPS（例如 GitHub Pages）才允許開啟鏡頭；您仍可先使用「匯入照片」功能。'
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

  els.btnModelTier.addEventListener('click', async () => {
    if (appState.isModelLoading) return;
    appState.modelTier = appState.modelTier === 'full' ? 'heavy' : 'full';
    els.btnModelTier.textContent =
      appState.modelTier === 'heavy' ? '🎯 精度：極致 Heavy' : '🎯 精度：標準 Full';
    els.btnModelTier.classList.toggle('heavy', appState.modelTier === 'heavy');

    if (appState.step === 'refine' && appState.frozenImageCanvas) {
      showInfo(`已切換為 ${appState.modelTier === 'heavy' ? '極致 Heavy' : '標準 Full'} 模型，正在重新偵測節點…`);
      await analyzeStaticCanvas(appState.frozenImageCanvas, { allowAutoRotate: false });
    } else if (appState.isCameraActive) {
      await ensureLandmarker('VIDEO');
    } else {
      setEngineStatus('idle', `AI 待命中（${appState.modelTier === 'heavy' ? '極致 Heavy' : '標準 Full'}）`);
    }
  });

  // 步驟 1 事件
  els.btnStartCam.addEventListener('click', () => startCamera());
  els.btnStopCam.addEventListener('click', () => stopCameraToIdle());
  els.btnFlipCam.addEventListener('click', async () => {
    appState.facingMode = appState.facingMode === 'environment' ? 'user' : 'environment';
    if (appState.isCameraActive) await startCamera();
  });
  els.btnManualShot.addEventListener('click', () => captureCurrentVideoFrame());
  els.btnToggleGuide.addEventListener('click', () => {
    appState.showGuide = !appState.showGuide;
    els.btnToggleGuide.classList.toggle('active', appState.showGuide);
  });

  const onPhotoChosen = (e) => {
    const file = e.target.files?.[0];
    if (file) {
      handleUploadedPhoto(file);
      e.target.value = '';
    }
  };
  els.photoInput.addEventListener('change', onPhotoChosen);
  els.photoInputRefine.addEventListener('change', onPhotoChosen);

  // 步驟 2 縮放按鈕事件
  els.btnZoomFocus.addEventListener('click', () => focusOnSubject());
  els.btnZoomIn.addEventListener('click', () => {
    setView(zoomAtViewportPoint(appState.view, appState.view.zoom * 1.35, 0.5, 0.5));
  });
  els.btnZoomOut.addEventListener('click', () => {
    setView(zoomAtViewportPoint(appState.view, appState.view.zoom / 1.35, 0.5, 0.5));
  });
  els.btnZoomReset.addEventListener('click', () => {
    setView(createDefaultView());
  });

  // 步驟 2 操作按鈕事件
  els.btnConfirmCompute.addEventListener('click', () => confirmAndComputeType());
  els.btnRetake.addEventListener('click', () => retakeFromStep2());
  els.btnRotatePhoto.addEventListener('click', () => rotateFrozenImage(90));
  els.btnFlipTemplate.addEventListener('click', () => flipManualPointsHorizontally());
  els.btnResetPoints.addEventListener('click', () => resetToAutoPoints());

  // 步驟 3 事件
  els.btnExportPng.addEventListener('click', async () => {
    if (!appState.currentResult) return;
    await exportReportPng({
      sourceCanvas: els.canvas,
      result: appState.currentResult,
    });
  });
  els.btnBackToRefine.addEventListener('click', () => {
    hideError();
    hideInfo();
    setStep('refine');
    focusOnSubject();
  });
  els.btnNextPatient.addEventListener('click', () => startNextPatient());

  // 智慧觸控事件（不卡死 1x 網頁捲動，支援雙指縮放、單指放大平移、拖曳節點彈放大鏡）
  els.canvas.addEventListener('touchstart', onCanvasTouchStart, { passive: false });
  els.canvas.addEventListener('touchmove', onCanvasTouchMove, { passive: false });
  els.canvas.addEventListener('touchend', onCanvasTouchEnd, { passive: true });
  els.canvas.addEventListener('touchcancel', onCanvasTouchEnd, { passive: true });

  // 桌機滑鼠拖曳與滾輪縮放
  els.canvas.addEventListener('mousedown', onCanvasMouseDown);
  window.addEventListener('mousemove', onCanvasMouseMove);
  window.addEventListener('mouseup', onCanvasMouseUp);
  els.canvas.addEventListener('wheel', onCanvasWheel, { passive: false });
}

// ============================
// 三步驟狀態切換控制
// ============================
function setStep(nextStep) {
  appState.step = nextStep;
  els.assessPanel.dataset.currentStep = nextStep;
  const order = ['capture', 'refine', 'result'];
  const currIdx = order.indexOf(nextStep);

  els.stepIndicators.forEach((el) => {
    const s = el.dataset.stepIndicator;
    const idx = order.indexOf(s);
    el.classList.toggle('active', idx === currIdx);
    el.classList.toggle('done', idx < currIdx);
  });

  els.controlsCapture.classList.toggle('hidden', nextStep !== 'capture');
  els.controlsRefine.classList.toggle('hidden', nextStep !== 'refine');
  els.controlsResult.classList.toggle('hidden', nextStep !== 'result');

  els.stepGuideCapture.classList.toggle('hidden', nextStep !== 'capture');
  els.stepGuideRefine.classList.toggle('hidden', nextStep !== 'refine');
  els.resultContent.classList.toggle('hidden', nextStep !== 'result');

  els.zoomToolbar.classList.toggle('hidden', nextStep !== 'refine');
  els.refineTip.classList.toggle('hidden', nextStep !== 'refine');
  els.stabilityHud.classList.toggle('hidden', nextStep !== 'capture' || !appState.isCameraActive);
  els.controlsArea.classList.toggle('sticky-bottom', nextStep === 'refine');

  if (nextStep === 'capture') {
    els.btnStartCam.classList.toggle('hidden', appState.isCameraActive);
    els.btnManualShot.classList.toggle('hidden', !appState.isCameraActive);
    els.liveSubControls.classList.toggle('hidden', !appState.isCameraActive);
    setView(createDefaultView(), false);
  }

  if (nextStep === 'refine') {
    els.btnResetPoints.classList.toggle('hidden', !appState.autoTrunkPoints);
    updateZoomUi();
  }

  if (nextStep === 'result') {
    setView(createDefaultView(), false);
  }
}

function setView(nextView, shouldRender = true) {
  appState.view = clampView(nextView);
  updateZoomUi();
  if (shouldRender && appState.step === 'refine') {
    renderFrozenCanvas(true);
  }
}

function updateZoomUi() {
  const z = appState.view.zoom;
  els.zoomLevelText.textContent = `${z.toFixed(1)}x`;
  els.btnZoomOut.disabled = z <= 1.02;
  els.btnZoomReset.disabled = z <= 1.02;
  // 只有放大時鎖定畫布平移，1x 維持 pan-y 讓手機自然捲動絕不卡死
  els.canvas.classList.toggle('is-zoomed', appState.step === 'refine' && z > 1.02);
}

function focusOnSubject() {
  if (!appState.currentProfile || !appState.currentTrunkPoints) {
    setView(createDefaultView());
    return;
  }
  const focused = computeSubjectFocusView(
    appState.currentProfile.joints,
    appState.currentTrunkPoints
  );
  setView(focused, true);
}

// ============================
// MediaPipe 高精度模型載入
// ============================
async function ensureLandmarker(requiredMode = 'VIDEO') {
  if (appState.landmarker && appState.loadedModelTier === appState.modelTier) {
    if (appState.runningMode !== requiredMode) {
      await appState.landmarker.setOptions({ runningMode: requiredMode });
      appState.runningMode = requiredMode;
    }
    return appState.landmarker;
  }

  if (appState.isModelLoading) {
    throw new Error('模型載入中，請稍候…');
  }

  appState.isModelLoading = true;
  const tierLabel = appState.modelTier === 'heavy' ? '極致 Heavy（約 30MB）' : '標準 Full（約 9MB）';
  setEngineStatus('loading', `載入 ${tierLabel} 模型中…`);
  hideError();

  try {
    if (appState.landmarker && typeof appState.landmarker.close === 'function') {
      appState.landmarker.close();
      appState.landmarker = null;
    }

    const visionModule = await import(`${MEDIAPIPE_VISION_CDN}/vision_bundle.mjs`);
    const { FilesetResolver, PoseLandmarker } = visionModule;
    const vision = await FilesetResolver.forVisionTasks(`${MEDIAPIPE_VISION_CDN}/wasm`);
    const modelUrl = MODEL_URLS[appState.modelTier] || MODEL_URLS.full;

    const createWithDelegate = async (delegate) =>
      PoseLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: modelUrl,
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

    appState.loadedModelTier = appState.modelTier;
    appState.runningMode = requiredMode;
    setEngineStatus(
      'ready',
      `本機 AI 就緒（${appState.modelTier === 'heavy' ? 'Heavy' : 'Full'}）`
    );
    return appState.landmarker;
  } catch (err) {
    setEngineStatus('error', 'AI 模型載入失敗');
    showError(`無法載入 MediaPipe 模型，請確認網路連線後重試。（${err?.message || '未知錯誤'}）`);
    throw err;
  } finally {
    appState.isModelLoading = false;
  }
}

// ============================
// 步驟 1：啟動鏡頭 ＋ 自動穩定拍照
// ============================
async function startCamera() {
  hideError();
  hideInfo();
  if (!navigator.mediaDevices?.getUserMedia) {
    showError('此瀏覽器不支援攝影機存取，請使用 iOS Safari 或 Android Chrome 並透過 HTTPS 開啟。');
    return;
  }

  try {
    await ensureLandmarker('VIDEO');
  } catch {
    return;
  }

  stopCameraStreamOnly();

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: { ideal: appState.facingMode },
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
    });
    appState.stream = stream;
    appState.isCameraActive = true;
    els.video.srcObject = stream;
    await els.video.play();

    const vw = els.video.videoWidth || 1280;
    const vh = els.video.videoHeight || 720;
    els.canvas.width = vw;
    els.canvas.height = vh;
    appState.aspectRatio = vw / vh;

    appState.stabilityTracker.reset();
    appState.facingStabilizer.reset();
    appState.lastVideoTime = -1;
    els.stagePlaceholder.classList.add('hidden');
    updateStabilityHud(0, '請將受測者純側面完整入鏡（雙腿水平）…');
    setStep('capture');

    loopCapturePreview();
  } catch (err) {
    let msg = '無法啟動攝影機。';
    if (err.name === 'NotAllowedError') {
      msg = '您拒絕了相機權限，請至瀏覽器網址列或手機系統設定允許存取攝影機後重試。';
    } else if (err.name === 'NotFoundError') {
      msg = '找不到可用的攝影機裝置，請改用「匯入照片」功能。';
    } else if (err.name === 'NotReadableError') {
      msg = '攝影機目前正被其他 App 佔用，請關閉後再試。';
    }
    showError(msg);
    stopCameraToIdle();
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
  appState.isCameraActive = false;
  els.video.srcObject = null;
}

function stopCameraToIdle() {
  stopCameraStreamOnly();
  appState.stabilityTracker.reset();
  ctx.clearRect(0, 0, els.canvas.width, els.canvas.height);
  els.stagePlaceholder.classList.remove('hidden');
  els.facingBadge.classList.add('hidden');
  renderWarnings([]);
  setStep('capture');
}

function loopCapturePreview() {
  if (appState.step !== 'capture' || !appState.isCameraActive || !appState.stream) return;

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

      const shouldAutoSnap = handleCaptureFrameDetection(mpResult, isMirror, nowMs);
      if (shouldAutoSnap) {
        captureCurrentVideoFrame();
        return;
      }
    }
  }

  appState.rafId = requestAnimationFrame(loopCapturePreview);
}

function handleCaptureFrameDetection(mpResult, isMirrored, nowMs) {
  const landmarksRaw = mpResult?.landmarks?.[0];
  const maskObj = mpResult?.segmentationMasks?.[0];

  try {
    if (!landmarksRaw || landmarksRaw.length < 33) {
      appState.stabilityTracker.update({ joints: null, valid: false, nowMs });
      updateStabilityHud(0, '尚未偵測到受測者，請退後讓全身側面完整入鏡');
      els.facingBadge.classList.add('hidden');
      drawAnalysisOverlay(ctx, els.canvas.width, els.canvas.height, {
        joints: null,
        showGuide: appState.showGuide,
      });
      renderWarnings([]);
      return false;
    }

    const landmarks = isMirrored
      ? landmarksRaw.map((lm) => ({ ...lm, x: 1 - lm.x }))
      : landmarksRaw;

    const rawProfile = selectProfileSide(landmarks);
    if (!rawProfile) return false;
    // 遲滯鎖定面向方向，杜絕即時預覽「朝左／朝右」來回跳動
    rawProfile.facingDir = appState.facingStabilizer.update(
      rawProfile.facingDir,
      rawProfile.facingConfidence
    );
    const profile = refineDistalLandmarks(landmarks, rawProfile, {
      aspectRatio: appState.aspectRatio,
    });

    const rotSuggest = suggestAutoRotationDeg(profile.joints, appState.aspectRatio);
    const isValidForAutoSnap =
      rotSuggest === 0 && !profile.outOfFrame && profile.minVisibility >= 0.45;

    const stab = appState.stabilityTracker.update({
      joints: profile.joints,
      valid: isValidForAutoSnap,
      nowMs,
    });

    els.facingBadge.textContent = profile.facingDir >= 0 ? '偵測面向：朝右 →' : '偵測面向：← 朝左';
    els.facingBadge.classList.remove('hidden');

    if (rotSuggest !== 0) {
      updateStabilityHud(0, '請將手機轉為水平方向，讓受測者雙腿水平入鏡');
    } else if (profile.outOfFrame) {
      updateStabilityHud(0, '關節接近畫面邊緣，請稍微退後讓全身完整入鏡');
    } else if (stab.progress === 0) {
      updateStabilityHud(0, '已偵測到受測者，請保持畫面穩定…');
    } else {
      const pct = Math.round(stab.progress * 100);
      updateStabilityHud(pct, `畫面穩定中（${pct}%），即將自動拍照…`);
    }

    drawAnalysisOverlay(ctx, els.canvas.width, els.canvas.height, {
      joints: profile.joints,
      contourPoints: null,
      trunkPoints: null,
      result: null,
      interactive: false,
      showGuide: appState.showGuide,
    });
    renderWarnings([]);

    return stab.shouldCapture;
  } finally {
    if (maskObj && typeof maskObj.close === 'function') {
      maskObj.close();
    }
  }
}

function updateStabilityHud(pct, text) {
  els.stabilityText.textContent = text;
  els.stabilityPct.textContent = `${pct}%`;
  els.stabilityFill.style.width = `${pct}%`;
}

function triggerShutterFlash() {
  els.shutterFlash.classList.remove('flash');
  void els.shutterFlash.offsetWidth;
  els.shutterFlash.classList.add('flash');
}

async function captureCurrentVideoFrame() {
  if (!appState.isCameraActive || !appState.stream) return;

  triggerShutterFlash();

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

  stopCameraStreamOnly();
  showInfo('已自動拍照並自動聚焦受測者！確認或微調後，點下方「✅ 確認節點並計算 Type」。');
  await analyzeStaticCanvas(off, { allowAutoRotate: true });
}

// ============================
// 相簿照片匯入、自動轉正 90° 與進入步驟 2
// ============================
async function handleUploadedPhoto(file) {
  hideError();
  hideInfo();
  if (!file.type.startsWith('image/')) {
    showError('請選擇圖片檔案（JPG、PNG、WEBP 等）。');
    return;
  }

  stopCameraStreamOnly();

  const objectUrl = URL.createObjectURL(file);
  const img = new Image();
  img.onload = async () => {
    URL.revokeObjectURL(objectUrl);

    const maxDim = 1280;
    const scale = Math.min(1, maxDim / Math.max(img.naturalWidth, img.naturalHeight));
    const w = Math.max(1, Math.round(img.naturalWidth * scale));
    const h = Math.max(1, Math.round(img.naturalHeight * scale));

    const off = document.createElement('canvas');
    off.width = w;
    off.height = h;
    off.getContext('2d').drawImage(img, 0, 0, w, h);

    await analyzeStaticCanvas(off, { allowAutoRotate: true });
  };
  img.onerror = () => {
    URL.revokeObjectURL(objectUrl);
    showError('無法讀取此圖片檔案，請更換其他照片重試。');
  };
  img.src = objectUrl;
}

function rotateCanvasByDeg(srcCanvas, degCw) {
  const normDeg = ((degCw % 360) + 360) % 360;
  if (normDeg === 0) return srcCanvas;
  const swap = normDeg === 90 || normDeg === 270;
  const out = document.createElement('canvas');
  out.width = swap ? srcCanvas.height : srcCanvas.width;
  out.height = swap ? srcCanvas.width : srcCanvas.height;
  const octx = out.getContext('2d');
  octx.translate(out.width / 2, out.height / 2);
  octx.rotate((normDeg * Math.PI) / 180);
  octx.drawImage(srcCanvas, -srcCanvas.width / 2, -srcCanvas.height / 2);
  return out;
}

async function rotateFrozenImage(degCw = 90) {
  if (!appState.frozenImageCanvas) return;
  hideInfo();
  const rotated = rotateCanvasByDeg(appState.frozenImageCanvas, degCw);
  await analyzeStaticCanvas(rotated, { allowAutoRotate: false });
}

function buildPaddedDetectionCanvas(srcCanvas, padRatio = 0.1) {
  const origW = srcCanvas.width;
  const origH = srcCanvas.height;
  const padX = Math.round(origW * padRatio);
  const padY = Math.round(origH * padRatio);
  const paddedW = origW + padX * 2;
  const paddedH = origH + padY * 2;

  const padded = document.createElement('canvas');
  padded.width = paddedW;
  padded.height = paddedH;
  const pctx = padded.getContext('2d');
  // 填滿低對比中性深色，再以原圖四邊延伸減少假邊界干擾
  pctx.fillStyle = '#1e293b';
  pctx.fillRect(0, 0, paddedW, paddedH);
  pctx.drawImage(srcCanvas, padX, padY, origW, origH);

  return {
    canvas: padded,
    padInfo: { padX, padY, origW, origH, paddedW, paddedH },
  };
}

async function analyzeStaticCanvas(offscreenCanvas, { allowAutoRotate = true } = {}) {
  hideError();
  const w = offscreenCanvas.width;
  const h = offscreenCanvas.height;

  els.canvas.width = w;
  els.canvas.height = h;
  appState.aspectRatio = w / h;
  appState.frozenImageCanvas = offscreenCanvas;
  appState.currentResult = null;
  appState.isManualPoints = false;
  appState.autoTrunkPoints = null;
  appState.autoJoints = null;
  appState.view = createDefaultView();
  els.stagePlaceholder.classList.add('hidden');

  ctx.clearRect(0, 0, w, h);
  ctx.drawImage(offscreenCanvas, 0, 0, w, h);

  try {
    await ensureLandmarker('IMAGE');
  } catch {
    placeDefaultNinePoints();
    setStep('refine');
    renderFrozenCanvas(true);
    return;
  }

  // 橫向大影像送入靜態 AI 前加 10% 四周緩衝邊距，避免邊緣腳尖與指尖失準
  const { canvas: paddedCanvas, padInfo } = buildPaddedDetectionCanvas(offscreenCanvas, 0.1);

  let mpResult = null;
  try {
    mpResult = appState.landmarker.detect(paddedCanvas);
  } catch (err) {
    showError(`圖片分析錯誤：${err?.message || '無法偵測人體'}，已放上 9 點範本供手動拖曳。`);
    placeDefaultNinePoints();
    setStep('refine');
    renderFrozenCanvas(true);
    return;
  }

  const paddedLandmarks = mpResult?.landmarks?.[0];
  const maskObj = mpResult?.segmentationMasks?.[0];

  try {
    if (!paddedLandmarks || paddedLandmarks.length < 33) {
      placeDefaultNinePoints();
      showInfo('AI 未自動偵測到真人（例如線稿），已放上 9 點範本；可放大相片拖曳對準後按「✅ 確認節點並計算 Type」。');
      setStep('refine');
      renderFrozenCanvas(true);
      return;
    }

    const landmarks = unpadLandmarks(paddedLandmarks, padInfo);
    const initialProfile = selectProfileSide(landmarks);

    if (allowAutoRotate && initialProfile) {
      const autoRotDeg = suggestAutoRotationDeg(initialProfile.joints, appState.aspectRatio);
      if (autoRotDeg !== 0) {
        if (maskObj && typeof maskObj.close === 'function') maskObj.close();
        const uprightCanvas = rotateCanvasByDeg(offscreenCanvas, autoRotDeg);
        showInfo('偵測到照片旋轉 90°，已自動轉正並聚焦受測者！');
        await analyzeStaticCanvas(uprightCanvas, { allowAutoRotate: false });
        return;
      }
    }

    const croppedMask = maskObj
      ? cropPaddedMask(maskObj.getAsFloat32Array(), maskObj.width, maskObj.height, padInfo)
      : { data: null, width: 0, height: 0 };
    const maskData = croppedMask.data;
    const maskWidth = croppedMask.width;
    const maskHeight = croppedMask.height;

    const profile = refineDistalLandmarks(landmarks, initialProfile, {
      maskData,
      maskWidth,
      maskHeight,
      aspectRatio: appState.aspectRatio,
    });

    let contour = null;
    if (maskData) {
      contour = extractDorsalContour({
        maskData,
        maskWidth,
        maskHeight,
        hip: profile.joints.hip,
        shoulder: profile.joints.shoulder,
        facingDir: profile.facingDir,
        aspectRatio: appState.aspectRatio,
      });
    }

    const trunkPoints =
      contour?.trunkPoints ||
      buildFallbackTrunkPoints(
        profile.joints.hip,
        profile.joints.shoulder,
        profile.facingDir,
        appState.aspectRatio
      );

    appState.currentProfile = profile;
    appState.currentContourPoints = contour?.points || null;
    appState.currentTrunkPoints = clonePoints(trunkPoints);
    appState.autoTrunkPoints = clonePoints(trunkPoints);
    appState.autoJoints = cloneJoints(profile.joints);
    appState.isManualPoints = false;

    els.facingBadge.textContent = profile.facingDir >= 0 ? '偵測面向：朝右 →' : '偵測面向：← 朝左';
    els.facingBadge.classList.remove('hidden');

    renderWarnings([]);
    setStep('refine');
    // 自動聚焦放大受測者（上限 2.2x，讓受測者清楚佔滿畫面，點「1x 全圖」即可還原）
    const autoFocus = computeSubjectFocusView(profile.joints, trunkPoints);
    setView({ ...autoFocus, zoom: Math.min(autoFocus.zoom, 2.2) }, true);
  } finally {
    if (maskObj && typeof maskObj.close === 'function') {
      try {
        maskObj.close();
      } catch {
        // 已釋放
      }
    }
  }
}

function placeDefaultNinePoints() {
  appState.currentProfile = {
    side: 'manual',
    facingDir: 1,
    joints: {
      shoulder: { x: 0.44, y: 0.44, visibility: 1 },
      index: { x: 0.78, y: 0.66, visibility: 1 },
      hip: { x: 0.28, y: 0.76, visibility: 1 },
      ankle: { x: 0.78, y: 0.76, visibility: 1 },
      footIndex: { x: 0.80, y: 0.60, visibility: 1 },
    },
    minVisibility: 1,
    outOfFrame: false,
  };
  appState.currentTrunkPoints = {
    lowLumbar: { x: 0.22, y: 0.72 },
    upperLumbar: { x: 0.21, y: 0.58 },
    midBack: { x: 0.26, y: 0.46 },
    upperBack: { x: 0.37, y: 0.39 },
  };
  appState.currentContourPoints = null;
  appState.isManualPoints = true;
  els.facingBadge.textContent = '偵測面向：朝右 →';
  els.facingBadge.classList.remove('hidden');
}

// ============================
// 步驟 2 互動（不卡死捲動 ＋ 雙指捏合縮放 ＋ 2.8x 放大鏡）
// ============================
function clientToViewportNorm(clientX, clientY) {
  const rect = els.canvas.getBoundingClientRect();
  return {
    x: (clientX - rect.left) / Math.max(1, rect.width),
    y: (clientY - rect.top) / Math.max(1, rect.height),
    rect,
  };
}

function hitTestHandle(clientX, clientY, hitRadiusPx = 34) {
  if (!appState.currentTrunkPoints || !appState.currentProfile) return null;
  const { x: vx, y: vy, rect } = clientToViewportNorm(clientX, clientY);
  const handles = getInteractiveHandles(
    appState.currentTrunkPoints,
    appState.currentProfile.joints
  );

  let bestKey = null;
  let bestDist = Infinity;
  for (const [key, imgPt] of Object.entries(handles)) {
    if (!imgPt) continue;
    const vp = imageToViewport(imgPt, appState.view);
    const dx = (vp.x - vx) * rect.width;
    const dy = (vp.y - vy) * rect.height;
    const d = Math.hypot(dx, dy);
    if (d <= hitRadiusPx && d < bestDist) {
      bestDist = d;
      bestKey = key;
    }
  }
  return bestKey;
}

function updateHandlePositionFromViewport(key, vx, vy) {
  const imgPos = viewportToImage({ x: vx, y: vy }, appState.view);
  const j = appState.currentProfile?.joints;

  if (key in appState.currentTrunkPoints) {
    appState.currentTrunkPoints[key] = imgPos;
  } else if (key === 'handTip' && j) {
    if (j.index) j.index = { ...j.index, ...imgPos };
    else if (j.wrist) j.wrist = { ...j.wrist, ...imgPos };
  } else if (j && key in j) {
    j[key] = { ...j[key], ...imgPos };
    if (key === 'footIndex' || key === 'ankle') {
      appState.isManualPoints = true;
      j.heel = null;
    }
    if (j.ankle && j.hip) {
      appState.currentProfile.facingDir = j.ankle.x - j.hip.x >= 0 ? 1 : -1;
      els.facingBadge.textContent =
        appState.currentProfile.facingDir >= 0 ? '偵測面向：朝右 →' : '偵測面向：← 朝左';
    }
  }
}

function onCanvasTouchStart(e) {
  if (appState.step !== 'refine') return;

  // 雙指捏合縮放
  if (e.touches.length === 2) {
    e.preventDefault();
    const t0 = e.touches[0];
    const t1 = e.touches[1];
    appState.activeTouchMode = 'pinch';
    appState.activeHandleKey = null;
    appState.pinchStartDist = Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY) || 1;
    appState.pinchStartView = { ...appState.view };
    return;
  }

  if (e.touches.length === 1) {
    const t = e.touches[0];
    const hitKey = hitTestHandle(t.clientX, t.clientY, 36);
    if (hitKey) {
      // 命中節點：攔截捲動並啟動 2.8x 放大鏡精準拖曳
      e.preventDefault();
      appState.activeTouchMode = 'handle';
      appState.activeHandleKey = hitKey;
      renderFrozenCanvas(true);
      return;
    }

    if (appState.view.zoom > 1.02) {
      // 已放大狀態下點空白區：單指平移相片
      e.preventDefault();
      appState.activeTouchMode = 'pan';
      const vp = clientToViewportNorm(t.clientX, t.clientY);
      appState.panLastViewport = { x: vp.x, y: vp.y };
      return;
    }

    // 1x 全圖狀態下點空白區：不呼叫 preventDefault()，允許使用者自由上下捲動網頁！
    appState.activeTouchMode = null;
  }
}

function onCanvasTouchMove(e) {
  if (appState.step !== 'refine' || !appState.activeTouchMode) return;

  if (appState.activeTouchMode === 'pinch' && e.touches.length === 2) {
    e.preventDefault();
    const t0 = e.touches[0];
    const t1 = e.touches[1];
    const dist = Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY);
    const scaleRatio = dist / Math.max(1, appState.pinchStartDist);
    const midX = (t0.clientX + t1.clientX) / 2;
    const midY = (t0.clientY + t1.clientY) / 2;
    const midVp = clientToViewportNorm(midX, midY);
    const nextView = zoomAtViewportPoint(
      appState.pinchStartView,
      appState.pinchStartView.zoom * scaleRatio,
      midVp.x,
      midVp.y
    );
    setView(nextView, true);
    return;
  }

  if (appState.activeTouchMode === 'handle' && appState.activeHandleKey && e.touches.length === 1) {
    e.preventDefault();
    const t = e.touches[0];
    const vp = clientToViewportNorm(t.clientX, t.clientY);
    updateHandlePositionFromViewport(appState.activeHandleKey, vp.x, vp.y);
    renderFrozenCanvas(true);
    return;
  }

  if (appState.activeTouchMode === 'pan' && appState.panLastViewport && e.touches.length === 1) {
    e.preventDefault();
    const t = e.touches[0];
    const vp = clientToViewportNorm(t.clientX, t.clientY);
    const dvx = vp.x - appState.panLastViewport.x;
    const dvy = vp.y - appState.panLastViewport.y;
    appState.panLastViewport = { x: vp.x, y: vp.y };
    setView(panViewByViewportDelta(appState.view, dvx, dvy), true);
  }
}

function onCanvasTouchEnd(e) {
  if (e.touches.length === 0) {
    const hadHandle = Boolean(appState.activeHandleKey);
    appState.activeTouchMode = null;
    appState.activeHandleKey = null;
    appState.panLastViewport = null;
    if (hadHandle && appState.step === 'refine') {
      renderFrozenCanvas(true);
    }
  }
}

// 桌機滑鼠支援（拖曳節點 / 放大後平移 / 滾輪縮放）
function onCanvasMouseDown(e) {
  if (appState.step !== 'refine') return;
  const hitKey = hitTestHandle(e.clientX, e.clientY, 26);
  if (hitKey) {
    appState.activeHandleKey = hitKey;
    renderFrozenCanvas(true);
  } else if (appState.view.zoom > 1.02) {
    appState.isMousePanning = true;
    const vp = clientToViewportNorm(e.clientX, e.clientY);
    appState.panLastViewport = { x: vp.x, y: vp.y };
  }
}

function onCanvasMouseMove(e) {
  if (appState.step !== 'refine') return;
  if (appState.activeHandleKey) {
    const vp = clientToViewportNorm(e.clientX, e.clientY);
    updateHandlePositionFromViewport(appState.activeHandleKey, vp.x, vp.y);
    renderFrozenCanvas(true);
  } else if (appState.isMousePanning && appState.panLastViewport) {
    const vp = clientToViewportNorm(e.clientX, e.clientY);
    const dvx = vp.x - appState.panLastViewport.x;
    const dvy = vp.y - appState.panLastViewport.y;
    appState.panLastViewport = { x: vp.x, y: vp.y };
    setView(panViewByViewportDelta(appState.view, dvx, dvy), true);
  }
}

function onCanvasMouseUp() {
  if (appState.activeHandleKey || appState.isMousePanning) {
    appState.activeHandleKey = null;
    appState.isMousePanning = false;
    appState.panLastViewport = null;
    if (appState.step === 'refine') renderFrozenCanvas(true);
  }
}

function onCanvasWheel(e) {
  if (appState.step !== 'refine') return;
  e.preventDefault();
  const vp = clientToViewportNorm(e.clientX, e.clientY);
  const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
  setView(zoomAtViewportPoint(appState.view, appState.view.zoom * factor, vp.x, vp.y), true);
}

function flipManualPointsHorizontally() {
  if (appState.step !== 'refine' || !appState.currentProfile || !appState.currentTrunkPoints) return;

  const mirrorPt = (pt) => (pt ? { ...pt, x: Math.max(0.01, Math.min(0.99, 1 - pt.x)) } : pt);
  const j = appState.currentProfile.joints;
  for (const key of Object.keys(j)) {
    if (j[key]) j[key] = mirrorPt(j[key]);
  }
  const t = appState.currentTrunkPoints;
  for (const key of Object.keys(t)) {
    if (t[key]) t[key] = mirrorPt(t[key]);
  }
  if (j.ankle && j.hip) {
    appState.currentProfile.facingDir = j.ankle.x - j.hip.x >= 0 ? 1 : -1;
  }
  appState.isManualPoints = true;
  els.facingBadge.textContent =
    appState.currentProfile.facingDir >= 0 ? '偵測面向：朝右 →' : '偵測面向：← 朝左';
  renderFrozenCanvas(true);
}

function resetToAutoPoints() {
  if (!appState.autoTrunkPoints || !appState.autoJoints || !appState.currentProfile) return;
  appState.currentTrunkPoints = clonePoints(appState.autoTrunkPoints);
  appState.currentProfile.joints = cloneJoints(appState.autoJoints);
  appState.isManualPoints = false;
  if (appState.currentProfile.joints.ankle && appState.currentProfile.joints.hip) {
    appState.currentProfile.facingDir =
      appState.currentProfile.joints.ankle.x - appState.currentProfile.joints.hip.x >= 0 ? 1 : -1;
  }
  renderFrozenCanvas(true);
}

async function retakeFromStep2() {
  hideError();
  hideInfo();
  appState.frozenImageCanvas = null;
  appState.currentResult = null;
  await startCamera();
}

function startNextPatient() {
  hideError();
  hideInfo();
  stopCameraStreamOnly();
  appState.frozenImageCanvas = null;
  appState.currentProfile = null;
  appState.currentContourPoints = null;
  appState.currentTrunkPoints = null;
  appState.autoTrunkPoints = null;
  appState.autoJoints = null;
  appState.currentResult = null;
  appState.isManualPoints = false;
  ctx.clearRect(0, 0, els.canvas.width, els.canvas.height);
  els.stagePlaceholder.classList.remove('hidden');
  els.facingBadge.classList.add('hidden');
  renderWarnings([]);
  setStep('capture');
}

function confirmAndComputeType() {
  if (!appState.currentProfile || !appState.currentTrunkPoints) return;
  hideError();
  hideInfo();

  const j = appState.currentProfile.joints;
  if (j.ankle && j.hip) {
    appState.currentProfile.facingDir = j.ankle.x - j.hip.x >= 0 ? 1 : -1;
  }

  const metrics = extractBiomechanicalMetrics({
    joints: j,
    facingDir: appState.currentProfile.facingDir,
    trunkPoints: appState.currentTrunkPoints,
    aspectRatio: appState.aspectRatio,
    isManualPoints: appState.isManualPoints,
  });

  if (!metrics) {
    showError('節點座標無效，請重新確認肩、髖、踝與腳尖位置。');
    return;
  }

  if (!metrics.postureValid) {
    renderWarnings(metrics.warnings);
    showError('偵測到雙腿仍呈垂直方向，請先點「⟳ 旋轉 90°」讓受測者雙腿水平朝左或朝右，再按確認計算。');
    return;
  }

  const result = classifySitAndReach(metrics);
  if (!result) {
    showError('無法完成分類計算，請微調節點後再試。');
    return;
  }

  appState.currentResult = result;
  renderWarnings(metrics.warnings);
  renderResultDashboard(result);
  setStep('result');
  // 步驟 3 以完整 1x 視圖繪製乾淨標註報告圖
  renderFrozenCanvas(false);

  if (window.innerHeight > window.innerWidth) {
    els.resultContent.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }
}

function renderFrozenCanvas(interactive = true) {
  if (!appState.frozenImageCanvas) return;
  const w = els.canvas.width;
  const h = els.canvas.height;
  const view = appState.step === 'refine' ? appState.view : createDefaultView();

  drawZoomedBaseImage(ctx, w, h, appState.frozenImageCanvas, view);
  drawAnalysisOverlay(ctx, w, h, {
    joints: appState.currentProfile?.joints,
    contourPoints: appState.isManualPoints ? null : appState.currentContourPoints,
    trunkPoints: appState.currentTrunkPoints,
    result: appState.step === 'result' ? appState.currentResult : null,
    interactive,
    activeHandleKey: interactive ? appState.activeHandleKey : null,
    showGuide: false,
    view,
    sourceCanvasForLoupe: interactive ? appState.frozenImageCanvas : null,
  });
}

// ============================
// UI 渲染函式（嚴格防 XSS）
// ============================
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

function showInfo(msg) {
  els.infoText.textContent = msg;
  els.infoBanner.classList.remove('hidden');
}

function hideInfo() {
  els.infoBanner.classList.add('hidden');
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
  if (!result) return;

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
  els.resultSvgSlot.innerHTML = info.svg;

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

  const m = result.metrics;
  const rows = [
    [
      '踝背屈角',
      `${Math.round(m.ankleAngleDeg)}°`,
      m.ankleAngleDeg >= CALF_TIGHT_THRESHOLD_DEG ? 'alert' : 'ok',
    ],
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
    ['軀幹前屈角', `${Math.round(m.trunkAngleDeg)}°`, m.trunkAngleDeg >= 65 ? 'warn' : 'ok'],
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
