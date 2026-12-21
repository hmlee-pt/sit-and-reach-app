/**
 * Canvas 視覺疊加層繪製與本機 PNG 評估圖卡匯出模組
 * - 內建相容 iOS 15 與舊版瀏覽器之圓角矩形繪製（不依賴原生 ctx.roundRect）
 * - 支援 iOS / Android 原生系統分享一鍵存入相簿（Web Share API），桌機自動降級為檔案下載
 * - 支援定格微調與純手動標點模式（完整可拖曳關鍵點）
 */

import { CALF_TIGHT_THRESHOLD_DEG } from './classifier.js';

const HANDLE_LABELS = {
  sacrum: '薦骨',
  lumbar: '腰椎',
  thoracic: '胸椎',
  cervical: '頸胸',
  shoulder: '肩',
  hip: '髖',
  knee: '膝',
  ankle: '踝',
  heel: '足跟',
  footIndex: '腳尖',
  handTip: '指尖',
};

const HANDLE_COLORS = {
  sacrum: '#f59e0b',
  lumbar: '#ec4899',
  thoracic: '#38bdf8',
  cervical: '#a855f7',
  shoulder: '#94a3b8',
  hip: '#fb923c',
  knee: '#cbd5e1',
  ankle: '#34d399',
  heel: '#14b8a6',
  footIndex: '#22c55e',
  handTip: '#eab308',
};

function toPx(pt, w, h) {
  return { x: pt.x * w, y: pt.y * h };
}

/**
 * 跨瀏覽器安全圓角矩形路徑（相容 iOS 15 / 舊版平板 Safari）
 */
export function drawRoundRectPath(ctx, x, y, width, height, radius) {
  const r = Math.min(radius, width / 2, height / 2);
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + width, y, x + width, y + height, r);
  ctx.arcTo(x + width, y + height, x, y + height, r);
  ctx.arcTo(x, y + height, x, y, r);
  ctx.arcTo(x, y, x + width, y, r);
  ctx.closePath();
}

/**
 * 繪製側面拍攝引導參考線
 */
export function drawGuideOverlay(ctx, w, h) {
  ctx.save();
  const floorY = h * 0.78;
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.45)';
  ctx.lineWidth = Math.max(1.5, w * 0.0025);
  ctx.setLineDash([8, 6]);
  ctx.beginPath();
  ctx.moveTo(w * 0.08, floorY);
  ctx.lineTo(w * 0.92, floorY);
  ctx.stroke();

  ctx.strokeStyle = 'rgba(56, 189, 248, 0.28)';
  ctx.strokeRect(w * 0.06, h * 0.14, w * 0.88, h * 0.72);
  ctx.setLineDash([]);

  const fontSize = Math.max(12, Math.round(w * 0.023));
  ctx.font = `600 ${fontSize}px system-ui, -apple-system, sans-serif`;
  ctx.fillStyle = 'rgba(226, 232, 240, 0.8)';
  ctx.textAlign = 'center';
  ctx.fillText('請保持 90° 純側面全身入鏡，雙腿水平伸直貼於參考線', w * 0.5, floorY + fontSize * 1.45);
  ctx.restore();
}

/**
 * 繪製平滑三次貝茲樣條
 */
function drawSmoothSpline(ctx, pts, color, lineWidth) {
  if (!pts || pts.length < 2) return;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.beginPath();
  ctx.moveTo(pts[0].x, pts[0].y);

  if (pts.length === 2) {
    ctx.lineTo(pts[1].x, pts[1].y);
  } else {
    for (let i = 0; i < pts.length - 1; i++) {
      const p0 = pts[Math.max(0, i - 1)];
      const p1 = pts[i];
      const p2 = pts[i + 1];
      const p3 = pts[Math.min(pts.length - 1, i + 2)];
      const cp1x = p1.x + (p2.x - p0.x) / 6;
      const cp1y = p1.y + (p2.y - p0.y) / 6;
      const cp2x = p2.x - (p3.x - p1.x) / 6;
      const cp2y = p2.y - (p3.y - p1.y) / 6;
      ctx.bezierCurveTo(cp1x, cp1y, cp2x, cp2y, p2.x, p2.y);
    }
  }
  ctx.stroke();
  ctx.restore();
}

/**
 * 在畫布上繪製完整生物力學分析疊加層
 */
export function drawAnalysisOverlay(ctx, w, h, state) {
  const {
    joints,
    contourPoints,
    controlPoints,
    result,
    interactive = false,
    manualAllJoints = false,
    activeHandleKey = null,
    showGuide = false,
  } = state;

  if (showGuide) {
    drawGuideOverlay(ctx, w, h);
  }
  if (!joints) return;

  const scale = Math.max(1, Math.min(w, h) / 480);
  const metrics = result?.metrics;

  ctx.save();

  const drawBone = (a, b, color, width = 3.2 * scale) => {
    if (!a || !b) return;
    const pa = toPx(a, w, h);
    const pb = toPx(b, w, h);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(pa.x, pa.y);
    ctx.lineTo(pb.x, pb.y);
    ctx.stroke();
  };

  const kneeWarn = metrics && metrics.kneeAngleDeg < 160;
  const calfTight = metrics && metrics.ankleAngleDeg >= CALF_TIGHT_THRESHOLD_DEG;
  const hamstringTight = metrics && metrics.pelvicTiltDeg <= -6;

  // 腿部與足部
  drawBone(joints.hip, joints.knee, hamstringTight ? '#f59e0b' : 'rgba(226,232,240,0.85)');
  drawBone(joints.knee, joints.ankle, kneeWarn ? '#fb7185' : 'rgba(226,232,240,0.85)');
  drawBone(
    joints.heel || joints.ankle,
    joints.footIndex,
    calfTight ? '#fb7185' : '#22c55e',
    4.2 * scale
  );
  if (joints.heel) {
    drawBone(joints.ankle, joints.heel, calfTight ? '#fb7185' : '#22c55e', 2.8 * scale);
  }

  // 軀幹中軸（虛線）
  ctx.save();
  ctx.setLineDash([5 * scale, 5 * scale]);
  drawBone(joints.hip, joints.shoulder, 'rgba(148,163,184,0.55)', 2 * scale);
  ctx.restore();

  // 手臂
  drawBone(joints.shoulder, joints.elbow, 'rgba(148,163,184,0.8)', 2.8 * scale);
  drawBone(joints.elbow, joints.wrist, 'rgba(148,163,184,0.8)', 2.8 * scale);
  if (joints.index) {
    drawBone(joints.wrist || joints.shoulder, joints.index, '#eab308', 2.8 * scale);
  }

  // 關鍵關節點
  const jointList = [
    joints.shoulder,
    joints.elbow,
    joints.wrist,
    joints.hip,
    joints.knee,
    joints.ankle,
    joints.footIndex,
  ].filter(Boolean);

  for (const j of jointList) {
    const p = toPx(j, w, h);
    ctx.fillStyle = '#0f172a';
    ctx.strokeStyle = '#e2e8f0';
    ctx.lineWidth = 2 * scale;
    ctx.beginPath();
    ctx.arc(p.x, p.y, 4.2 * scale, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  // 背部外輪廓曲線
  const lumbarColor = !metrics
    ? '#38bdf8'
    : metrics.lumbarBendDeg <= -5.5
      ? '#ec4899'
      : metrics.lumbarBendDeg <= 11
        ? '#fb7185'
        : '#22c55e';

  const thoracicColor = !metrics
    ? '#38bdf8'
    : metrics.thoracicBendDeg >= 38 && metrics.lumbarBendDeg <= 12
      ? '#38bdf8'
      : '#22c55e';

  if (interactive && controlPoints) {
    const pS = toPx(controlPoints.sacrum, w, h);
    const pL = toPx(controlPoints.lumbar, w, h);
    const pT = toPx(controlPoints.thoracic, w, h);
    const pC = toPx(controlPoints.cervical, w, h);

    drawSmoothSpline(ctx, [pS, pL, pT, pC], 'rgba(15, 23, 42, 0.75)', 9 * scale);
    drawSmoothSpline(ctx, [pS, pL, pT], lumbarColor, 5 * scale);
    drawSmoothSpline(ctx, [pL, pT, pC], thoracicColor, 4.2 * scale);
  } else if (contourPoints && contourPoints.length >= 6) {
    const pxPts = contourPoints.map((p) => toPx(p, w, h));
    const splitIdx = Math.floor(pxPts.length * 0.56);
    const lowerPts = pxPts.slice(0, splitIdx + 1);
    const upperPts = pxPts.slice(splitIdx);

    drawSmoothSpline(ctx, pxPts, 'rgba(15, 23, 42, 0.65)', 8.5 * scale);
    drawSmoothSpline(ctx, lowerPts, lumbarColor, 4.8 * scale);
    drawSmoothSpline(ctx, upperPts, thoracicColor, 4.8 * scale);
  }

  // 浮動角度標籤
  if (metrics && metrics.postureValid !== false) {
    const fontSize = Math.max(11, Math.round(12 * scale));
    ctx.font = `700 ${fontSize}px system-ui, -apple-system, sans-serif`;

    const drawBadge = (text, x, y, bg) => {
      const padX = 6 * scale;
      const padY = 3 * scale;
      const tw = ctx.measureText(text).width;
      const bx = Math.max(6, Math.min(w - tw - padX * 2 - 6, x));
      const by = Math.max(fontSize + 8, Math.min(h - 10, y));
      ctx.fillStyle = bg;
      drawRoundRectPath(ctx, bx, by - fontSize - padY, tw + padX * 2, fontSize + padY * 2, 6 * scale);
      ctx.fill();
      ctx.fillStyle = '#ffffff';
      ctx.textAlign = 'left';
      ctx.fillText(text, bx + padX, by - padY * 0.3);
    };

    const anklePx = toPx(joints.ankle, w, h);
    drawBadge(
      `踝 ${Math.round(metrics.ankleAngleDeg)}°`,
      anklePx.x - 16 * scale,
      anklePx.y + 26 * scale,
      calfTight ? 'rgba(225, 29, 72, 0.9)' : 'rgba(15, 23, 42, 0.8)'
    );

    if (controlPoints?.lumbar) {
      const lumPx = toPx(controlPoints.lumbar, w, h);
      const lumText =
        metrics.lumbarBendDeg <= -5.5
          ? `腰椎前凸 ${Math.round(metrics.lumbarBendDeg)}°`
          : `腰彎 ${Math.round(metrics.lumbarBendDeg)}°`;
      drawBadge(
        lumText,
        lumPx.x - 52 * scale,
        lumPx.y - 10 * scale,
        metrics.lumbarBendDeg <= -5.5
          ? 'rgba(219, 39, 119, 0.92)'
          : metrics.lumbarBendDeg <= 11
            ? 'rgba(225, 29, 72, 0.85)'
            : 'rgba(22, 163, 74, 0.88)'
      );
    }
  }

  // 定格微調／手動標點控制手柄
  if (interactive && controlPoints) {
    const handles = getInteractiveHandles(controlPoints, joints, manualAllJoints);
    const r = Math.max(10, 11 * scale);
    const fontSize = Math.max(11, Math.round(11.5 * scale));

    for (const [key, pt] of Object.entries(handles)) {
      if (!pt) continue;
      const p = toPx(pt, w, h);
      const isActive = key === activeHandleKey;
      const col = HANDLE_COLORS[key] || '#38bdf8';

      ctx.fillStyle = isActive ? 'rgba(255,255,255,0.38)' : 'rgba(15,23,42,0.48)';
      ctx.beginPath();
      ctx.arc(p.x, p.y, r * (isActive ? 1.55 : 1.28), 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = col;
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2.4 * scale;
      ctx.beginPath();
      ctx.arc(p.x, p.y, r * 0.72, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.font = `700 ${fontSize}px system-ui, -apple-system, sans-serif`;
      const label = HANDLE_LABELS[key] || key;
      const tw = ctx.measureText(label).width;
      const lx = Math.max(4, Math.min(w - tw - 12, p.x + r * 1.05));
      const ly = Math.max(fontSize + 4, Math.min(h - 6, p.y + fontSize * 0.35));
      ctx.fillStyle = 'rgba(15, 23, 42, 0.86)';
      drawRoundRectPath(ctx, lx - 4, ly - fontSize, tw + 8, fontSize + 5, 4);
      ctx.fill();
      ctx.fillStyle = '#f8fafc';
      ctx.textAlign = 'left';
      ctx.fillText(label, lx, ly);
    }
  }

  ctx.restore();
}

/**
 * 統一定格微調／純手動標點之可拖曳控制點集合
 */
export function getInteractiveHandles(controlPoints, joints, manualAllJoints = false) {
  const handles = {};
  if (controlPoints) {
    handles.sacrum = controlPoints.sacrum;
    handles.lumbar = controlPoints.lumbar;
    handles.thoracic = controlPoints.thoracic;
    handles.cervical = controlPoints.cervical;
  }
  if (manualAllJoints && joints) {
    if (joints.shoulder) handles.shoulder = joints.shoulder;
    if (joints.hip) handles.hip = joints.hip;
    if (joints.knee) handles.knee = joints.knee;
    if (joints.ankle) handles.ankle = joints.ankle;
    if (joints.heel) handles.heel = joints.heel;
  }
  if (joints?.footIndex) handles.footIndex = joints.footIndex;
  if (joints?.index || joints?.wrist) handles.handTip = joints.index || joints.wrist;
  return handles;
}

/**
 * 本機合成完整 PNG 評估報告圖卡：
 * - 手機支援 Web Share API (files) 時（iOS Safari 15+ / Android Chrome）可直接叫出原生分享存進相簿
 * - 桌機或不支援檔案分享時自動降級為瀏覽器本機下載
 */
export async function exportReportPng({ sourceCanvas, result }) {
  if (!sourceCanvas || !result) return { method: 'none' };

  const outW = 1080;
  const srcRatio = sourceCanvas.height / Math.max(1, sourceCanvas.width);
  const imgH = Math.min(720, Math.round((outW - 72) * srcRatio));
  const headerH = 112;
  const infoH = 440;
  const outH = headerH + imgH + infoH + 40;

  const card = document.createElement('canvas');
  card.width = outW;
  card.height = outH;
  const ctx = card.getContext('2d');

  ctx.fillStyle = '#0b1120';
  ctx.fillRect(0, 0, outW, outH);

  ctx.fillStyle = '#111827';
  ctx.fillRect(0, 0, outW, headerH);
  ctx.fillStyle = '#38bdf8';
  ctx.fillRect(0, headerH - 3, outW, 3);

  ctx.fillStyle = '#f8fafc';
  ctx.font = '700 34px system-ui, -apple-system, sans-serif';
  ctx.fillText('坐姿體前屈評估報告 · Sit & Reach Type A–H', 36, 52);

  const now = new Date();
  const stamp = `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, '0')}-${String(
    now.getDate()
  ).padStart(2, '0')} ${String(now.getHours()).padStart(2, '0')}:${String(
    now.getMinutes()
  ).padStart(2, '0')}`;
  ctx.fillStyle = '#94a3b8';
  ctx.font = '500 22px system-ui, -apple-system, sans-serif';
  ctx.fillText(`評估時間：${stamp}（100% 裝置本機運算，無個資與雲端紀錄）`, 36, 90);

  const targetBoxW = outW - 72;
  const scale = Math.min(targetBoxW / sourceCanvas.width, imgH / sourceCanvas.height);
  const drawW = Math.round(sourceCanvas.width * scale);
  const drawH = Math.round(sourceCanvas.height * scale);
  const drawX = Math.round((outW - drawW) / 2);
  const drawY = headerH + 20 + Math.round((imgH - drawH) / 2);

  ctx.fillStyle = '#020617';
  drawRoundRectPath(ctx, 36, headerH + 20, targetBoxW, imgH, 16);
  ctx.fill();
  ctx.drawImage(sourceCanvas, drawX, drawY, drawW, drawH);

  let y = headerH + imgH + 46;
  const info = result.info;
  ctx.fillStyle = '#1e293b';
  drawRoundRectPath(ctx, 36, y, outW - 72, 128, 16);
  ctx.fill();

  ctx.fillStyle = info.accentColor || '#38bdf8';
  drawRoundRectPath(ctx, 56, y + 22, 130, 84, 14);
  ctx.fill();

  ctx.fillStyle = '#020617';
  ctx.font = '800 44px system-ui, -apple-system, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(`Type ${result.type}`, 121, y + 78);

  ctx.textAlign = 'left';
  ctx.fillStyle = '#f8fafc';
  ctx.font = '700 30px system-ui, -apple-system, sans-serif';
  ctx.fillText(info.nameZh, 208, y + 54);

  ctx.fillStyle = '#cbd5e1';
  ctx.font = '500 22px system-ui, -apple-system, sans-serif';
  const confPct = Math.round(result.confidence * 100);
  const secPct = Math.round(result.secondaryConfidence * 100);
  ctx.fillText(
    `${info.nameEn}  |  信心度 ${confPct}%（次可能：Type ${result.secondaryType} ${secPct}%）`,
    208,
    y + 92
  );

  y += 148;
  const m = result.metrics;
  const metricCells = [
    ['踝關節角度', `${Math.round(m.ankleAngleDeg)}°`],
    ['骨盆/薦骨傾角', `${m.pelvicTiltDeg >= 0 ? '+' : ''}${Math.round(m.pelvicTiltDeg)}°`],
    ['腰椎曲度', `${m.lumbarBendDeg >= 0 ? '+' : ''}${Math.round(m.lumbarBendDeg)}°`],
    ['胸椎曲度', `${m.thoracicBendDeg >= 0 ? '+' : ''}${Math.round(m.thoracicBendDeg)}°`],
    ['指尖到達比', `${Math.round(m.reachRatio * 100)}%`],
    ['膝關節伸直', `${Math.round(m.kneeAngleDeg)}°`],
  ];

  const colW = (outW - 72 - 20 * 2) / 3;
  metricCells.forEach(([label, value], idx) => {
    const col = idx % 3;
    const row = Math.floor(idx / 3);
    const cx = 36 + col * (colW + 20);
    const cy = y + row * 82;
    ctx.fillStyle = '#111827';
    drawRoundRectPath(ctx, cx, cy, colW, 68, 12);
    ctx.fill();

    ctx.fillStyle = '#94a3b8';
    ctx.font = '500 19px system-ui, -apple-system, sans-serif';
    ctx.fillText(label, cx + 18, cy + 28);

    ctx.fillStyle = '#f8fafc';
    ctx.font = '700 26px system-ui, -apple-system, sans-serif';
    ctx.fillText(value, cx + 18, cy + 56);
  });

  y += 178;
  ctx.fillStyle = '#cbd5e1';
  ctx.font = '500 21px system-ui, -apple-system, sans-serif';
  wrapText(ctx, `臨床判讀：${info.summaryZh}`, 36, y, outW - 72, 30);

  ctx.fillStyle = '#64748b';
  ctx.font = '500 18px system-ui, -apple-system, sans-serif';
  ctx.fillText(
    '※ 本報告僅供物理治療／復健評估輔助參考，不可單獨作為正式醫療診斷依據。',
    36,
    outH - 22
  );

  const fileStamp = `${now.getFullYear()}${String(now.getMonth() + 1).padStart(2, '0')}${String(
    now.getDate()
  ).padStart(2, '0')}_${String(now.getHours()).padStart(2, '0')}${String(
    now.getMinutes()
  ).padStart(2, '0')}`;
  const fileName = `sit-and-reach-Type${result.type}-${fileStamp}.png`;

  // 優先在行動觸控裝置嘗試原生 Web Share API（iOS Safari 可一鍵「儲存影像」進相簿）
  const isTouchMobile =
    typeof navigator !== 'undefined' &&
    typeof window !== 'undefined' &&
    ('ontouchstart' in window || navigator.maxTouchPoints > 0);

  const blob = await new Promise((resolve) => card.toBlob(resolve, 'image/png'));
  if (blob && isTouchMobile && navigator.share && navigator.canShare) {
    try {
      const file = new File([blob], fileName, { type: 'image/png' });
      if (navigator.canShare({ files: [file] })) {
        await navigator.share({
          files: [file],
          title: `坐姿體前屈評估報告 Type ${result.type}`,
        });
        return { method: 'share' };
      }
    } catch (err) {
      // 使用者主動取消分享表單時不視為錯誤，亦不再重複下載
      if (err?.name === 'AbortError') {
        return { method: 'cancelled' };
      }
    }
  }

  // 標準瀏覽器本機下載備援
  const link = document.createElement('a');
  link.download = fileName;
  if (blob) {
    const url = URL.createObjectURL(blob);
    link.href = url;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
  } else {
    link.href = card.toDataURL('image/png');
    link.click();
  }
  return { method: 'download' };
}

function wrapText(ctx, text, x, y, maxWidth, lineHeight) {
  let line = '';
  let curY = y;
  for (const ch of text) {
    const testLine = line + ch;
    if (ctx.measureText(testLine).width > maxWidth && line.length > 0) {
      ctx.fillText(line, x, curY);
      line = ch;
      curY += lineHeight;
    } else {
      line = testLine;
    }
  }
  if (line) ctx.fillText(line, x, curY);
}
