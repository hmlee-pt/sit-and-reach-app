/**
 * Canvas 視覺疊加層繪製與本機 PNG 評估圖卡匯出模組（v3）
 * - 精簡為 9 個清晰標點：肩、髖、踝、腳尖、指尖 ＋ 肩髖之間 4 個背部點（上背、中背、上腰、下腰）
 * - 忽略膝關節伸直度，圖卡改顯示「軀幹前屈角」
 * - 內建相容 iOS 15 之圓角繪製與 Web Share API 一鍵存相簿
 */

import { CALF_TIGHT_THRESHOLD_DEG } from './classifier.js';

const HANDLE_LABELS = {
  shoulder: '肩',
  upperBack: '上背',
  midBack: '中背',
  upperLumbar: '上腰',
  lowLumbar: '下腰',
  hip: '髖',
  ankle: '踝',
  footIndex: '腳尖',
  handTip: '指尖',
};

const HANDLE_COLORS = {
  shoulder: '#94a3b8',
  upperBack: '#a855f7',
  midBack: '#38bdf8',
  upperLumbar: '#ec4899',
  lowLumbar: '#f59e0b',
  hip: '#fb923c',
  ankle: '#34d399',
  footIndex: '#22c55e',
  handTip: '#eab308',
};

function toPx(pt, w, h) {
  return { x: pt.x * w, y: pt.y * h };
}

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
  ctx.fillText('請保持 90° 純側面全身入鏡，雙腿水平朝左或朝右', w * 0.5, floorY + fontSize * 1.45);
  ctx.restore();
}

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

export function drawAnalysisOverlay(ctx, w, h, state) {
  const {
    joints,
    contourPoints,
    trunkPoints,
    result,
    interactive = false,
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

  const calfTight = metrics && metrics.ankleAngleDeg >= CALF_TIGHT_THRESHOLD_DEG;
  const hamstringTight = metrics && metrics.pelvicTiltDeg <= -6;

  // 下肢基準線：直接連接「髖 → 踝」（不顯示或檢核膝蓋），以及「踝 → 腳尖」
  drawBone(joints.hip, joints.ankle, hamstringTight ? '#f59e0b' : 'rgba(226,232,240,0.85)');
  drawBone(joints.ankle, joints.footIndex, calfTight ? '#fb7185' : '#22c55e', 4.2 * scale);

  // 軀幹中軸虛線（髖 → 肩）
  ctx.save();
  ctx.setLineDash([5 * scale, 5 * scale]);
  drawBone(joints.hip, joints.shoulder, 'rgba(148,163,184,0.45)', 2 * scale);
  ctx.restore();

  // 手臂連線（肩 → 指尖）
  const handTip = joints.index || joints.wrist;
  if (handTip) {
    drawBone(joints.shoulder, handTip, '#eab308', 2.8 * scale);
  }

  // 核心關節點（非互動模式）
  if (!interactive) {
    const coreList = [joints.shoulder, joints.hip, joints.ankle, joints.footIndex, handTip].filter(
      Boolean
    );
    for (const j of coreList) {
      const p = toPx(j, w, h);
      ctx.fillStyle = '#0f172a';
      ctx.strokeStyle = '#e2e8f0';
      ctx.lineWidth = 2 * scale;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 4.2 * scale, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }

  // 背部 4 點曲度色帶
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

  if (interactive && trunkPoints) {
    const p0 = toPx(trunkPoints.lowLumbar, w, h);
    const p1 = toPx(trunkPoints.upperLumbar, w, h);
    const p2 = toPx(trunkPoints.midBack, w, h);
    const p3 = toPx(trunkPoints.upperBack, w, h);

    // 淡虛線連結 髖↔下腰 與 上背↔肩，強化整體視覺對應
    ctx.save();
    ctx.setLineDash([4 * scale, 4 * scale]);
    drawBone(joints.hip, trunkPoints.lowLumbar, 'rgba(248, 250, 252, 0.35)', 1.8 * scale);
    drawBone(trunkPoints.upperBack, joints.shoulder, 'rgba(248, 250, 252, 0.35)', 1.8 * scale);
    ctx.restore();

    drawSmoothSpline(ctx, [p0, p1, p2, p3], 'rgba(15, 23, 42, 0.75)', 9 * scale);
    drawSmoothSpline(ctx, [p0, p1, p2], lumbarColor, 5 * scale);
    drawSmoothSpline(ctx, [p1, p2, p3], thoracicColor, 4.4 * scale);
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

    if (trunkPoints?.upperLumbar) {
      const lumPx = toPx(trunkPoints.upperLumbar, w, h);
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

  // 精簡 9 個觸控手柄（3 關節 + 4 軀幹背部點 + 腳尖 + 指尖）
  if (interactive && trunkPoints) {
    const handles = getInteractiveHandles(trunkPoints, joints);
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
 * 統一 9 個精簡互動控制點：
 * 關節/端點（5）：肩、髖、踝、腳尖、指尖
 * 軀幹背部（4）：上背、中背、上腰、下腰
 */
export function getInteractiveHandles(trunkPoints, joints) {
  const handles = {};
  if (joints?.shoulder) handles.shoulder = joints.shoulder;
  if (trunkPoints) {
    handles.upperBack = trunkPoints.upperBack;
    handles.midBack = trunkPoints.midBack;
    handles.upperLumbar = trunkPoints.upperLumbar;
    handles.lowLumbar = trunkPoints.lowLumbar;
  }
  if (joints?.hip) handles.hip = joints.hip;
  if (joints?.ankle) handles.ankle = joints.ankle;
  if (joints?.footIndex) handles.footIndex = joints.footIndex;
  if (joints?.index || joints?.wrist) handles.handTip = joints.index || joints.wrist;
  return handles;
}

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
    ['骨盆／下腰傾角', `${m.pelvicTiltDeg >= 0 ? '+' : ''}${Math.round(m.pelvicTiltDeg)}°`],
    ['腰椎曲度', `${m.lumbarBendDeg >= 0 ? '+' : ''}${Math.round(m.lumbarBendDeg)}°`],
    ['胸椎曲度', `${m.thoracicBendDeg >= 0 ? '+' : ''}${Math.round(m.thoracicBendDeg)}°`],
    ['指尖到達比', `${Math.round(m.reachRatio * 100)}%`],
    ['軀幹前屈角', `${Math.round(m.trunkAngleDeg)}°`],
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
      if (err?.name === 'AbortError') {
        return { method: 'cancelled' };
      }
    }
  }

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
