/**
 * Canvas 視覺疊加層繪製與本機 PNG 評估圖卡匯出模組
 * 完全於瀏覽器本機繪製，不將任何影像傳送至外部伺服器。
 */

const HANDLE_LABELS = {
  sacrum: '薦骨',
  lumbar: '腰椎',
  thoracic: '胸椎',
  cervical: '頸胸',
  footIndex: '腳尖',
  handTip: '指尖',
};

const HANDLE_COLORS = {
  sacrum: '#f59e0b',
  lumbar: '#ec4899',
  thoracic: '#38bdf8',
  cervical: '#a855f7',
  footIndex: '#22c55e',
  handTip: '#eab308',
};

/**
 * 將歸一化座標 (0..1) 轉成 Canvas 像素座標
 */
function toPx(pt, w, h) {
  return { x: pt.x * w, y: pt.y * h };
}

/**
 * 繪製側面拍攝引導參考線（在等待受測者入鏡或開啟導引時顯示）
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

  // 邊框安全區
  ctx.strokeStyle = 'rgba(56, 189, 248, 0.28)';
  ctx.strokeRect(w * 0.06, h * 0.14, w * 0.88, h * 0.72);
  ctx.setLineDash([]);

  // 提示文字
  const fontSize = Math.max(12, Math.round(w * 0.024));
  ctx.font = `600 ${fontSize}px system-ui, -apple-system, sans-serif`;
  ctx.fillStyle = 'rgba(226, 232, 240, 0.78)';
  ctx.textAlign = 'center';
  ctx.fillText('請保持 90° 純側面全身入鏡，雙膝伸直貼於水平線', w * 0.5, floorY + fontSize * 1.45);
  ctx.restore();
}

/**
 * 繪製平滑三次貝茲樣條（Catmull-Rom 轉貝茲）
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

  // 1. 骨架連線（依據健康/緊繃狀態著色）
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
  const calfTight = metrics && metrics.ankleAngleDeg >= 109;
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
    drawBone(joints.wrist, joints.index, '#eab308', 2.8 * scale);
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

  // 2. 背部外輪廓曲線（依腰椎與胸椎狀態上色）
  const lumbarColor = !metrics
    ? '#38bdf8'
    : metrics.lumbarBendDeg <= -5.5
      ? '#ec4899' // Lordosis 內凹前凸
      : metrics.lumbarBendDeg <= 11
        ? '#fb7185' // 平直緊繃
        : '#22c55e'; // 正常圓弧

  const thoracicColor = !metrics
    ? '#38bdf8'
    : metrics.thoracicBendDeg >= 38 && metrics.lumbarBendDeg <= 12
      ? '#38bdf8' // 上背過度拉長代償
      : '#22c55e';

  if (interactive && controlPoints) {
    // 手動微調模式：直接由 4 個控制點畫出即時平滑脊椎曲線
    const pS = toPx(controlPoints.sacrum, w, h);
    const pL = toPx(controlPoints.lumbar, w, h);
    const pT = toPx(controlPoints.thoracic, w, h);
    const pC = toPx(controlPoints.cervical, w, h);

    // 外光暈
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

  // 3. 浮動角度標籤（踝角與腰椎曲度）
  if (metrics) {
    const fontSize = Math.max(11, Math.round(12 * scale));
    ctx.font = `700 ${fontSize}px system-ui, -apple-system, sans-serif`;

    const drawBadge = (text, x, y, bg) => {
      const padX = 6 * scale;
      const padY = 3 * scale;
      const tw = ctx.measureText(text).width;
      const bx = Math.max(6, Math.min(w - tw - padX * 2 - 6, x));
      const by = Math.max(fontSize + 8, Math.min(h - 10, y));
      ctx.fillStyle = bg;
      ctx.beginPath();
      ctx.roundRect(bx, by - fontSize - padY, tw + padX * 2, fontSize + padY * 2, 6 * scale);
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

  // 4. 定格微調控制點（大型觸控手柄）
  if (interactive && controlPoints) {
    const handles = getInteractiveHandles(controlPoints, joints);
    const r = Math.max(10, 11 * scale);
    const fontSize = Math.max(11, Math.round(11.5 * scale));

    for (const [key, pt] of Object.entries(handles)) {
      if (!pt) continue;
      const p = toPx(pt, w, h);
      const isActive = key === activeHandleKey;
      const col = HANDLE_COLORS[key] || '#38bdf8';

      // 外環（觸控視覺提示）
      ctx.fillStyle = isActive ? 'rgba(255,255,255,0.35)' : 'rgba(15,23,42,0.45)';
      ctx.beginPath();
      ctx.arc(p.x, p.y, r * (isActive ? 1.55 : 1.3), 0, Math.PI * 2);
      ctx.fill();

      // 內圓
      ctx.fillStyle = col;
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2.4 * scale;
      ctx.beginPath();
      ctx.arc(p.x, p.y, r * 0.72, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // 標籤
      ctx.font = `700 ${fontSize}px system-ui, -apple-system, sans-serif`;
      ctx.fillStyle = '#0f172a';
      const label = HANDLE_LABELS[key] || key;
      const tw = ctx.measureText(label).width;
      const lx = Math.max(4, Math.min(w - tw - 12, p.x + r * 1.1));
      const ly = Math.max(fontSize + 4, Math.min(h - 6, p.y + fontSize * 0.35));
      ctx.fillStyle = 'rgba(15, 23, 42, 0.85)';
      ctx.beginPath();
      ctx.roundRect(lx - 4, ly - fontSize, tw + 8, fontSize + 5, 4);
      ctx.fill();
      ctx.fillStyle = '#f8fafc';
      ctx.textAlign = 'left';
      ctx.fillText(label, lx, ly);
    }
  }

  ctx.restore();
}

/**
 * 統一定格模式可拖曳控制點集合
 */
export function getInteractiveHandles(controlPoints, joints) {
  const handles = {};
  if (controlPoints) {
    handles.sacrum = controlPoints.sacrum;
    handles.lumbar = controlPoints.lumbar;
    handles.thoracic = controlPoints.thoracic;
    handles.cervical = controlPoints.cervical;
  }
  if (joints?.footIndex) handles.footIndex = joints.footIndex;
  if (joints?.index || joints?.wrist) handles.handTip = joints.index || joints.wrist;
  return handles;
}

/**
 * 本機合成完整 PNG 評估報告圖卡並觸發下載（零伺服器上傳、無個資留存）
 */
export function exportReportPng({ sourceCanvas, result }) {
  if (!sourceCanvas || !result) return;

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

  // 背景
  ctx.fillStyle = '#0b1120';
  ctx.fillRect(0, 0, outW, outH);

  // 頂部標題列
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

  // 標註影像（維持原比例置中）
  const targetBoxW = outW - 72;
  const scale = Math.min(targetBoxW / sourceCanvas.width, imgH / sourceCanvas.height);
  const drawW = Math.round(sourceCanvas.width * scale);
  const drawH = Math.round(sourceCanvas.height * scale);
  const drawX = Math.round((outW - drawW) / 2);
  const drawY = headerH + 20 + Math.round((imgH - drawH) / 2);

  ctx.fillStyle = '#020617';
  ctx.beginPath();
  ctx.roundRect(36, headerH + 20, targetBoxW, imgH, 16);
  ctx.fill();
  ctx.drawImage(sourceCanvas, drawX, drawY, drawW, drawH);

  // 判定結果橫幅
  let y = headerH + imgH + 46;
  const info = result.info;
  ctx.fillStyle = '#1e293b';
  ctx.beginPath();
  ctx.roundRect(36, y, outW - 72, 128, 16);
  ctx.fill();

  ctx.fillStyle = info.accentColor || '#38bdf8';
  ctx.beginPath();
  ctx.roundRect(56, y + 22, 130, 84, 14);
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

  // 六項量化數據格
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
    ctx.beginPath();
    ctx.roundRect(cx, cy, colW, 68, 12);
    ctx.fill();

    ctx.fillStyle = '#94a3b8';
    ctx.font = '500 19px system-ui, -apple-system, sans-serif';
    ctx.fillText(label, cx + 18, cy + 28);

    ctx.fillStyle = '#f8fafc';
    ctx.font = '700 26px system-ui, -apple-system, sans-serif';
    ctx.fillText(value, cx + 18, cy + 56);
  });

  // 臨床摘要與免責聲明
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

  // 觸發下載
  const link = document.createElement('a');
  const fileStamp = `${now.getFullYear()}${String(now.getMonth() + 1).padStart(2, '0')}${String(
    now.getDate()
  ).padStart(2, '0')}_${String(now.getHours()).padStart(2, '0')}${String(
    now.getMinutes()
  ).padStart(2, '0')}`;
  link.download = `sit-and-reach-Type${result.type}-${fileStamp}.png`;
  link.href = card.toDataURL('image/png');
  link.click();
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
