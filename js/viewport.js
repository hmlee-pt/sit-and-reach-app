/**
 * 相片縮放、平移與自動聚焦人物座標模組（Viewport Transform）
 * 純函式設計，確保 1x ~ 4.5x 縮放與拖曳節點座標 100% 精準對齊，零漂移。
 */

export const MIN_ZOOM = 1.0;
export const MAX_ZOOM = 4.5;

export function createDefaultView() {
  return { zoom: 1.0, cx: 0.5, cy: 0.5 };
}

/**
 * 限制縮放倍率與視窗中心點，確保相片邊緣不露出黑邊
 */
export function clampView(view) {
  const zoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, Number(view?.zoom) || 1.0));
  const halfSpan = 0.5 / zoom;
  const cx = Math.max(halfSpan, Math.min(1 - halfSpan, Number(view?.cx ?? 0.5)));
  const cy = Math.max(halfSpan, Math.min(1 - halfSpan, Number(view?.cy ?? 0.5)));
  return { zoom, cx, cy };
}

/**
 * 將歸一化原圖座標 (0..1) 轉換為當前視口內的歸一化座標 (0..1)
 */
export function imageToViewport(pt, view) {
  const v = clampView(view);
  const halfSpan = 0.5 / v.zoom;
  return {
    x: (pt.x - (v.cx - halfSpan)) * v.zoom,
    y: (pt.y - (v.cy - halfSpan)) * v.zoom,
  };
}

/**
 * 將視口內歸一化座標 (0..1) 反推為原圖歸一化座標 (0..1)
 */
export function viewportToImage(vpt, view) {
  const v = clampView(view);
  const halfSpan = 0.5 / v.zoom;
  return {
    x: Math.max(0.005, Math.min(0.995, v.cx - halfSpan + vpt.x / v.zoom)),
    y: Math.max(0.005, Math.min(0.995, v.cy - halfSpan + vpt.y / v.zoom)),
  };
}

/**
 * 以指定視口焦點 (anchorVx, anchorVy) 為中心調整縮放倍率（雙指捏合縮放不跑位）
 */
export function zoomAtViewportPoint(view, targetZoom, anchorVx = 0.5, anchorVy = 0.5) {
  const curr = clampView(view);
  const nextZoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, targetZoom));
  const imgAnchor = viewportToImage({ x: anchorVx, y: anchorVy }, curr);
  const nextHalf = 0.5 / nextZoom;
  // 滿足 imgAnchor.x = nextCx - nextHalf + anchorVx / nextZoom
  const nextCx = imgAnchor.x + nextHalf - anchorVx / nextZoom;
  const nextCy = imgAnchor.y + nextHalf - anchorVy / nextZoom;
  return clampView({ zoom: nextZoom, cx: nextCx, cy: nextCy });
}

/**
 * 依據視口位移量 (dvx, dvy) 平移視圖（手指往右拉，視窗中心往左移）
 */
export function panViewByViewportDelta(view, dvx, dvy) {
  const curr = clampView(view);
  return clampView({
    zoom: curr.zoom,
    cx: curr.cx - dvx / curr.zoom,
    cy: curr.cy - dvy / curr.zoom,
  });
}

/**
 * 一鍵自動計算「聚焦受測者」的最佳縮放框（裁除多餘天花板／桌面背景）
 */
export function computeSubjectFocusView(joints, trunkPoints) {
  const pts = [];
  if (joints) {
    for (const k of ['shoulder', 'hip', 'ankle', 'footIndex', 'index', 'wrist']) {
      if (joints[k]) pts.push(joints[k]);
    }
  }
  if (trunkPoints) {
    for (const k of ['lowLumbar', 'upperLumbar', 'midBack', 'upperBack']) {
      if (trunkPoints[k]) pts.push(trunkPoints[k]);
    }
  }
  if (pts.length < 3) return createDefaultView();

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const p of pts) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }

  const spanX = Math.max(0.18, maxX - minX);
  const spanY = Math.max(0.18, maxY - minY);
  // 四周保留約 24% 寬裕邊距，方便拖曳邊緣節點
  const paddedW = Math.min(1, spanX * 1.48);
  const paddedH = Math.min(1, spanY * 1.56);
  const targetZoom = Math.max(1.25, Math.min(3.4, Math.min(1 / paddedW, 1 / paddedH)));

  return clampView({
    zoom: targetZoom,
    cx: (minX + maxX) / 2,
    cy: (minY + maxY) / 2,
  });
}

/**
 * 計算繪製縮放後原圖至目標 Canvas 所需的來源裁切矩形 (sx, sy, sw, sh)
 */
export function getSourceCropRect(srcW, srcH, view) {
  const v = clampView(view);
  const halfSpan = 0.5 / v.zoom;
  return {
    sx: (v.cx - halfSpan) * srcW,
    sy: (v.cy - halfSpan) * srcH,
    sw: srcW / v.zoom,
    sh: srcH / v.zoom,
  };
}
