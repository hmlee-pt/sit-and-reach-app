/**
 * 坐姿體前屈（Long-Sitting Toe-Touch Test / Kendall Paravertebral Muscles Assessment）
 * Type A ~ H 臨床分類資料與乾淨向量 SVG 示意圖
 */

export const TYPE_ORDER = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'];

export const TYPES_DATA = {
  A: {
    code: 'A',
    nameZh: '正常型（肌群長度均衡）',
    nameEn: 'Normal Length',
    shortTag: '正常柔軟度',
    severity: 'normal',
    accentColor: '#22c55e',
    summaryZh: '豎脊肌與大腿後側肌群長度正常，全脊椎呈均勻平滑圓弧，骨盆自然前傾且足部可正常背屈。',
    summaryEn: 'Normal length of erector spinae muscles and posterior thigh muscles.',
    muscles: {
      hamstrings: { status: 'normal', label: '正常' },
      lowBack: { status: 'normal', label: '正常' },
      upperBack: { status: 'normal', label: '正常' },
      calves: { status: 'normal', label: '正常' },
    },
    keyCues: [
      '背部由薦骨至上背呈現均勻、連續的 C 形圓弧',
      '骨盆適度前傾，手指可順利碰觸或超過腳尖',
      '踝關節可維持約 90° 足背屈，膝關節保持伸直',
    ],
    clinicalAdvice: '肌群長度均衡，維持規律核心穩定與日常動態伸展即可。',
    svg: buildTypeSvg('A'),
  },
  B: {
    code: 'B',
    nameZh: '小腿後側肌群緊繃型',
    nameEn: 'Tight Gastrocnemius & Soleus',
    shortTag: '小腿／足底屈肌緊繃',
    severity: 'mild',
    accentColor: '#38bdf8',
    summaryZh: '腓腸肌與比目魚肌緊繃；無法順利將腳掌勾回（足背屈受限），顯示足底屈肌群過緊，背部與腿後肌則大致正常。',
    summaryEn: 'Tight gastrocnemius and soleus; inability to dorsiflex the feet indicates tightness of the plantar-flexor group.',
    muscles: {
      hamstrings: { status: 'normal', label: '正常' },
      lowBack: { status: 'normal', label: '正常' },
      upperBack: { status: 'normal', label: '正常' },
      calves: { status: 'tight', label: '緊繃' },
    },
    keyCues: [
      '脊椎圓弧與骨盆前傾度接近 Type A（正常）',
      '關鍵特徵：踝關節呈蹠屈（腳尖向前垂、無法勾回 90°）',
      '手部可接近腳尖，但腳部姿勢明顯受小腿張力牽制',
    ],
    clinicalAdvice: '優先針對腓腸肌（直膝推牆伸展）與比目魚肌（屈膝階梯伸展）進行放鬆與伸展。',
    svg: buildTypeSvg('B'),
  },
  C: {
    code: 'C',
    nameZh: '腿後肌緊繃型（骨盆後傾）',
    nameEn: 'Tight Hamstring Muscles',
    shortTag: '腿後肌緊繃',
    severity: 'moderate',
    accentColor: '#f59e0b',
    summaryZh: '大腿後側肌群（腿後肌）緊繃，在前屈時將骨盆向後拉扯造成骨盆後傾（Posterior Pelvic Tilt），限制軀幹向前折疊。',
    summaryEn: 'Tight hamstring muscles, which cause the pelvis to tilt posteriorly.',
    muscles: {
      hamstrings: { status: 'tight', label: '緊繃' },
      lowBack: { status: 'normal', label: '正常' },
      upperBack: { status: 'normal', label: '正常' },
      calves: { status: 'normal', label: '正常' },
    },
    keyCues: [
      '骨盆明顯向後傾倒（薦骨角度向後），下背隨之向後圓拱',
      '指尖距離腳尖仍有一段距離',
      '踝關節可維持正常背屈（約 90°）',
    ],
    clinicalAdvice: '建議採仰躺直膝抬腿伸展（SLR Stretch）或坐姿單腳骨盆中立前傾伸展，避免以過度拱腰硬拉。',
    svg: buildTypeSvg('C'),
  },
  D: {
    code: 'D',
    nameZh: '下背豎脊肌緊繃型',
    nameEn: 'Tight Low Back Erector Spinae',
    shortTag: '下背豎脊肌緊繃',
    severity: 'moderate',
    accentColor: '#fb7185',
    summaryZh: '下背豎脊肌群緊繃，前彎時腰椎段維持平直、幾乎無法彎曲，使整體軀幹停留在較直立位置。',
    summaryEn: 'Tight low back erector spinae muscles.',
    muscles: {
      hamstrings: { status: 'normal', label: '正常' },
      lowBack: { status: 'tight', label: '緊繃' },
      upperBack: { status: 'normal', label: '正常' },
      calves: { status: 'normal', label: '正常' },
    },
    keyCues: [
      '下背（腰椎段）明顯平直僵硬、接近垂直',
      '骨盆大致中立直立，軀幹整體高度偏高、手離腳尖甚遠',
      '踝關節背屈正常',
    ],
    clinicalAdvice: '建議進行嬰兒式（Child’s Pose）、雙膝抱胸（Knee-to-Chest）與貓牛式腰椎節段活動度訓練。',
    svg: buildTypeSvg('D'),
  },
  E: {
    code: 'E',
    nameZh: '腿後肌緊繃＋下背微緊＋上背過度拉長型',
    nameEn: 'Tight Hamstrings, Slightly Tight Low Back & Overstretched Upper Back',
    shortTag: '腿後緊＋上背代償',
    severity: 'high',
    accentColor: '#f97316',
    summaryZh: '腿後肌緊繃合併下背微緊繃，病患為試圖向前觸碰而過度拱起上背（胸椎代償性過度拉長）。',
    summaryEn: 'Tight hamstrings; slightly tight low back muscles and overstretched upper back muscles.',
    muscles: {
      hamstrings: { status: 'tight', label: '緊繃' },
      lowBack: { status: 'mild_tight', label: '微緊繃' },
      upperBack: { status: 'stretched', label: '過度拉長' },
      calves: { status: 'normal', label: '正常' },
    },
    keyCues: [
      '骨盆受腿後肌限制而略微後傾，下背段相對平直',
      '上背（胸椎）呈現急劇向前的圓背折彎（代償）',
      '儘管上背極力前伸，指尖仍無法觸及腳尖',
    ],
    clinicalAdvice: '應放鬆腿後肌與下背，並「避免」再過度拉伸上背，反而建議強化中下斜方肌與胸椎伸展控制。',
    svg: buildTypeSvg('E'),
  },
  F: {
    code: 'F',
    nameZh: '下背微縮短＋上背與腿後肌拉長型',
    nameEn: 'Slightly Shortened Low Back, Stretched Upper Back & Hamstrings',
    shortTag: '假性達標（上背代償）',
    severity: 'moderate',
    accentColor: '#a855f7',
    summaryZh: '下背肌群略為縮短平直，但因腿後肌略為柔軟且上背過度圓拱拉長，指尖仍能觸及腳尖（臨床常見假性正常）。',
    summaryEn: 'Slightly shortened lower back muscles, stretched upper back muscles and slightly stretched hamstrings.',
    muscles: {
      hamstrings: { status: 'stretched', label: '略拉長' },
      lowBack: { status: 'mild_tight', label: '微縮短' },
      upperBack: { status: 'stretched', label: '過度拉長' },
      calves: { status: 'normal', label: '正常' },
    },
    keyCues: [
      '指尖可碰到腳尖（容易被誤判為正常 Type A）',
      '仔細觀察可見下背偏平直，曲度高度集中於上背大幅圓拱',
      '骨盆前傾角度良好（腿後肌柔軟）',
    ],
    clinicalAdvice: '無須再過度拉長腿後肌與上背；重點在於改善腰椎局部屈曲活動度並強化上背伸肌姿勢控制。',
    svg: buildTypeSvg('F'),
  },
  G: {
    code: 'G',
    nameZh: '下背、腿後肌與小腿全面緊繃型',
    nameEn: 'Tight Low Back, Hamstrings & Gastrocnemius/Soleus',
    shortTag: '三區全面緊繃',
    severity: 'high',
    accentColor: '#ef4444',
    summaryZh: '後側動力鏈全面緊繃：同時出現下背僵直、腿後肌緊繃（骨盆後傾）與小腿後側緊繃（無法足背屈）。',
    summaryEn: 'Tight low back, hamstrings and gastrocnemius/soleus.',
    muscles: {
      hamstrings: { status: 'tight', label: '緊繃' },
      lowBack: { status: 'tight', label: '緊繃' },
      upperBack: { status: 'normal', label: '正常' },
      calves: { status: 'tight', label: '緊繃' },
    },
    keyCues: [
      '骨盆明顯後傾且下背平直，軀幹幾乎停留在直立狀態',
      '雙手遠離腳尖',
      '踝關節明顯蹠屈，無法將腳掌勾回 90°',
    ],
    clinicalAdvice: '建議分區漸進放鬆：先鬆解小腿（腓腸肌／比目魚肌）與腿後肌，再溫和恢復腰椎屈曲活動度。',
    svg: buildTypeSvg('G'),
  },
  H: {
    code: 'H',
    nameZh: '下背極度緊繃（前彎仍維持腰椎前凸）',
    nameEn: 'Very Tight Low Back with Maintained Lordosis',
    shortTag: '腰椎維持前凸凹陷',
    severity: 'high',
    accentColor: '#ec4899',
    summaryZh: '下背豎脊肌極度緊繃，即使軀幹大幅由髖關節向前折疊，腰椎仍維持向內凹陷的前凸曲線（Lordosis）。',
    summaryEn: 'Very tight low back muscles, with lordosis maintained even in flexion.',
    muscles: {
      hamstrings: { status: 'normal', label: '正常／柔軟' },
      lowBack: { status: 'very_tight', label: '極度緊繃（前凸）' },
      upperBack: { status: 'normal', label: '平直前傾' },
      calves: { status: 'normal', label: '正常' },
    },
    keyCues: [
      '骨盆與髖關節可大幅前傾折疊，手指甚至可接近或碰觸腳尖',
      '關鍵特徵：下背部呈現明顯「向內凹陷（Lordosis）」而非平直或圓弧',
      '整體背部宛如從髖關節直板折疊向前',
    ],
    clinicalAdvice: '強烈建議加強骨盆後傾控制、腹橫肌與臀大肌啟動，並溫和伸展下背豎脊肌與髂腰肌。',
    svg: buildTypeSvg('H'),
  },
};

/**
 * 依據 Type A–H 繪製乾淨、高辨識度、無版權疑慮的臨床向量 SVG 示意圖
 * 統一採右側面向（腰臀在左、腳尖在右）
 */
function buildTypeSvg(code) {
  // 各型核心幾何控制點（座標系 0..220 x 0..115，地板 y=98）
  const specs = {
    A: {
      backPath: 'M 42 96 C 32 70, 44 40, 82 38',
      chestPath: 'M 82 38 L 94 52 C 74 56, 62 72, 68 84 L 182 88',
      armPath: 'M 84 44 L 182 76',
      head: { cx: 102, cy: 48 },
      footPath: 'M 182 88 L 190 96 L 194 74',
      highlights: [],
      arrows: [],
      accentCurve: 'M 38 92 C 30 68, 44 40, 80 38',
    },
    B: {
      backPath: 'M 42 96 C 32 70, 44 40, 82 38',
      chestPath: 'M 82 38 L 94 52 C 74 56, 62 72, 68 84 L 180 88',
      armPath: 'M 84 44 L 172 78',
      head: { cx: 102, cy: 48 },
      footPath: 'M 180 88 L 190 96 L 208 82', // 蹠屈（腳尖往前倒）
      highlights: [{ cx: 148, cy: 94, rx: 20, ry: 4.5, rot: 0, label: 'calf' }],
      arrows: [],
      accentCurve: null,
    },
    C: {
      backPath: 'M 46 96 C 24 80, 32 46, 70 36',
      chestPath: 'M 70 36 L 84 52 C 68 60, 62 76, 70 86 L 182 88',
      armPath: 'M 74 44 L 154 74',
      head: { cx: 92, cy: 44 },
      footPath: 'M 182 88 L 190 96 L 193 74',
      highlights: [{ cx: 96, cy: 94, rx: 22, ry: 4.8, rot: 0, label: 'hamstring' }],
      arrows: [],
      accentCurve: null,
    },
    D: {
      backPath: 'M 46 96 L 44 58 C 44 42, 54 32, 66 28',
      chestPath: 'M 66 28 L 76 46 L 70 84 L 182 88',
      armPath: 'M 64 42 L 138 74',
      head: { cx: 82, cy: 26 },
      footPath: 'M 182 88 L 190 96 L 193 74',
      highlights: [{ cx: 45, cy: 74, rx: 4.5, ry: 15, rot: -2, label: 'lowback' }],
      arrows: [],
      accentCurve: null,
    },
    E: {
      backPath: 'M 48 96 L 40 62 C 38 38, 60 32, 82 40',
      chestPath: 'M 82 40 L 92 54 C 74 56, 66 72, 70 86 L 182 88',
      armPath: 'M 80 46 L 156 76',
      head: { cx: 100, cy: 48 },
      footPath: 'M 182 88 L 190 96 L 193 74',
      highlights: [
        { cx: 43, cy: 76, rx: 4, ry: 13, rot: -10, label: 'lowback' },
        { cx: 96, cy: 94, rx: 21, ry: 4.5, rot: 0, label: 'hamstring' },
      ],
      arrows: ['M 36 42 Q 52 24 78 30'],
      accentCurve: null,
    },
    F: {
      backPath: 'M 42 96 L 44 62 C 44 38, 66 32, 92 42',
      chestPath: 'M 92 42 L 100 56 C 78 58, 66 74, 70 86 L 182 88',
      armPath: 'M 88 46 L 184 78',
      head: { cx: 108, cy: 52 },
      footPath: 'M 182 88 L 190 96 L 193 74',
      highlights: [{ cx: 43, cy: 76, rx: 4, ry: 13, rot: 2, label: 'lowback' }],
      arrows: ['M 44 40 Q 64 22 92 32', 'M 56 105 Q 84 109 112 103'],
      accentCurve: null,
    },
    G: {
      backPath: 'M 48 96 L 38 60 C 36 44, 46 34, 58 30',
      chestPath: 'M 58 30 L 70 48 L 68 86 L 180 88',
      armPath: 'M 58 44 L 132 72',
      head: { cx: 74, cy: 26 },
      footPath: 'M 180 88 L 190 96 L 208 82', // 蹠屈
      highlights: [
        { cx: 42, cy: 76, rx: 4.2, ry: 14, rot: -14, label: 'lowback' },
        { cx: 94, cy: 94, rx: 20, ry: 4.5, rot: 0, label: 'hamstring' },
        { cx: 148, cy: 94, rx: 20, ry: 4.5, rot: 0, label: 'calf' },
      ],
      arrows: [],
      accentCurve: null,
    },
    H: {
      // 關鍵：腰椎維持向內凹陷（Lordosis）
      backPath: 'M 42 96 Q 62 76, 68 58 L 84 36',
      chestPath: 'M 84 36 L 96 50 L 76 82 L 182 88',
      armPath: 'M 84 44 L 178 78',
      head: { cx: 102, cy: 38 },
      footPath: 'M 182 88 L 190 96 L 193 74',
      highlights: [{ cx: 58, cy: 74, rx: 4.5, ry: 14, rot: 28, label: 'lordosis' }],
      arrows: [],
      accentCurve: null,
    },
  };

  const s = specs[code];
  const color = code === 'A' ? '#22c55e' : '#f43f5e';

  const highlightMarkup = s.highlights
    .map(
      (h) =>
        `<ellipse cx="${h.cx}" cy="${h.cy}" rx="${h.rx}" ry="${h.ry}" transform="rotate(${h.rot} ${h.cx} ${h.cy})" fill="rgba(244,63,94,0.22)" stroke="#fb7185" stroke-width="1.6"/>`
    )
    .join('');

  const arrowMarkup = s.arrows
    .map(
      (d) =>
        `<path d="${d}" fill="none" stroke="#38bdf8" stroke-width="1.8" stroke-dasharray="3 2" marker-end="url(#arrow-${code})"/>`
    )
    .join('');

  const accentCurveMarkup = s.accentCurve
    ? `<path d="${s.accentCurve}" fill="none" stroke="${color}" stroke-width="2.6" stroke-linecap="round" opacity="0.85"/>`
    : '';

  return `<svg viewBox="0 0 220 115" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Type ${code} 姿勢示意圖">
  <defs>
    <marker id="arrow-${code}" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8"/>
    </marker>
  </defs>
  <line x1="14" y1="98" x2="210" y2="98" stroke="#475569" stroke-width="1.5" stroke-linecap="round"/>
  <path d="${s.backPath}" fill="none" stroke="#e2e8f0" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
  ${accentCurveMarkup}
  <path d="${s.chestPath}" fill="none" stroke="#94a3b8" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="${s.armPath}" fill="none" stroke="#cbd5e1" stroke-width="3" stroke-linecap="round"/>
  <path d="${s.footPath}" fill="none" stroke="${code === 'B' || code === 'G' ? '#fb7185' : '#e2e8f0'}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="${s.head.cx}" cy="${s.head.cy}" r="9.5" fill="none" stroke="#e2e8f0" stroke-width="2.6"/>
  ${highlightMarkup}
  ${arrowMarkup}
</svg>`;
}
