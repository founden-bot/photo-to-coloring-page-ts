/**
 * Pure TypeScript Photo/Character to Printable Coloring Page & Coloring Book PDF Engine
 * (100% browser-side, zero uploads, zero external PDF dependencies).
 *
 * Pipeline:
 *  1. Optional alpha-aware compositing onto pure white (#FFFFFF) + luminance extraction (Rec. 709)
 *  2. Edge-preserving smoothing (separable Gaussian pre-pass scaled by preset)
 *  3. Extended Difference-of-Gaussians (XDoG) fused with Sobel gradient magnitude
 *  4. Isolated 1-2px speckle suppression + optional morphological line thickening (Bold / Medium / Thin)
 *  5. Pure black-ink (#141414) on pure white (#FFFFFF) OR transparent line-art PNG (Procreate/CSP)
 *  6. Exact A4 (210x297 mm) or US Letter (215.9x279.4 mm) single-page or multi-page Coloring Book PDF + ZIP
 */

import { strToU8, zipSync } from "fflate";

export type ColoringStyleId = "kids" | "classic" | "detailed";
export type LineWeightId = "thin" | "medium" | "bold";
export type ColoringPaperSize = "a4" | "letter";
export type ColoringOrientation = "portrait" | "landscape";

export interface ColoringConfig {
  style: ColoringStyleId;
  lineWeight: LineWeightId;
  /** 15..95: higher captures finer internal lines, lower keeps only main outlines. */
  detail: number;
  paper: ColoringPaperSize;
  orientation: ColoringOrientation;
  showBorder: boolean;
  transparentPng: boolean;
  title: string;
}

export const DEFAULT_COLORING_CONFIG: ColoringConfig = {
  style: "classic",
  lineWeight: "medium",
  detail: 55,
  paper: "a4",
  orientation: "portrait",
  showBorder: true,
  transparentPng: false,
  title: "",
};

export interface ColoringPreset {
  id: ColoringStyleId;
  sigma1: number;
  sigma2: number;
  sobelWeight: number;
  thresholdBase: number;
  defaultWeight: LineWeightId;
  defaultDetail: number;
}

export const COLORING_PRESETS: Record<ColoringStyleId, ColoringPreset> = {
  kids: {
    id: "kids",
    sigma1: 1.5,
    sigma2: 3.6,
    sobelWeight: 0.72,
    thresholdBase: 0.24,
    defaultWeight: "bold",
    defaultDetail: 38,
  },
  classic: {
    id: "classic",
    sigma1: 1.0,
    sigma2: 2.3,
    sobelWeight: 0.58,
    thresholdBase: 0.17,
    defaultWeight: "medium",
    defaultDetail: 56,
  },
  detailed: {
    id: "detailed",
    sigma1: 0.75,
    sigma2: 1.7,
    sobelWeight: 0.45,
    thresholdBase: 0.12,
    defaultWeight: "thin",
    defaultDetail: 74,
  },
};

const PT_PER_MM = 72 / 25.4;

function buildGaussianKernel(sigma: number): Float32Array {
  const radius = Math.max(1, Math.min(8, Math.ceil(sigma * 2.5)));
  const size = radius * 2 + 1;
  const kernel = new Float32Array(size);
  const s2 = 2 * sigma * sigma;
  let sum = 0;
  for (let i = -radius; i <= radius; i++) {
    const v = Math.exp(-(i * i) / s2);
    kernel[i + radius] = v;
    sum += v;
  }
  for (let i = 0; i < size; i++) kernel[i] /= sum;
  return kernel;
}

function blurSeparable(src: Float32Array, w: number, h: number, sigma: number): Float32Array {
  const k = buildGaussianKernel(sigma);
  const r = (k.length - 1) >> 1;
  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);

  // Horizontal pass
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let i = -r; i <= r; i++) {
        const sx = x + i < 0 ? 0 : x + i >= w ? w - 1 : x + i;
        acc += src[row + sx] * k[i + r];
      }
      tmp[row + x] = acc;
    }
  }

  // Vertical pass
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let i = -r; i <= r; i++) {
        const sy = y + i < 0 ? 0 : y + i >= h ? h - 1 : y + i;
        acc += tmp[sy * w + x] * k[i + r];
      }
      out[row + x] = acc;
    }
  }
  return out;
}

/**
 * Convert an HTMLCanvasElement into a crisp black-on-white (or transparent) coloring line-art canvas.
 * Handles both opaque photos and transparent character PNGs cleanly (including silhouette contour).
 */
export function renderColoringCanvas(
  source: HTMLCanvasElement,
  config: ColoringConfig,
  maxSide = 1400,
): HTMLCanvasElement {
  const scale = Math.min(1, maxSide / Math.max(source.width, source.height, 1));
  const w = Math.max(32, Math.round(source.width * scale));
  const h = Math.max(32, Math.round(source.height * scale));

  // Draw source onto temp canvas so we can read RGBA directly
  const work = document.createElement("canvas");
  work.width = w;
  work.height = h;
  const wctx = work.getContext("2d");
  if (!wctx) throw new Error("Canvas 2D unavailable");
  wctx.imageSmoothingEnabled = true;
  wctx.imageSmoothingQuality = "high";
  wctx.drawImage(source, 0, 0, w, h);

  const rgba = wctx.getImageData(0, 0, w, h).data;
  const n = w * h;
  const lum = new Float32Array(n);
  const alphaMask = new Float32Array(n);
  let hasTransparency = false;

  for (let i = 0; i < n; i++) {
    const o = i * 4;
    const a = rgba[o + 3] / 255;
    if (a < 0.95) hasTransparency = true;
    alphaMask[i] = a;
    // Composite over white for luminance so transparent areas stay paper-white
    const r = (rgba[o] * a + 255 * (1 - a)) / 255;
    const g = (rgba[o + 1] * a + 255 * (1 - a)) / 255;
    const b = (rgba[o + 2] * a + 255 * (1 - a)) / 255;
    lum[i] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  }

  const preset = COLORING_PRESETS[config.style];
  const g1 = blurSeparable(lum, w, h, preset.sigma1);
  const g2 = blurSeparable(lum, w, h, preset.sigma2);

  // Detail slider (15..95) scales threshold sensitivity smoothly
  const detailNorm = Math.max(0.15, Math.min(0.95, config.detail / 100));
  const threshold = Math.max(0.03, preset.thresholdBase * (1.55 - detailNorm * 1.15));

  // Fuse XDoG (negative difference = dark stroke / crease) + Sobel edge magnitude + alpha silhouette edge
  const edge = new Float32Array(n);
  for (let y = 1; y < h - 1; y++) {
    const ym = (y - 1) * w;
    const y0 = y * w;
    const yp = (y + 1) * w;
    for (let x = 1; x < w - 1; x++) {
      const idx = y0 + x;

      // XDoG dark-edge response: positive when pixel is darker than its wider surround
      const dog = Math.max(0, (g2[idx] - g1[idx]) * 4.2);

      // Sobel gradient on pre-smoothed luminance g1
      const gx =
        -g1[ym + x - 1] + g1[ym + x + 1]
        - 2 * g1[y0 + x - 1] + 2 * g1[y0 + x + 1]
        - g1[yp + x - 1] + g1[yp + x + 1];
      const gy =
        -g1[ym + x - 1] - 2 * g1[ym + x] - g1[ym + x + 1]
        + g1[yp + x - 1] + 2 * g1[yp + x] + g1[yp + x + 1];
      const sobel = Math.sqrt(gx * gx + gy * gy) * 0.35;

      // Strong outer silhouette edge when input is a transparent character PNG
      let sil = 0;
      if (hasTransparency) {
        const aC = alphaMask[idx];
        const aMax = Math.max(alphaMask[y0 + x - 1], alphaMask[y0 + x + 1], alphaMask[ym + x], alphaMask[yp + x]);
        const aMin = Math.min(alphaMask[y0 + x - 1], alphaMask[y0 + x + 1], alphaMask[ym + x], alphaMask[yp + x]);
        sil = (aMax - aMin) * 1.25;
        if (aC < 0.08 && aMax < 0.08) {
          edge[idx] = 0;
          continue;
        }
      }

      const combined = Math.max(dog, sobel * preset.sobelWeight + dog * 0.45, sil);
      // Soft S-curve into crisp printable ink strength [0..1]
      const v = (combined - threshold) / (threshold * 0.65 + 0.04);
      edge[idx] = v <= 0 ? 0 : v >= 1 ? 1 : v * v * (3 - 2 * v);
    }
  }

  // Suppress isolated 1-2px noise speckles (keep pixels with >=2 strong neighbors)
  const cleaned = new Float32Array(n);
  for (let y = 1; y < h - 1; y++) {
    const ym = (y - 1) * w;
    const y0 = y * w;
    const yp = (y + 1) * w;
    for (let x = 1; x < w - 1; x++) {
      const idx = y0 + x;
      const c = edge[idx];
      if (c < 0.12) continue;
      let strongNeighbors = 0;
      if (edge[ym + x - 1] > 0.35) strongNeighbors++;
      if (edge[ym + x] > 0.35) strongNeighbors++;
      if (edge[ym + x + 1] > 0.35) strongNeighbors++;
      if (edge[y0 + x - 1] > 0.35) strongNeighbors++;
      if (edge[y0 + x + 1] > 0.35) strongNeighbors++;
      if (edge[yp + x - 1] > 0.35) strongNeighbors++;
      if (edge[yp + x] > 0.35) strongNeighbors++;
      if (edge[yp + x + 1] > 0.35) strongNeighbors++;
      cleaned[idx] = strongNeighbors >= 2 ? c : c * 0.15;
    }
  }

  // Optional morphological dilation for Medium / Bold line weights (resolution-aware)
  const scaleFactor = Math.max(1, Math.round(Math.max(w, h) / 700));
  const dilateRadius =
    config.lineWeight === "bold"
      ? Math.min(3, scaleFactor + 1)
      : config.lineWeight === "medium"
        ? Math.min(2, scaleFactor)
        : 0;

  let finalInk = cleaned;
  if (dilateRadius > 0) {
    const dilated = new Float32Array(n);
    const r2 = dilateRadius * dilateRadius + 0.35;
    for (let y = dilateRadius; y < h - dilateRadius; y++) {
      const y0 = y * w;
      for (let x = dilateRadius; x < w - dilateRadius; x++) {
        let best = cleaned[y0 + x];
        if (best < 0.99) {
          for (let dy = -dilateRadius; dy <= dilateRadius; dy++) {
            const yr = (y + dy) * w;
            for (let dx = -dilateRadius; dx <= dilateRadius; dx++) {
              if (dx * dx + dy * dy > r2) continue;
              const v = cleaned[yr + x + dx];
              if (v > best) best = v;
            }
          }
        }
        dilated[y0 + x] = best;
      }
    }
    finalInk = dilated;
  }

  const out = document.createElement("canvas");
  out.width = w;
  out.height = h;
  const octx = out.getContext("2d");
  if (!octx) throw new Error("Canvas 2D unavailable");
  const outImg = octx.createImageData(w, h);
  const od = outImg.data;

  for (let i = 0; i < n; i++) {
    const ink = finalInk[i];
    const o = i * 4;
    if (config.transparentPng) {
      od[o] = 18;
      od[o + 1] = 18;
      od[o + 2] = 20;
      od[o + 3] = Math.round(ink * 255);
    } else {
      const shade = Math.round(255 - ink * 237);
      od[o] = shade;
      od[o + 1] = shade;
      od[o + 2] = shade;
      od[o + 3] = 255;
    }
  }
  octx.putImageData(outImg, 0, 0);
  return out;
}

export function getPaperDimensionsMm(paper: ColoringPaperSize, orientation: ColoringOrientation): { widthMm: number; heightMm: number } {
  const baseW = paper === "a4" ? 210 : 215.9;
  const baseH = paper === "a4" ? 297 : 279.4;
  return orientation === "portrait"
    ? { widthMm: baseW, heightMm: baseH }
    : { widthMm: baseH, heightMm: baseW };
}

/** Compose one full print-ready A4/US Letter coloring sheet canvas (pure white paper, optional frame & title). */
export function renderColoringSheetCanvas(
  lineArtCanvas: HTMLCanvasElement,
  config: ColoringConfig,
  opts?: { pageTitle?: string; pageIndex?: number; totalPages?: number; dpi?: number },
): HTMLCanvasElement {
  const { widthMm, heightMm } = getPaperDimensionsMm(config.paper, config.orientation);
  const dpi = opts?.dpi ?? 150;
  const pxPerMm = dpi / 25.4;
  const w = Math.round(widthMm * pxPerMm);
  const h = Math.round(heightMm * pxPerMm);

  const sheet = document.createElement("canvas");
  sheet.width = w;
  sheet.height = h;
  const ctx = sheet.getContext("2d");
  if (!ctx) throw new Error("Canvas 2D unavailable");

  // Crisp pure white paper
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, w, h);

  const marginPx = Math.round(14 * pxPerMm);
  const titleText = (opts?.pageTitle ?? config.title ?? "").trim();
  const topHeaderPx = titleText ? Math.round(14 * pxPerMm) : 0;
  const footerPx = opts?.totalPages && opts.totalPages > 1 ? Math.round(8 * pxPerMm) : 0;

  // Clean outer coloring book border
  if (config.showBorder) {
    const bx = marginPx;
    const by = marginPx;
    const bw = w - marginPx * 2;
    const bh = h - marginPx * 2;
    const radius = Math.round(4 * pxPerMm);

    ctx.strokeStyle = "#18181b";
    ctx.lineWidth = Math.max(2, Math.round(0.65 * pxPerMm));
    ctx.beginPath();
    ctx.roundRect(bx, by, bw, bh, radius);
    ctx.stroke();

    const inset = Math.round(1.8 * pxPerMm);
    ctx.lineWidth = Math.max(1, Math.round(0.28 * pxPerMm));
    ctx.beginPath();
    ctx.roundRect(bx + inset, by + inset, bw - inset * 2, bh - inset * 2, Math.max(2, radius - inset));
    ctx.stroke();
  }

  // Optional title banner at top of sheet
  if (titleText) {
    ctx.fillStyle = "#18181b";
    ctx.font = `700 ${Math.round(7.5 * pxPerMm)}px system-ui, -apple-system, BlinkMacSystemFont, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(titleText.slice(0, 48), w / 2, marginPx + topHeaderPx * 0.65);
  }

  // Fit line-art cleanly inside inner printable box
  const padPx = Math.round(7 * pxPerMm);
  const boxX = marginPx + padPx;
  const boxY = marginPx + topHeaderPx + padPx;
  const boxW = Math.max(32, w - (marginPx + padPx) * 2);
  const boxH = Math.max(32, h - marginPx * 2 - topHeaderPx - footerPx - padPx * 2);

  const aspect = lineArtCanvas.width / Math.max(1, lineArtCanvas.height);
  let drawW = boxW;
  let drawH = boxW / aspect;
  if (drawH > boxH) {
    drawH = boxH;
    drawW = boxH * aspect;
  }
  const drawX = boxX + (boxW - drawW) / 2;
  const drawY = boxY + (boxH - drawH) / 2;

  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(lineArtCanvas, drawX, drawY, drawW, drawH);

  // Page number for multi-page coloring books
  if (opts?.pageIndex && opts?.totalPages && opts.totalPages > 1) {
    ctx.fillStyle = "#52525b";
    ctx.font = `500 ${Math.round(3.6 * pxPerMm)}px system-ui, -apple-system, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(`${opts.pageIndex} / ${opts.totalPages}`, w / 2, h - marginPx - footerPx * 0.45);
  }

  return sheet;
}

async function canvasToBytes(canvas: HTMLCanvasElement, mime: "image/png" | "image/jpeg", quality = 0.92): Promise<Uint8Array> {
  const blob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error("Canvas encoding failed"))), mime, quality);
  });
  return new Uint8Array(await blob.arrayBuffer());
}

export interface ColoringBookItem {
  name: string;
  canvas: HTMLCanvasElement;
  subtitle?: string;
}

/**
 * Generate a print-ready 1-page or multi-page A4 / US Letter Coloring Book PDF (zero external PDF libs).
 * Uses 220 DPI crisp JPEG-encoded white-paper sheets embedded at exact physical mm dimensions.
 */
export async function generateColoringPdf(
  items: ColoringBookItem[],
  config: ColoringConfig,
): Promise<Uint8Array> {
  if (items.length === 0) throw new Error("At least one coloring page is required");
  const { widthMm, heightMm } = getPaperDimensionsMm(config.paper, config.orientation);
  const paperConfig: ColoringConfig = { ...config, transparentPng: false };

  const pages: { jpg: Uint8Array; wPx: number; hPx: number }[] = [];
  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    const lineCanvas = renderColoringCanvas(it.canvas, paperConfig, 1650);
    const title = config.title.trim()
      ? (items.length > 1 && it.subtitle ? `${config.title.trim()} (${it.subtitle})` : config.title.trim())
      : (items.length > 1 && it.subtitle ? it.subtitle : "");
    const sheet = renderColoringSheetCanvas(lineCanvas, paperConfig, {
      pageTitle: title,
      pageIndex: i + 1,
      totalPages: items.length,
      dpi: 200,
    });
    const jpg = await canvasToBytes(sheet, "image/jpeg", 0.92);
    pages.push({ jpg, wPx: sheet.width, hPx: sheet.height });
  }

  const chunks: (Uint8Array | string)[] = [];
  const offsets: number[] = [0];
  let bytePos = 0;
  const pushStr = (s: string) => {
    chunks.push(s);
    bytePos += s.length;
  };
  const pushBin = (b: Uint8Array) => {
    chunks.push(b);
    bytePos += b.length;
  };

  pushStr("%PDF-1.4\n%\xFF\xFF\xFF\xFF\n");
  const startObj = (id: number) => {
    offsets[id] = bytePos;
    pushStr(`${id} 0 obj\n`);
  };
  const endObj = () => pushStr("endobj\n");

  const pageCount = pages.length;
  const firstImgId = 3;
  const firstPageId = firstImgId + pageCount;
  const pageIds = Array.from({ length: pageCount }, (_, i) => firstPageId + i * 2);

  startObj(1);
  pushStr("<< /Type /Catalog /Pages 2 0 R >>\n");
  endObj();

  startObj(2);
  pushStr(`<< /Type /Pages /Count ${pageCount} /Kids [${pageIds.map((id) => `${id} 0 R`).join(" ")}] >>\n`);
  endObj();

  for (let i = 0; i < pageCount; i++) {
    const pg = pages[i];
    startObj(firstImgId + i);
    pushStr(
      `<< /Type /XObject /Subtype /Image /Width ${pg.wPx} /Height ${pg.hPx} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${pg.jpg.length} >>\nstream\n`,
    );
    pushBin(pg.jpg);
    pushStr("\nendstream\n");
    endObj();
  }

  const wPt = (widthMm * PT_PER_MM).toFixed(2);
  const hPt = (heightMm * PT_PER_MM).toFixed(2);

  for (let i = 0; i < pageCount; i++) {
    const pageId = pageIds[i];
    const contentId = pageId + 1;
    const imgId = firstImgId + i;
    const stream = `q ${wPt} 0 0 ${hPt} 0 0 cm /Im${i} Do Q\n`;

    startObj(pageId);
    pushStr(
      `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${wPt} ${hPt}] /Resources << /XObject << /Im${i} ${imgId} 0 R >> >> /Contents ${contentId} 0 R >>\n`,
    );
    endObj();

    startObj(contentId);
    pushStr(`<< /Length ${stream.length} >>\nstream\n${stream}endstream\n`);
    endObj();
  }

  const xrefPos = bytePos;
  const totalObjs = firstPageId + pageCount * 2;
  pushStr(`xref\n0 ${totalObjs}\n0000000000 65535 f \n`);
  for (let i = 1; i < totalObjs; i++) {
    pushStr(`${String(offsets[i] ?? 0).padStart(10, "0")} 00000 n \n`);
  }
  pushStr(`trailer\n<< /Size ${totalObjs} /Root 1 0 R >>\nstartxref\n${xrefPos}\n%%EOF\n`);

  const out = new Uint8Array(bytePos);
  let cursor = 0;
  for (const ch of chunks) {
    if (typeof ch === "string") {
      for (let i = 0; i < ch.length; i++) out[cursor++] = ch.charCodeAt(i);
    } else {
      out.set(ch, cursor);
      cursor += ch.length;
    }
  }
  return out;
}

/** Export a single high-res PNG (pure white paper or transparent line art for Procreate/Clip Studio). */
export async function buildColoringPng(source: HTMLCanvasElement, config: ColoringConfig): Promise<Uint8Array> {
  const line = renderColoringCanvas(source, config, 1800);
  return canvasToBytes(line, "image/png");
}

/** Package full printable Coloring Book PDF + 300 DPI white PNGs + transparent line-art PNGs into one ZIP. */
export async function buildColoringZip(
  items: ColoringBookItem[],
  config: ColoringConfig,
  stem = "coloring-book",
): Promise<{ bytes: Uint8Array; fileCount: number }> {
  const safe = (stem.toLowerCase().replace(/[^a-z0-9-_]+/g, "-").replace(/^-|-$/g, "") || "coloring-book").slice(0, 36);
  const files: Record<string, [Uint8Array, { level: 0 }]> = {};

  const pdfBytes = await generateColoringPdf(items, config);
  files[`01-${safe}-${config.paper}-${items.length}pages.pdf`] = [pdfBytes, { level: 0 }];

  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    const num = String(i + 1).padStart(2, "0");
    const slug = (it.name.toLowerCase().replace(/[^a-z0-9-_]+/g, "-").replace(/^-|-$/g, "") || `page-${num}`).slice(0, 28);
    const whiteCanvas = renderColoringCanvas(it.canvas, { ...config, transparentPng: false }, 1650);
    const transCanvas = renderColoringCanvas(it.canvas, { ...config, transparentPng: true }, 1650);
    const [whitePng, transPng] = await Promise.all([
      canvasToBytes(whiteCanvas, "image/png"),
      canvasToBytes(transCanvas, "image/png"),
    ]);
    files[`png-white/${num}-${slug}.png`] = [whitePng, { level: 0 }];
    files[`png-transparent-lineart/${num}-${slug}-lineart.png`] = [transPng, { level: 0 }];
  }

  const readme = [
    `Almighty Printable Coloring Book Pack (${safe})`,
    `================================================`,
    `Pages: ${items.length}`,
    `Paper size: ${config.paper.toUpperCase()} (${config.orientation})`,
    `Line style: ${config.style} (${config.lineWeight} weight, detail ${config.detail}/100)`,
    ``,
    `CONTENTS:`,
    `  01-${safe}-${config.paper}-${items.length}pages.pdf  - Print-ready ${config.paper.toUpperCase()} PDF (print at 100% Fit or Actual Size on 100-160 gsm paper).`,
    `  png-white/                  - High-resolution black-on-white coloring pages for printing or KDP layout.`,
    `  png-transparent-lineart/    - Transparent black line art for digital coloring in Procreate, Clip Studio Paint, or ibisPaint.`,
  ].join("\n");

  const zipInput: Record<string, Uint8Array | [Uint8Array, { level: 0 }]> = {
    ...files,
    "README.txt": strToU8(readme),
  };
  return {
    bytes: zipSync(zipInput),
    fileCount: Object.keys(zipInput).length,
  };
}
