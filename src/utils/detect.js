import * as ort from 'onnxruntime-web';

const classNames = [
  'fresh_apple',
  'fresh_banana',
  'fresh_orange',
  'rotten_apple',
  'rotten_banana',
  'rotten_orange'
];

const colors = [
  '#10b981', // fresh_apple (green)
  '#f59e0b', // fresh_banana (yellow)
  '#f97316', // fresh_orange (orange)
  '#ef4444', // rotten_apple (red)
  '#991b1b', // rotten_banana (dark red)
  '#c2410c'  // rotten_orange (dark orange)
];

const friendlyNames = {
  fresh_apple: 'Pomme fraîche 🍎',
  fresh_banana: 'Banane fraîche 🍌',
  fresh_orange: 'Orange fraîche 🍊',
  rotten_apple: 'Pomme pourrie 🍎',
  rotten_banana: 'Banane pourrie 🍌',
  rotten_orange: 'Orange pourrie 🍊'
};

let session = null;
let isRunning = false; // Lock to prevent concurrent inference

export const loadModel = async () => {
  if (session) return true;
  try {
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/';
    session = await ort.InferenceSession.create('/best.onnx', {
      executionProviders: ['wasm'],
    });
    console.log('Model loaded successfully');
    console.log('Input names:', session.inputNames);
    console.log('Output names:', session.outputNames);
    return true;
  } catch (e) {
    console.error('Failed to load model', e);
    return false;
  }
};

/**
 * Run detection on an image or video element.
 * @param {HTMLImageElement|HTMLVideoElement} imageElement - source
 * @param {HTMLCanvasElement} canvasElement - canvas for drawing boxes
 * @param {number} confidenceThreshold - minimum confidence (default 0.25 for better recall)
 * @param {number} iouThreshold - IoU threshold for NMS
 * @returns {Array} detected boxes
 */
export const detectImage = async (imageElement, canvasElement, confidenceThreshold = 0.25, iouThreshold = 0.45) => {
  // Prevent concurrent inference (important for camera mode)
  if (isRunning) return [];
  isRunning = true;

  try {
    if (!session) {
      const loaded = await loadModel();
      if (!loaded) return [];
    }

    const [modelWidth, modelHeight] = [640, 640];
    const { tensor, padX, padY, ratio } = preprocess(imageElement, modelWidth, modelHeight);

    const feeds = { [session.inputNames[0]]: tensor };
    const results = await session.run(feeds);
    const output = results[session.outputNames[0]].data;

    // Determine the shape — YOLOv8 outputs [1, 4+num_classes, num_anchors]
    const outputShape = results[session.outputNames[0]].dims;
    console.log('Output shape:', outputShape);

    const numClasses = classNames.length;
    const boxes = processOutput(output, outputShape, confidenceThreshold, numClasses);
    const nmsBoxes = nonMaxSuppression(boxes, iouThreshold);

    drawBoxes(canvasElement, imageElement, nmsBoxes, padX, padY, ratio);
    return nmsBoxes;
  } catch (err) {
    console.error('Detection error:', err);
    return [];
  } finally {
    isRunning = false;
  }
};

/**
 * Preprocess: letterbox resize to modelWidth x modelHeight with padding.
 */
const preprocess = (source, width, height) => {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');

  const srcWidth = source.videoWidth || source.naturalWidth || source.width;
  const srcHeight = source.videoHeight || source.naturalHeight || source.height;

  // Letterbox: scale to fit within model input, add gray padding
  const ratio = Math.min(width / srcWidth, height / srcHeight);
  const newWidth = Math.round(srcWidth * ratio);
  const newHeight = Math.round(srcHeight * ratio);
  const padX = (width - newWidth) / 2;
  const padY = (height - newHeight) / 2;

  // Fill with gray (114/255 is the standard YOLO letterbox fill)
  ctx.fillStyle = 'rgb(114, 114, 114)';
  ctx.fillRect(0, 0, width, height);
  ctx.drawImage(source, padX, padY, newWidth, newHeight);

  const imageData = ctx.getImageData(0, 0, width, height).data;
  const float32Data = new Float32Array(3 * width * height);

  // CHW format, normalized to [0, 1]
  for (let i = 0; i < width * height; i++) {
    float32Data[i] = imageData[i * 4] / 255.0;                     // R
    float32Data[i + width * height] = imageData[i * 4 + 1] / 255.0; // G
    float32Data[i + 2 * width * height] = imageData[i * 4 + 2] / 255.0; // B
  }

  const tensor = new ort.Tensor('float32', float32Data, [1, 3, height, width]);

  return { tensor, padX, padY, ratio };
};

/**
 * Process YOLOv8 output tensor.
 * YOLOv8 output shape: [1, 4+num_classes, num_anchors] (e.g. [1, 10, 8400])
 * Data layout (flattened): dimension 1 varies slowest, dimension 2 varies fastest,
 * so index [0, dim, anchor] = dim * numAnchors + anchor
 */
const processOutput = (output, outputShape, confThreshold, numClasses) => {
  const boxes = [];

  // Handle both [1, dim, anchors] and [dim, anchors] shapes
  let numAnchors;
  if (outputShape.length === 3) {
    numAnchors = outputShape[2]; // [1, 10, 8400] → 8400
  } else if (outputShape.length === 2) {
    numAnchors = outputShape[1];
  } else {
    // Fallback: assume standard shape
    const dimensions = numClasses + 4;
    numAnchors = output.length / dimensions;
  }

  for (let i = 0; i < numAnchors; i++) {
    let maxClassScore = 0;
    let classId = -1;

    // YOLOv8: no objectness score. Class scores are at indices [4..4+numClasses-1]
    for (let c = 0; c < numClasses; c++) {
      const scoreVal = output[(4 + c) * numAnchors + i];
      if (scoreVal > maxClassScore) {
        maxClassScore = scoreVal;
        classId = c;
      }
    }

    if (maxClassScore >= confThreshold) {
      // YOLOv8 outputs cx, cy, w, h in model input coordinates
      const cx = output[0 * numAnchors + i];
      const cy = output[1 * numAnchors + i];
      const w  = output[2 * numAnchors + i];
      const h  = output[3 * numAnchors + i];

      const x1 = cx - w / 2;
      const y1 = cy - h / 2;
      const x2 = cx + w / 2;
      const y2 = cy + h / 2;

      boxes.push({
        x1, y1, x2, y2,
        score: maxClassScore,
        classId,
        className: classNames[classId],
        label: friendlyNames[classNames[classId]] || classNames[classId]
      });
    }
  }
  return boxes;
};

const iou = (box1, box2) => {
  const xLeft = Math.max(box1.x1, box2.x1);
  const yTop = Math.max(box1.y1, box2.y1);
  const xRight = Math.min(box1.x2, box2.x2);
  const yBottom = Math.min(box1.y2, box2.y2);

  if (xRight < xLeft || yBottom < yTop) return 0.0;

  const intersectionArea = (xRight - xLeft) * (yBottom - yTop);
  const box1Area = (box1.x2 - box1.x1) * (box1.y2 - box1.y1);
  const box2Area = (box2.x2 - box2.x1) * (box2.y2 - box2.y1);

  return intersectionArea / (box1Area + box2Area - intersectionArea);
};

/**
 * Non-Maximum Suppression — now cross-class by default to avoid
 * overlapping detections on the same fruit from different classes.
 */
const nonMaxSuppression = (boxes, iouThreshold, crossClass = true) => {
  boxes.sort((a, b) => b.score - a.score);
  const selected = [];

  for (const box of boxes) {
    let shouldSelect = true;
    for (const selectedBox of selected) {
      // Cross-class NMS: suppress if IoU is high regardless of class
      const sameClassOrCross = crossClass || (box.classId === selectedBox.classId);
      if (sameClassOrCross && iou(box, selectedBox) > iouThreshold) {
        shouldSelect = false;
        break;
      }
    }
    if (shouldSelect) {
      selected.push(box);
    }
  }
  return selected;
};

/**
 * Draw bounding boxes on canvas.
 * Maps model coordinates back to the displayed image size.
 */
const drawBoxes = (canvas, source, boxes, padX, padY, ratio) => {
  const ctx = canvas.getContext('2d');

  // Get the displayed size of the source element
  const displayWidth = source.clientWidth || source.width;
  const displayHeight = source.clientHeight || source.height;

  // Get the natural size of the source
  const srcWidth = source.videoWidth || source.naturalWidth || source.width;
  const srcHeight = source.videoHeight || source.naturalHeight || source.height;

  // Set canvas resolution to match the displayed size
  canvas.width = displayWidth;
  canvas.height = displayHeight;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // Scale factor from natural image to displayed size
  const displayScaleX = displayWidth / srcWidth;
  const displayScaleY = displayHeight / srcHeight;

  boxes.forEach(box => {
    // 1. Map from model coordinates to original image coordinates
    //    (undo letterbox: subtract padding, then divide by ratio)
    const origX1 = (box.x1 - padX) / ratio;
    const origY1 = (box.y1 - padY) / ratio;
    const origX2 = (box.x2 - padX) / ratio;
    const origY2 = (box.y2 - padY) / ratio;

    // 2. Map from original image coordinates to displayed coordinates
    const dx1 = origX1 * displayScaleX;
    const dy1 = origY1 * displayScaleY;
    const dx2 = origX2 * displayScaleX;
    const dy2 = origY2 * displayScaleY;
    const dw = dx2 - dx1;
    const dh = dy2 - dy1;

    const color = colors[box.classId];
    const isFresh = box.className.startsWith('fresh');

    // Draw box with glow effect
    ctx.shadowColor = color;
    ctx.shadowBlur = 8;
    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.strokeRect(dx1, dy1, dw, dh);
    ctx.shadowBlur = 0;

    // Draw label background
    const text = `${box.label} ${(box.score * 100).toFixed(0)}%`;
    ctx.font = 'bold 14px Inter, sans-serif';
    const textWidth = ctx.measureText(text).width;
    const labelHeight = 24;
    const labelY = dy1 > labelHeight + 4 ? dy1 - labelHeight - 4 : dy1;

    // Label background (with roundRect fallback)
    const labelX = dx1;
    ctx.fillStyle = color;
    if (ctx.roundRect) {
      ctx.beginPath();
      ctx.roundRect(labelX, labelY, textWidth + 12, labelHeight, 4);
      ctx.fill();
    } else {
      ctx.fillRect(labelX, labelY, textWidth + 12, labelHeight);
    }

    // Label text
    ctx.fillStyle = '#ffffff';
    ctx.fillText(text, labelX + 6, labelY + labelHeight - 7);
  });
};
