// ---------------------------------------------------------------
// Mudra Vachan — client-side YOLOv8 mudra detector
// ---------------------------------------------------------------

const CLASS_NAMES = [
  "Hamsapaksha", "aral", "ardhachandra", "ardhpataka", "bhramara",
  "chandrakala", "chatur", "hansaasya", "kangul", "kapitth",
  "kartarimukh", "katak", "mayur", "mrighasheesh", "mukul",
  "mushti", "padamkosh", "pataka", "sarpsheesh", "shikhar",
  "shuktund", "sinhamukh", "soochi", "tamrachud", "tripataka", "trishool"
];

const MODEL_URL = "best.onnx";
const INPUT_SIZE = 640;
const SCORE_THRESHOLD = 0.45;
const IOU_THRESHOLD = 0.45;
const SMOOTHING_FRAMES = 5; // majority-vote smoothing across recent frames

// ---------------------------------------------------------------
// DOM
// ---------------------------------------------------------------

const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const octx = overlay.getContext("2d");
const startBtn = document.getElementById("startBtn");
const viewportState = document.getElementById("viewportState");
const readingName = document.getElementById("readingName");
const confidenceFill = document.getElementById("confidenceFill");
const confidenceValue = document.getElementById("confidenceValue");
const fpsValue = document.getElementById("fpsValue");
const mudraIndexEl = document.getElementById("mudraIndex");

// build the reference index list
CLASS_NAMES.slice().sort((a, b) => a.localeCompare(b)).forEach((name) => {
  const li = document.createElement("li");
  li.textContent = name;
  li.dataset.name = name;
  mudraIndexEl.appendChild(li);
});

// offscreen canvas for letterboxed preprocessing
const preCanvas = document.createElement("canvas");
preCanvas.width = INPUT_SIZE;
preCanvas.height = INPUT_SIZE;
const pctx = preCanvas.getContext("2d", { willReadFrequently: true });

let session = null;
let running = false;
let recentLabels = [];

// ---------------------------------------------------------------
// boot
// ---------------------------------------------------------------

startBtn.addEventListener("click", start);

async function start() {
  startBtn.disabled = true;
  startBtn.textContent = "Waking the model…";

  try {
    ort.env.wasm.numThreads = Math.min(navigator.hardwareConcurrency || 4, 4);
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/";

    const [loadedSession] = await Promise.all([
      ort.InferenceSession.create(MODEL_URL, { executionProviders: ["wasm"] }),
      requestCamera(),
    ]);
    session = loadedSession;

    viewportState.classList.add("hidden");
    running = true;
    requestAnimationFrame(loop);
  } catch (err) {
    console.error(err);
    startBtn.disabled = false;
    startBtn.textContent = "Begin reading";
    const hint = viewportState.querySelector(".viewport-hint");
    if (hint) {
      hint.textContent =
        err && err.name === "NotAllowedError"
          ? "Camera permission was denied — allow access and try again."
          : "Couldn't start the reader. Check the console for details.";
    }
  }
}

function requestCamera() {
  return navigator.mediaDevices
    .getUserMedia({ video: { facingMode: "user", width: 640, height: 480 }, audio: false })
    .then((stream) => {
      video.srcObject = stream;
      return new Promise((resolve) => {
        video.onloadedmetadata = () => {
          overlay.width = video.videoWidth;
          overlay.height = video.videoHeight;
          resolve();
        };
      });
    });
}

// ---------------------------------------------------------------
// main loop
// ---------------------------------------------------------------

async function loop() {
  if (!running) return;
  const t0 = performance.now();

  const { tensor, scale, dx, dy } = preprocess(video);
  const feeds = { images: tensor };

  let results;
  try {
    results = await session.run(feeds);
  } catch (err) {
    console.error("inference error", err);
    requestAnimationFrame(loop);
    return;
  }

  const output = results[Object.keys(results)[0]];
  const detections = postprocess(output, scale, dx, dy);

  draw(detections);
  updateReading(detections);

  const elapsed = (performance.now() - t0).toFixed(0);
  fpsValue.textContent = `${elapsed} ms / inference`;

  requestAnimationFrame(loop);
}

// ---------------------------------------------------------------
// preprocessing: letterbox video frame into a 640x640 RGB tensor
// ---------------------------------------------------------------

function preprocess(videoEl) {
  const vw = videoEl.videoWidth;
  const vh = videoEl.videoHeight;
  const scale = Math.min(INPUT_SIZE / vw, INPUT_SIZE / vh);
  const nw = Math.round(vw * scale);
  const nh = Math.round(vh * scale);
  const dx = Math.floor((INPUT_SIZE - nw) / 2);
  const dy = Math.floor((INPUT_SIZE - nh) / 2);

  pctx.fillStyle = "#727272";
  pctx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
  pctx.drawImage(videoEl, dx, dy, nw, nh);

  const { data } = pctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);
  const size = INPUT_SIZE * INPUT_SIZE;
  const chw = new Float32Array(size * 3);

  for (let i = 0; i < size; i++) {
    const r = data[i * 4] / 255;
    const g = data[i * 4 + 1] / 255;
    const b = data[i * 4 + 2] / 255;
    chw[i] = r;
    chw[size + i] = g;
    chw[size * 2 + i] = b;
  }

  const tensor = new ort.Tensor("float32", chw, [1, 3, INPUT_SIZE, INPUT_SIZE]);
  return { tensor, scale, dx, dy };
}

// ---------------------------------------------------------------
// postprocessing: YOLOv8 raw output [1, 4+num_classes, num_anchors]
// ---------------------------------------------------------------

function postprocess(output, scale, dx, dy) {
  const dims = output.dims; // [1, 30, 8400]
  const numAttrs = dims[1];
  const numAnchors = dims[2];
  const numClasses = numAttrs - 4;
  const data = output.data;

  const candidates = [];

  for (let a = 0; a < numAnchors; a++) {
    let bestScore = 0;
    let bestClass = -1;
    for (let c = 0; c < numClasses; c++) {
      const score = data[(4 + c) * numAnchors + a];
      if (score > bestScore) {
        bestScore = score;
        bestClass = c;
      }
    }
    if (bestScore < SCORE_THRESHOLD) continue;

    const cx = data[0 * numAnchors + a];
    const cy = data[1 * numAnchors + a];
    const w = data[2 * numAnchors + a];
    const h = data[3 * numAnchors + a];

    // map from letterboxed 640x640 space back to video pixel space
    const x1 = (cx - w / 2 - dx) / scale;
    const y1 = (cy - h / 2 - dy) / scale;
    const x2 = (cx + w / 2 - dx) / scale;
    const y2 = (cy + h / 2 - dy) / scale;

    candidates.push({ x1, y1, x2, y2, score: bestScore, classId: bestClass });
  }

  return nms(candidates, IOU_THRESHOLD);
}

function nms(boxes, iouThreshold) {
  boxes.sort((a, b) => b.score - a.score);
  const kept = [];
  const used = new Array(boxes.length).fill(false);

  for (let i = 0; i < boxes.length; i++) {
    if (used[i]) continue;
    const a = boxes[i];
    kept.push(a);
    for (let j = i + 1; j < boxes.length; j++) {
      if (used[j]) continue;
      const b = boxes[j];
      if (a.classId !== b.classId) continue;
      if (iou(a, b) > iouThreshold) used[j] = true;
    }
  }
  return kept;
}

function iou(a, b) {
  const x1 = Math.max(a.x1, b.x1);
  const y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2);
  const y2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const areaA = (a.x2 - a.x1) * (a.y2 - a.y1);
  const areaB = (b.x2 - b.x1) * (b.y2 - b.y1);
  return inter / (areaA + areaB - inter + 1e-6);
}

// ---------------------------------------------------------------
// drawing
// ---------------------------------------------------------------

function draw(detections) {
  octx.clearRect(0, 0, overlay.width, overlay.height);
  octx.lineWidth = 3;
  octx.font = "600 16px 'Work Sans', sans-serif";
  octx.textBaseline = "bottom";

  for (const det of detections) {
    octx.strokeStyle = "#E8C468";
    octx.strokeRect(det.x1, det.y1, det.x2 - det.x1, det.y2 - det.y1);

    const label = `${CLASS_NAMES[det.classId]} ${(det.score * 100).toFixed(0)}%`;
    const textWidth = octx.measureText(label).width;

    octx.save();
    // un-mirror the label text so it reads correctly despite the mirrored canvas
    octx.translate(det.x1 + textWidth + 12, Math.max(det.y1, 20));
    octx.scale(-1, 1);
    octx.fillStyle = "rgba(20, 22, 43, 0.85)";
    octx.fillRect(-textWidth - 12, -20, textWidth + 12, 22);
    octx.fillStyle = "#E8C468";
    octx.fillText(label, -textWidth - 6, -2);
    octx.restore();
  }
}

// ---------------------------------------------------------------
// reading panel + index highlight, with light temporal smoothing
// ---------------------------------------------------------------

function updateReading(detections) {
  if (detections.length === 0) {
    recentLabels.push(null);
  } else {
    const top = detections.reduce((best, d) => (d.score > best.score ? d : best));
    recentLabels.push({ classId: top.classId, score: top.score });
  }
  if (recentLabels.length > SMOOTHING_FRAMES) recentLabels.shift();

  const counts = new Map();
  for (const entry of recentLabels) {
    if (!entry) continue;
    const prev = counts.get(entry.classId) || { count: 0, score: 0 };
    counts.set(entry.classId, { count: prev.count + 1, score: Math.max(prev.score, entry.score) });
  }

  let winner = null;
  let winnerStats = null;
  for (const [classId, stats] of counts) {
    if (!winnerStats || stats.count > winnerStats.count) {
      winner = classId;
      winnerStats = stats;
    }
  }

  const previouslyActive = mudraIndexEl.querySelector("li.active");

  if (winner !== null && winnerStats.count >= 2) {
    const name = CLASS_NAMES[winner];
    readingName.textContent = name;
    confidenceFill.style.width = `${Math.round(winnerStats.score * 100)}%`;
    confidenceValue.textContent = `${Math.round(winnerStats.score * 100)}% confidence`;

    if (!previouslyActive || previouslyActive.dataset.name !== name) {
      if (previouslyActive) previouslyActive.classList.remove("active");
      const match = [...mudraIndexEl.children].find((li) => li.dataset.name === name);
      if (match) match.classList.add("active");
    }
  } else {
    readingName.textContent = "—";
    confidenceFill.style.width = "0%";
    confidenceValue.textContent = "0% confidence";
    if (previouslyActive) previouslyActive.classList.remove("active");
  }
}