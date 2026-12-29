const seen = new Set();
const rows = [];
let recentLimit = 50;
let bucketSeconds = 60;
let socket = null;

const statusEl = document.getElementById("status");
const camerasEl = document.getElementById("cameras");
const eventsEl = document.getElementById("events");

function setStatus(text, kind) {
  statusEl.textContent = text;
  statusEl.className = "status status-" + kind;
}

function directionOf(event) {
  const value = event.details && event.details.direction;
  return typeof value === "string" ? value : "";
}

function renderEvents() {
  eventsEl.replaceChildren();
  for (const event of rows) {
    const tr = document.createElement("tr");
    tr.dataset.eventId = event.event_id;
    const cells = [
      event.emitted_at,
      event.type,
      event.class_name,
      directionOf(event),
      event.camera_id,
      String(event.track_id),
    ];
    for (const text of cells) {
      const td = document.createElement("td");
      td.textContent = text;
      tr.appendChild(td);
    }
    eventsEl.appendChild(tr);
  }
}

function remember(event, newestFirst) {
  if (!event || seen.has(event.event_id)) {
    return false;
  }
  seen.add(event.event_id);
  if (newestFirst) {
    rows.unshift(event);
  } else {
    rows.push(event);
  }
  if (rows.length > recentLimit) {
    const dropped = rows.pop();
    seen.delete(dropped.event_id);
  }
  return true;
}

function shortLabel(label) {
  if (label.includes("T") && label.length >= 16) {
    return label.slice(11, 16);
  }
  return label;
}

function drawBars(canvas, labels, values) {
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#5c6570";
  ctx.font = "12px Segoe UI, sans-serif";
  if (!labels.length) {
    ctx.fillText("No counts yet", 12, 24);
    return;
  }
  const max = Math.max(...values, 1);
  const pad = 28;
  const gap = 8;
  const barWidth = Math.max(8, (width - pad * 2 - gap * labels.length) / labels.length);
  labels.forEach((label, index) => {
    const value = values[index];
    const barHeight = ((height - pad * 2) * value) / max;
    const x = pad + index * (barWidth + gap);
    const y = height - pad - barHeight;
    ctx.fillStyle = "#1f6f5b";
    ctx.fillRect(x, y, barWidth, barHeight);
    ctx.fillStyle = "#1d2430";
    ctx.fillText(String(value), x, y - 4);
    ctx.fillStyle = "#5c6570";
    const showLabel = labels.length <= 8 || index === 0 || index === labels.length - 1
      || index === Math.floor(labels.length / 2);
    if (showLabel) {
      ctx.fillText(shortLabel(label), x, height - 8);
    }
  });
}

function sumField(buckets, field) {
  const totals = {};
  for (const bucket of buckets) {
    const group = bucket[field] || {};
    for (const [key, value] of Object.entries(group)) {
      totals[key] = (totals[key] || 0) + value;
    }
  }
  return totals;
}

async function loadCounts() {
  const response = await fetch("/counts?bucket_seconds=" + bucketSeconds);
  const body = await response.json();
  const buckets = body.buckets || [];
  drawBars(
    document.getElementById("time-chart"),
    buckets.map((bucket) => bucket.start),
    buckets.map((bucket) => bucket.total),
  );
  const byClass = sumField(buckets, "by_class");
  drawBars(
    document.getElementById("class-chart"),
    Object.keys(byClass),
    Object.values(byClass),
  );
  const byDirection = sumField(buckets, "by_direction");
  drawBars(
    document.getElementById("direction-chart"),
    Object.keys(byDirection),
    Object.values(byDirection),
  );
}

async function loadPage() {
  const config = await (await fetch("/ui-config")).json();
  recentLimit = config.recent_event_limit;
  bucketSeconds = config.default_bucket_seconds;

  const cameras = await (await fetch("/cameras")).json();
  camerasEl.textContent = (cameras.cameras || []).join(", ") || "None";

  const events = await (await fetch("/events?limit=" + recentLimit)).json();
  for (const event of events.events || []) {
    remember(event, false);
  }
  renderEvents();
  await loadCounts();
}

function connectLive() {
  const protocol = location.protocol === "https:" ? "wss" : "ws";
  socket = new WebSocket(protocol + "://" + location.host + "/ws/events");
  socket.addEventListener("open", () => setStatus("Socket open", "wait"));
  socket.addEventListener("close", () => {
    setStatus("Live feed disconnected", "down");
    setTimeout(connectLive, 2000);
  });
  socket.addEventListener("message", async (message) => {
    const payload = JSON.parse(message.data);
    if (payload.kind === "status") {
      if (payload.live) {
        setStatus("Live", "live");
      } else {
        setStatus("Bus unavailable", "down");
      }
      return;
    }
    if (payload.kind !== "event") {
      return;
    }
    if (remember(payload.event, true)) {
      renderEvents();
      if (payload.event.type === "line_crossing") {
        await loadCounts();
      }
    }
  });
}

loadPage()
  .then(connectLive)
  .catch((error) => {
    setStatus("Could not load dashboard", "down");
    console.error(error);
  });
