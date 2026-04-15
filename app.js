const model = {
  layers: [
    {
      name: "Hidden 1",
      type: "Linear + ReLU",
      weights: [
        [1.2, -0.8],
        [-0.4, 1.3],
        [0.9, 0.7],
        [-1.0, -0.6],
      ],
      bias: [0.2, -0.1, -0.5, 0.3],
      activation: "relu",
    },
    {
      name: "Hidden 2",
      type: "Linear + ReLU",
      weights: [
        [0.8, -0.5, 1.0, -0.2],
        [-0.7, 1.1, 0.3, 0.9],
        [0.4, 0.6, -0.8, 0.5],
      ],
      bias: [0.1, 0.15, -0.2],
      activation: "relu",
    },
    {
      name: "Output",
      type: "Linear",
      weights: [
        [1.1, -0.8, 0.5],
        [-0.9, 1.0, -0.4],
      ],
      bias: [0.05, -0.1],
      activation: "identity",
    },
  ],
};

const state = {
  x1: 0.85,
  x2: 0.2,
  epsilon: 0.45,
  domainMin: -3,
  domainMax: 3,
  selectedPoint: null,
  selectedNodeId: "3-0",
  lastStatus: null,
  currentData: null,
};

const x1Input = document.getElementById("x1");
const x2Input = document.getElementById("x2");
const epsilonInput = document.getElementById("epsilon");
const x1Value = document.getElementById("x1Value");
const x2Value = document.getElementById("x2Value");
const epsilonValue = document.getElementById("epsilonValue");
const randomizeBtn = document.getElementById("randomizeBtn");
const quickChips = document.querySelectorAll(".quick-chip");
const verdictCard = document.getElementById("verdictCard");
const verdictTitle = document.getElementById("verdictTitle");
const verdictReason = document.getElementById("verdictReason");
const predictedClass = document.getElementById("predictedClass");
const marginValue = document.getElementById("marginValue");
const marginLower = document.getElementById("marginLower");
const searchStatus = document.getElementById("searchStatus");
const logitBars = document.getElementById("logitBars");
const layerCards = document.getElementById("layerCards");
const networkGraph = document.getElementById("networkGraph");
const nodeDetail = document.getElementById("nodeDetail");
const canvas = document.getElementById("boundaryCanvas");
const ctx = canvas.getContext("2d");
const plotPanel = canvas.closest(".plot-panel");

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function formatNumber(value) {
  return (Math.round(value * 100) / 100).toFixed(2);
}

function getNodeId(layerIndex, valueIndex) {
  return `${layerIndex}-${valueIndex}`;
}

function parseNodeId(nodeId) {
  const [layerIndex, valueIndex] = nodeId.split("-").map(Number);
  return { layerIndex, valueIndex };
}

function relu(value) {
  return Math.max(0, value);
}

function applyActivation(values, activation) {
  if (activation === "relu") {
    return values.map(relu);
  }
  return values.slice();
}

function affineForward(weights, bias, input) {
  return weights.map((row, rowIndex) => {
    let sum = bias[rowIndex];
    row.forEach((weight, colIndex) => {
      sum += weight * input[colIndex];
    });
    return sum;
  });
}

function affineInterval(weights, bias, lower, upper) {
  const nextLower = [];
  const nextUpper = [];

  weights.forEach((row, rowIndex) => {
    let lo = bias[rowIndex];
    let hi = bias[rowIndex];

    row.forEach((weight, colIndex) => {
      if (weight >= 0) {
        lo += weight * lower[colIndex];
        hi += weight * upper[colIndex];
      } else {
        lo += weight * upper[colIndex];
        hi += weight * lower[colIndex];
      }
    });

    nextLower.push(lo);
    nextUpper.push(hi);
  });

  return { lower: nextLower, upper: nextUpper };
}

function activationInterval(lower, upper, activation) {
  if (activation !== "relu") {
    return { lower: lower.slice(), upper: upper.slice() };
  }

  return {
    lower: lower.map(relu),
    upper: upper.map(relu),
  };
}

function phaseTag(lower, upper) {
  if (lower > 0) {
    return "active";
  }
  if (upper < 0) {
    return "inactive";
  }
  return "unstable";
}

function evaluateNetwork(input) {
  let values = input.slice();
  let lower = [input[0] - state.epsilon, input[1] - state.epsilon];
  let upper = [input[0] + state.epsilon, input[1] + state.epsilon];

  const layers = [
    {
      name: "Input",
      type: "Features",
      values: values.slice(),
      lower: lower.slice(),
      upper: upper.slice(),
      phase: [],
    },
  ];

  model.layers.forEach((layer) => {
    const pre = affineForward(layer.weights, layer.bias, values);
    const intervalPre = affineInterval(layer.weights, layer.bias, lower, upper);
    const post = applyActivation(pre, layer.activation);
    const intervalPost = activationInterval(intervalPre.lower, intervalPre.upper, layer.activation);

    layers.push({
      name: layer.name,
      type: layer.type,
      values: post.slice(),
      lower: intervalPost.lower.slice(),
      upper: intervalPost.upper.slice(),
      pre,
      preLower: intervalPre.lower.slice(),
      preUpper: intervalPre.upper.slice(),
      phase: intervalPre.lower.map((lo, index) => phaseTag(lo, intervalPre.upper[index])),
    });

    values = post;
    lower = intervalPost.lower;
    upper = intervalPost.upper;
  });

  return layers;
}

function predictAtPoint(x, y) {
  const layers = evaluateNetwork([x, y]);
  const output = layers[layers.length - 1].values;
  return {
    classIndex: output[0] >= output[1] ? 0 : 1,
    output,
  };
}

function findCounterexample(baseClass) {
  const samplesPerAxis = 27;
  let best = null;

  for (let ix = 0; ix < samplesPerAxis; ix += 1) {
    for (let iy = 0; iy < samplesPerAxis; iy += 1) {
      const x = state.x1 - state.epsilon + (2 * state.epsilon * ix) / (samplesPerAxis - 1);
      const y = state.x2 - state.epsilon + (2 * state.epsilon * iy) / (samplesPerAxis - 1);
      const result = predictAtPoint(x, y);
      if (result.classIndex !== baseClass) {
        const distance = Math.hypot(x - state.x1, y - state.x2);
        if (!best || distance < best.distance) {
          best = { x, y, distance, output: result.output };
        }
      }
    }
  }

  return best;
}

function computeVerdict(layers) {
  const outputLayer = layers[layers.length - 1];
  const logits = outputLayer.values;
  const predicted = logits[0] >= logits[1] ? 0 : 1;
  const other = predicted === 0 ? 1 : 0;
  const margin = logits[predicted] - logits[other];
  const lowerMargin = outputLayer.lower[predicted] - outputLayer.upper[other];
  const counterexample = findCounterexample(predicted);

  let status = "unknown";
  let title = "Unknown";
  let reason = "The verifier cannot certify the whole perturbation region from these bounds.";

  if (lowerMargin > 0) {
    status = "safe";
    title = "Safe";
    reason = "The certified lower margin stays above zero across the full epsilon region.";
  } else if (counterexample) {
    status = "unsafe";
    title = "Unsafe";
    reason = "A concrete input inside the allowed region crosses the decision boundary.";
  }

  return {
    predicted,
    margin,
    lowerMargin,
    counterexample,
    status,
    title,
    reason,
    logits,
  };
}

function getNodeMeta(layers, layerIndex, valueIndex) {
  const layer = layers[layerIndex];
  const meta = {
    id: getNodeId(layerIndex, valueIndex),
    layerIndex,
    valueIndex,
    layerName: layer.name,
    layerType: layer.type,
    value: layer.values[valueIndex],
    lower: layer.lower[valueIndex],
    upper: layer.upper[valueIndex],
    preValue: layer.pre ? layer.pre[valueIndex] : layer.values[valueIndex],
    preLower: layer.preLower ? layer.preLower[valueIndex] : layer.lower[valueIndex],
    preUpper: layer.preUpper ? layer.preUpper[valueIndex] : layer.upper[valueIndex],
    phase: layer.phase ? layer.phase[valueIndex] : null,
    contributions: [],
  };

  if (layerIndex === 0) {
    return meta;
  }

  const prevLayer = layers[layerIndex - 1];
  const weightRow = model.layers[layerIndex - 1].weights[valueIndex];
  meta.bias = model.layers[layerIndex - 1].bias[valueIndex];
  meta.contributions = prevLayer.values.map((parentValue, parentIndex) => ({
    from: `${prevLayer.name} n${parentIndex}`,
    contribution: parentValue * weightRow[parentIndex],
    weight: weightRow[parentIndex],
    value: parentValue,
  }));
  return meta;
}

function describePhase(meta) {
  if (meta.phase === "active") {
    return "This unit is stably on across the allowed perturbation region, so it behaves like a reliable feature detector.";
  }
  if (meta.phase === "inactive") {
    return "This unit stays off across the whole region, so it is effectively not participating for this input neighborhood.";
  }
  if (meta.phase === "unstable") {
    return "This unit can flip on or off inside the perturbation box, which is exactly where verification becomes less certain.";
  }
  return "This node is directly carrying the current signal without a ReLU gate.";
}

function describeFeaturePattern(meta) {
  if (meta.contributions.length === 0) {
    return "This is a raw input feature, so it starts the signal rather than combining earlier features.";
  }

  const sorted = meta.contributions
    .slice()
    .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
  const strongest = sorted[0];
  const weakest = sorted[sorted.length - 1];
  const dominantVerb = strongest.contribution >= 0 ? "pushes it up" : "pushes it down";
  const weakVerb = weakest.contribution >= 0 ? "slightly supports it" : "slightly suppresses it";
  return `${strongest.from} is the strongest influence and ${dominantVerb}; ${weakest.from} ${weakVerb}.`;
}

function describeDirection(meta) {
  if (meta.contributions.length === 0) {
    return "Changing this input feature directly changes the entire downstream computation.";
  }

  const positives = meta.contributions.filter((item) => item.contribution > 0).sort((a, b) => b.contribution - a.contribution);
  const negatives = meta.contributions.filter((item) => item.contribution < 0).sort((a, b) => a.contribution - b.contribution);

  const upText = positives[0]
    ? `It grows most when ${positives[0].from} increases.`
    : "It currently has no strong positive driver.";
  const downText = negatives[0]
    ? `It shrinks most when ${negatives[0].from} dominates.`
    : "Nothing is strongly suppressing it right now.";

  return `${upText} ${downText}`;
}

function describeDownstream(meta, layers, verdict) {
  if (meta.layerIndex === layers.length - 1) {
    const className = meta.valueIndex === 0 ? "Class A" : "Class B";
    const relation = verdict.predicted === meta.valueIndex ? "winning" : "trailing";
    return `${className} is currently ${relation}. Safety depends on whether this logit can stay ahead of the competing output across the whole perturbation region.`;
  }

  const nextWeights = model.layers[meta.layerIndex].weights.map((row, rowIndex) => ({
    target: `${layers[meta.layerIndex + 1].name} n${rowIndex}`,
    weight: row[meta.valueIndex],
  }));
  const strongest = nextWeights.slice().sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight))[0];
  if (!strongest) {
    return "This node has no downstream connections.";
  }
  return `Its strongest downstream effect is on ${strongest.target}, where it ${strongest.weight >= 0 ? "pushes activation upward" : "suppresses activation"}.`;
}

function selectedContext(nodeId) {
  const { layerIndex, valueIndex } = parseNodeId(nodeId);
  return {
    layerIndex,
    valueIndex,
    incoming: (fromNode, toNode) => toNode.layerIndex === layerIndex && toNode.valueIndex === valueIndex && fromNode.layerIndex === layerIndex - 1,
    outgoing: (fromNode, toNode) => fromNode.layerIndex === layerIndex && fromNode.valueIndex === valueIndex && toNode.layerIndex === layerIndex + 1,
    relatedNode(node) {
      return (
        (node.layerIndex === layerIndex && node.valueIndex === valueIndex) ||
        (node.layerIndex === layerIndex - 1 && layerIndex > 0) ||
        (node.layerIndex === layerIndex + 1)
      );
    },
  };
}

function ensureSelectedNode(layers, verdict) {
  const validIds = layers.flatMap((layer, layerIndex) =>
    layer.values.map((_, valueIndex) => getNodeId(layerIndex, valueIndex)),
  );

  if (validIds.includes(state.selectedNodeId)) {
    return;
  }

  state.selectedNodeId = getNodeId(layers.length - 1, verdict.predicted);
}

function toCanvasX(value) {
  return ((value - state.domainMin) / (state.domainMax - state.domainMin)) * canvas.width;
}

function toCanvasY(value) {
  return canvas.height - ((value - state.domainMin) / (state.domainMax - state.domainMin)) * canvas.height;
}

function fromCanvas(pointX, pointY) {
  return {
    x: state.domainMin + (pointX / canvas.width) * (state.domainMax - state.domainMin),
    y: state.domainMin + ((canvas.height - pointY) / canvas.height) * (state.domainMax - state.domainMin),
  };
}

function drawBoundary(verdict) {
  const image = ctx.createImageData(canvas.width, canvas.height);
  const buffer = image.data;

  for (let px = 0; px < canvas.width; px += 4) {
    for (let py = 0; py < canvas.height; py += 4) {
      const point = fromCanvas(px, py);
      const result = predictAtPoint(point.x, point.y);
      const color = result.classIndex === 0 ? [74, 115, 214] : [255, 139, 92];

      for (let dx = 0; dx < 4; dx += 1) {
        for (let dy = 0; dy < 4; dy += 1) {
          const x = px + dx;
          const y = py + dy;
          if (x >= canvas.width || y >= canvas.height) {
            continue;
          }

          const index = (y * canvas.width + x) * 4;
          buffer[index] = color[0];
          buffer[index + 1] = color[1];
          buffer[index + 2] = color[2];
          buffer[index + 3] = 92;
        }
      }
    }
  }

  ctx.putImageData(image, 0, 0);
  ctx.save();

  ctx.strokeStyle = "rgba(20, 33, 61, 0.15)";
  ctx.lineWidth = 1;
  for (let tick = state.domainMin; tick <= state.domainMax; tick += 1) {
    const px = toCanvasX(tick);
    const py = toCanvasY(tick);
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, canvas.height);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0, py);
    ctx.lineTo(canvas.width, py);
    ctx.stroke();
  }

  ctx.strokeStyle = "rgba(27, 138, 90, 0.95)";
  ctx.fillStyle = "rgba(27, 138, 90, 0.14)";
  ctx.lineWidth = 2;
  const left = toCanvasX(state.x1 - state.epsilon);
  const right = toCanvasX(state.x1 + state.epsilon);
  const top = toCanvasY(state.x2 + state.epsilon);
  const bottom = toCanvasY(state.x2 - state.epsilon);
  ctx.fillRect(left, top, right - left, bottom - top);
  ctx.strokeRect(left, top, right - left, bottom - top);

  ctx.fillStyle = verdict.predicted === 0 ? "#2b59c3" : "#ff6b35";
  ctx.beginPath();
  ctx.arc(toCanvasX(state.x1), toCanvasY(state.x2), 7, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 2;
  ctx.stroke();

  if (verdict.counterexample) {
    ctx.fillStyle = "rgba(196, 69, 54, 0.14)";
    ctx.beginPath();
    ctx.arc(toCanvasX(verdict.counterexample.x), toCanvasY(verdict.counterexample.y), 16, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#c44536";
    ctx.beginPath();
    ctx.arc(toCanvasX(verdict.counterexample.x), toCanvasY(verdict.counterexample.y), 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#fff";
    ctx.stroke();

    ctx.strokeStyle = "rgba(196, 69, 54, 0.8)";
    ctx.setLineDash([6, 6]);
    ctx.beginPath();
    ctx.moveTo(toCanvasX(state.x1), toCanvasY(state.x2));
    ctx.lineTo(toCanvasX(verdict.counterexample.x), toCanvasY(verdict.counterexample.y));
    ctx.stroke();
    ctx.setLineDash([]);
  }

  ctx.restore();
}

function renderLogits(logits) {
  logitBars.innerHTML = "";
  const maxAbs = Math.max(...logits.map((value) => Math.abs(value)), 1);

  logits.forEach((value, index) => {
    const row = document.createElement("div");
    row.className = "bar-row";
    const width = `${(Math.abs(value) / maxAbs) * 100}%`;
    row.innerHTML = `
      <span>Class ${index === 0 ? "A" : "B"}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${width}"></div></div>
      <strong class="mono">${formatNumber(value)}</strong>
    `;
    logitBars.appendChild(row);
  });
}

function renderLayers(layers) {
  layerCards.innerHTML = "";

  layers.forEach((layer, layerIndex) => {
    const card = document.createElement("article");
    card.className = "layer-card";

    const items = layer.values
      .map((value, valueIndex) => {
        const selected = state.selectedNodeId === getNodeId(layerIndex, valueIndex) ? "selected" : "";
        const phasePill =
          layer.phase && layer.phase[valueIndex]
            ? `<span class="pill ${layer.phase[valueIndex]}">${layer.phase[valueIndex]}</span>`
            : "";

        return `
          <div class="value-item ${selected}">
            <code>n${valueIndex}</code>
            <div>
              ${phasePill}
              <div>value <span class="mono">${formatNumber(value)}</span></div>
              <div class="layer-subtitle">bound [${formatNumber(layer.lower[valueIndex])}, ${formatNumber(layer.upper[valueIndex])}]</div>
            </div>
          </div>
        `;
      })
      .join("");

    if (layer.values.some((_, valueIndex) => state.selectedNodeId === getNodeId(layerIndex, valueIndex))) {
      card.classList.add("selected");
    }

    card.innerHTML = `
      <h3>${layer.name}</h3>
      <span class="layer-subtitle">${layer.type}</span>
      <div class="value-list">${items}</div>
    `;

    layerCards.appendChild(card);
  });
}

function valueColor(value, predictedClass) {
  const strength = Math.min(1, Math.abs(value) / 2.5);
  if (predictedClass === 0) {
    return `rgba(43, 89, 195, ${0.25 + strength * 0.65})`;
  }
  return `rgba(255, 107, 53, ${0.25 + strength * 0.65})`;
}

function nodeStroke(phase) {
  if (phase === "active") {
    return "#1b8a5a";
  }
  if (phase === "unstable") {
    return "#ff6b35";
  }
  if (phase === "inactive") {
    return "rgba(20, 33, 61, 0.35)";
  }
  return "#14213d";
}

function renderNetworkGraph(layers, verdict, options = {}) {
  const animate = options.animate ?? true;
  const width = 980;
  const height = 290;
  const paddingX = 72;
  const topY = 72;
  const bottomY = 218;
  const columnGap = (width - paddingX * 2) / (layers.length - 1);
  const nodePositions = [];

  layers.forEach((layer, layerIndex) => {
    const x = paddingX + layerIndex * columnGap;
    const count = layer.values.length;
    const step = count === 1 ? 0 : (bottomY - topY) / (count - 1);

    layer.values.forEach((value, valueIndex) => {
      const y = count === 1 ? (topY + bottomY) / 2 : topY + valueIndex * step;
      nodePositions.push({
        id: getNodeId(layerIndex, valueIndex),
        layerIndex,
        valueIndex,
        x,
        y,
        value,
        lower: layer.lower[valueIndex],
        upper: layer.upper[valueIndex],
        phase: layer.phase ? layer.phase[valueIndex] : null,
      });
    });
  });

  const context = selectedContext(state.selectedNodeId);
  let svg = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Model layers and neurons">`;

  for (let layerIndex = 0; layerIndex < layers.length - 1; layerIndex += 1) {
    const fromNodes = nodePositions.filter((node) => node.layerIndex === layerIndex);
    const toNodes = nodePositions.filter((node) => node.layerIndex === layerIndex + 1);

    fromNodes.forEach((fromNode) => {
      toNodes.forEach((toNode) => {
        const opacity = 0.14 + Math.min(0.25, Math.abs(fromNode.value) * 0.06);
        const focused = context.incoming(fromNode, toNode) || context.outgoing(fromNode, toNode);
        const contextual = !focused && (fromNode.layerIndex === context.layerIndex || toNode.layerIndex === context.layerIndex);
        const edgeClass = focused ? "focused" : contextual ? "context" : "muted";
        const flowClass = animate ? "flowing" : "";
        svg += `<line class="network-edge ${flowClass} ${edgeClass}" x1="${fromNode.x}" y1="${fromNode.y}" x2="${toNode.x}" y2="${toNode.y}" stroke="rgba(20,33,61,${opacity})" stroke-width="1.3" style="animation-delay:${layerIndex * 180}ms" />`;
      });
    });
  }

  layers.forEach((layer, layerIndex) => {
    const x = paddingX + layerIndex * columnGap;
    svg += `<text x="${x}" y="30" text-anchor="middle" class="layer-label">${layer.name}</text>`;
    svg += `<text x="${x}" y="46" text-anchor="middle" class="layer-label">${layer.type}</text>`;
  });

  nodePositions.forEach((node) => {
    const selected = state.selectedNodeId === node.id ? "selected" : "";
    const contextClass = selected ? "selected" : context.relatedNode(node) ? "context" : "muted";
    const fireClass = animate ? "firing" : "";
    svg += `
      <g class="network-node ${fireClass} ${contextClass}" data-node-id="${node.id}" style="animation-delay:${node.layerIndex * 170}ms">
        <circle cx="${node.x}" cy="${node.y}" r="15" fill="${valueColor(node.value, verdict.predicted)}" stroke="${nodeStroke(node.phase)}" stroke-width="3" />
        <text x="${node.x}" y="${node.y + 4}" text-anchor="middle" class="node-value">${formatNumber(node.value)}</text>
        <text x="${node.x}" y="${node.y + 32}" text-anchor="middle" class="node-label">[${formatNumber(node.lower)}, ${formatNumber(node.upper)}]</text>
      </g>
    `;
  });

  svg += "</svg>";
  networkGraph.innerHTML = svg;
}

function renderNodeDetail(layers, verdict) {
  const [layerIndexRaw, valueIndexRaw] = state.selectedNodeId.split("-");
  const layerIndex = Number(layerIndexRaw);
  const valueIndex = Number(valueIndexRaw);
  const meta = getNodeMeta(layers, layerIndex, valueIndex);
  const phaseBadge = meta.phase ? `<span class="pill ${meta.phase}">${meta.phase}</span>` : "";
  const width = meta.upper - meta.lower;

  let contributionSection = "<p>Input feature node. Click hidden or output neurons to inspect weighted contributions.</p>";
  if (meta.contributions.length > 0) {
    const maxContribution = Math.max(...meta.contributions.map((item) => Math.abs(item.contribution)), 0.001);
    contributionSection = `
      <div class="contrib-list">
        ${meta.contributions
          .map((item) => {
            const widthPct = (Math.abs(item.contribution) / maxContribution) * 100;
            return `
              <div class="contrib-item">
                <span class="mono">${item.from}</span>
                <div class="contrib-bar"><div class="contrib-fill" style="width:${widthPct}%"></div></div>
                <span class="mono">${formatNumber(item.contribution)}</span>
              </div>
            `;
          })
          .join("")}
      </div>
    `;
  }

  const role =
    layerIndex === 0
      ? `Input feature ${valueIndex === 0 ? "x₁" : "x₂"}`
      : layerIndex === layers.length - 1
        ? `Class ${valueIndex === 0 ? "A" : "B"} output`
        : `Hidden neuron n${valueIndex}`;

  const explanation = describePhase(meta);
  const pattern = describeFeaturePattern(meta);
  const direction = describeDirection(meta);
  const downstream = describeDownstream(meta, layers, verdict);

  nodeDetail.innerHTML = `
    <div class="node-detail-head">
      <h4>${meta.layerName} · ${role}</h4>
      <p>${meta.layerType}</p>
      ${phaseBadge}
      <div class="explanation-callout">${explanation}</div>
      <div class="node-detail-grid">
        <div class="detail-metric">
          <span>Current value</span>
          <strong class="mono">${formatNumber(meta.value)}</strong>
        </div>
        <div class="detail-metric">
          <span>Pre-activation</span>
          <strong class="mono">${formatNumber(meta.preValue)}</strong>
        </div>
        <div class="detail-metric">
          <span>Bound width</span>
          <strong class="mono">${formatNumber(width)}</strong>
        </div>
      </div>
    </div>
    <div class="node-detail-metrics">
      <h4>Why this neuron looks like this</h4>
      <p>
        Bound interval: <span class="mono">[${formatNumber(meta.lower)}, ${formatNumber(meta.upper)}]</span>
        ${meta.bias !== undefined ? ` · bias <span class="mono">${formatNumber(meta.bias)}</span>` : ""}
      </p>
      ${contributionSection}
      <div class="story-grid">
        <div class="story-card">
          <h5>What it is noticing</h5>
          <p>${pattern}</p>
        </div>
        <div class="story-card">
          <h5>What would change it</h5>
          <p>${direction}</p>
        </div>
        <div class="story-card">
          <h5>Why it matters</h5>
          <p>${downstream}</p>
        </div>
      </div>
      ${
        verdict.status === "unsafe" && layerIndex === layers.length - 1
          ? "<p>The unsafe verdict appears because the competing class can overtake this output inside the epsilon region.</p>"
          : ""
      }
    </div>
  `;
}

function syncOutputs() {
  x1Value.textContent = formatNumber(state.x1);
  x2Value.textContent = formatNumber(state.x2);
  epsilonValue.textContent = formatNumber(state.epsilon);
  x1Input.value = state.x1;
  x2Input.value = state.x2;
  epsilonInput.value = state.epsilon;
}

function flashUnsafeTransition(nextStatus) {
  if (state.lastStatus !== nextStatus && nextStatus === "unsafe") {
    verdictCard.classList.remove("alerting");
    plotPanel.classList.remove("alerting");
    void verdictCard.offsetWidth;
    verdictCard.classList.add("alerting");
    plotPanel.classList.add("alerting");
    window.setTimeout(() => {
      verdictCard.classList.remove("alerting");
      plotPanel.classList.remove("alerting");
    }, 1800);
  }
  state.lastStatus = nextStatus;
}

function renderSelectionView() {
  if (!state.currentData) {
    return;
  }

  const { layers, verdict } = state.currentData;
  renderLayers(layers);
  renderNetworkGraph(layers, verdict, { animate: false });
  renderNodeDetail(layers, verdict);
}

function update() {
  syncOutputs();
  const layers = evaluateNetwork([state.x1, state.x2]);
  const verdict = computeVerdict(layers);
  ensureSelectedNode(layers, verdict);
  state.currentData = { layers, verdict };

  verdictCard.className = `verdict-card ${verdict.status}`;
  verdictTitle.textContent = verdict.title;
  verdictReason.textContent = verdict.reason;
  predictedClass.textContent = verdict.predicted === 0 ? "A" : "B";
  marginValue.textContent = formatNumber(verdict.margin);
  marginLower.textContent = formatNumber(verdict.lowerMargin);

  if (verdict.counterexample) {
    searchStatus.textContent = `Counterexample at (${formatNumber(verdict.counterexample.x)}, ${formatNumber(verdict.counterexample.y)})`;
  } else {
    searchStatus.textContent = "No adversarial point found";
  }

  renderLogits(verdict.logits);
  renderLayers(layers);
  renderNetworkGraph(layers, verdict, { animate: true });
  renderNodeDetail(layers, verdict);
  drawBoundary(verdict);
  flashUnsafeTransition(verdict.status);
}

function setPoint(x, y) {
  state.x1 = clamp(x, state.domainMin, state.domainMax);
  state.x2 = clamp(y, state.domainMin, state.domainMax);
  update();
}

x1Input.addEventListener("input", (event) => {
  state.x1 = Number(event.target.value);
  update();
});

x2Input.addEventListener("input", (event) => {
  state.x2 = Number(event.target.value);
  update();
});

epsilonInput.addEventListener("input", (event) => {
  state.epsilon = Number(event.target.value);
  update();
});

randomizeBtn.addEventListener("click", () => {
  state.x1 = Math.random() * 5 - 2.5;
  state.x2 = Math.random() * 5 - 2.5;
  state.epsilon = 0.15 + Math.random() * 0.75;
  update();
});

quickChips.forEach((chip) => {
  chip.addEventListener("click", () => {
    const [x, y, epsilon] = chip.dataset.point.split(",").map(Number);
    state.x1 = x;
    state.x2 = y;
    state.epsilon = epsilon;
    update();
  });
});

canvas.addEventListener("click", (event) => {
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  const point = fromCanvas((event.clientX - rect.left) * scaleX, (event.clientY - rect.top) * scaleY);
  setPoint(point.x, point.y);
});

networkGraph.addEventListener("click", (event) => {
  const node = event.target.closest("[data-node-id]");
  if (!node) {
    return;
  }

  state.selectedNodeId = node.dataset.nodeId;
  renderSelectionView();
});

update();
