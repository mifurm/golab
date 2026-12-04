import {
  BLACK,
  GoRuleError,
  WHITE,
  applyMove,
  cloneGame,
  colorName,
  createGame,
  formatPoint,
  getLegalMask,
  isGameOver,
  scoreGame,
} from "./go-engine.js";
import {
  PolicyValueNetwork,
  modelSummary,
  topActions,
} from "./neural-model.js";

const BOARD_SIZE = 9;
const PASS = BOARD_SIZE * BOARD_SIZE;
const CHECKPOINT_KEY = "golab.training.checkpoint.v1";
const SETTINGS_KEY = "golab.settings.v1";
const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const formatSigned = (value, digits = 2) =>
  `${value >= 0 ? "+" : ""}${value.toFixed(digits)}`;
const formatPercent = (value) =>
  Number.isFinite(value) ? `${Math.round(value * 100)}%` : "—";
const formatNumber = (value) =>
  new Intl.NumberFormat("en", { maximumFractionDigits: 0 }).format(
    Number(value) || 0,
  );

const state = {
  game: createGame(BOARD_SIZE),
  humanColor: BLACK,
  gameOver: false,
  gameHistory: [],
  aiBusy: false,
  aiRevision: 0,
  aiTimer: null,
  lastComputerDecision: null,
  model: new PolicyValueNetwork(),
  checkpoint: null,
  worker: null,
  trainingRunning: false,
  trainingLastStep: null,
  trainingSingleGame: false,
};

let toastTimer = null;
let trainingPhaseTimer = null;

function showToast(message, duration = 3600) {
  const toast = $("#toast");
  toast.textContent = message;
  toast.classList.add("is-visible");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(
    () => toast.classList.remove("is-visible"),
    duration,
  );
}

function setView(view) {
  for (const tab of $$(".view-tab")) {
    const selected = tab.dataset.view === view;
    tab.classList.toggle("is-active", selected);
    tab.setAttribute("aria-selected", selected ? "true" : "false");
  }
  for (const panel of $$(".app-view")) {
    panel.hidden = panel.id !== `${view}-view`;
  }
  if (view === "training") {
    requestAnimationFrame(() => {
      renderTrainingCharts(state.checkpoint);
      renderNetworkDiagram();
    });
  }
  history.replaceState(null, "", view === "training" ? "#train" : "#play");
}

function boardLinesMarkup() {
  const positions = Array.from(
    { length: BOARD_SIZE },
    (_, index) => ((index + 0.5) / BOARD_SIZE) * 100,
  );
  const lines = positions
    .map(
      (position) =>
        `<line x1="${positions[0]}" y1="${position}" x2="${positions.at(-1)}" y2="${position}" />` +
        `<line x1="${position}" y1="${positions[0]}" x2="${position}" y2="${positions.at(-1)}" />`,
    )
    .join("");
  const stars = [
    [2, 2],
    [2, 6],
    [4, 4],
    [6, 2],
    [6, 6],
  ]
    .map(
      ([x, y]) =>
        `<circle cx="${positions[x]}" cy="${positions[y]}" r="0.62" />`,
    )
    .join("");
  return `<svg class="board-lines" viewBox="0 0 100 100" aria-hidden="true" preserveAspectRatio="none">${lines}${stars}</svg>`;
}

function buildBoards() {
  const letters = "ABCDEFGHJ".split("");
  $("#column-labels").innerHTML = letters
    .map((letter) => `<span>${letter}</span>`)
    .join("");
  $("#row-labels").innerHTML = Array.from(
    { length: BOARD_SIZE },
    (_, row) => `<span>${BOARD_SIZE - row}</span>`,
  ).join("");

  const playBoard = $("#play-board");
  playBoard.innerHTML = `${boardLinesMarkup()}${Array.from(
    { length: BOARD_SIZE * BOARD_SIZE },
    (_, action) =>
      `<button class="play-point" type="button" role="gridcell" data-action="${action}" aria-label="${formatPoint(action, BOARD_SIZE)}"></button>`,
  ).join("")}`;

  $("#training-board").innerHTML =
    `${boardLinesMarkup()}${Array.from(
      { length: BOARD_SIZE * BOARD_SIZE },
      (_, action) =>
        `<span class="training-point" data-action="${action}"></span>`,
    ).join("")}`;

  playBoard.addEventListener("click", (event) => {
    const point = event.target.closest(".play-point");
    if (!point) return;
    playHumanMove(Number(point.dataset.action));
  });
}

function getActionPrediction(game, temperature = 0.7) {
  const mask = getLegalMask(game);
  return state.model.predict(game, mask, temperature);
}

function chooseProbabilityAction(prediction) {
  const target = Math.random();
  let total = 0;
  for (
    let action = 0;
    action < prediction.probabilities.length;
    action += 1
  ) {
    total += prediction.probabilities[action];
    if (target <= total) return action;
  }
  return prediction.probabilities.length - 1;
}

function pointContents(action, board, lastMove, probabilities, maxProbability) {
  const stone = board[action];
  const probability = probabilities?.[action] ?? 0;
  const fragments = [];
  if (!stone && probability > 0) {
    const opacity = Math.max(
      0.08,
      (probability / Math.max(maxProbability, probability)) * 0.62,
    );
    fragments.push(
      `<span class="policy-heat" style="opacity:${opacity.toFixed(3)}"></span>`,
    );
  }
  if (stone) {
    fragments.push(
      `<span class="go-stone ${stone === BLACK ? "black" : "white"}"></span>`,
    );
  }
  if (lastMove?.action === action && !lastMove.pass) {
    fragments.push('<span class="last-move-mark"></span>');
  }
  return fragments.join("");
}

function renderPlayBoard(prediction = null, score = null) {
  const board = $("#play-board");
  board.classList.toggle("human-black", state.humanColor === BLACK);
  board.classList.toggle("human-white", state.humanColor === WHITE);
  board.setAttribute(
    "aria-label",
    state.gameOver
      ? "Nine by nine Go board. Game complete."
      : `Nine by nine Go board. ${colorName(state.game.currentPlayer)} to move.`,
  );
  const mask = getLegalMask(state.game);
  const maxProbability = prediction
    ? Math.max(...prediction.probabilities.slice(0, PASS))
    : 0;
  const points = board.querySelectorAll(".play-point");

  for (let action = 0; action < state.game.board.length; action += 1) {
    const point = points[action];
    const stone = state.game.board[action];
    const canAct =
      !state.gameOver &&
      !state.aiBusy &&
      state.game.currentPlayer === state.humanColor &&
      mask[action];
    point.disabled = !canAct;
    point.classList.toggle("is-legal", Boolean(canAct));
    point.innerHTML = pointContents(
      action,
      state.game.board,
      state.game.lastMove,
      prediction?.probabilities,
      maxProbability,
    );
    if (score?.territory[action]) {
      point.innerHTML +=
        `<span class="territory-mark ${score.territory[action] === BLACK ? "black" : "white"}"></span>`;
    }
    const contents =
      stone === BLACK
        ? "black stone"
        : stone === WHITE
          ? "white stone"
          : canAct
            ? "empty, legal move"
            : "empty";
    point.setAttribute(
      "aria-label",
      `${formatPoint(action, BOARD_SIZE)}, ${contents}`,
    );
  }
}

function renderPolicyLens(prediction, customExplanation = null) {
  const value = prediction.value;
  const percent = Math.round(((value + 1) / 2) * 100);
  const candidates = topActions(prediction, 5);
  const maxProbability = candidates[0]?.probability || 1;
  $("#policy-value-label").textContent =
    Math.abs(value) < 0.08
      ? "Nearly even"
      : `${value > 0 ? "Favors" : "Challenges"} ${colorName(state.game.currentPlayer)}`;
  $("#value-meter").setAttribute("aria-valuenow", value.toFixed(2));
  const fill = $("#policy-value-fill");
  fill.classList.toggle("is-negative", value < 0);
  fill.style.width = `${Math.abs(value) * 50}%`;
  fill.title = `Model estimate: ${formatSigned(value)}`;
  $("#move-candidates").innerHTML = candidates
    .map(
      (candidate) =>
        `<li class="candidate-row">` +
        `<span class="candidate-move">${formatPoint(candidate.action, BOARD_SIZE)}</span>` +
        `<span class="candidate-bar"><span style="width:${((candidate.probability / maxProbability) * 100).toFixed(1)}%"></span></span>` +
        `<span class="candidate-probability">${formatPercent(candidate.probability)}</span>` +
        `</li>`,
    )
    .join("");

  if (customExplanation) {
    $("#policy-explanation").textContent = customExplanation;
  } else if (state.lastComputerDecision) {
    const decision = state.lastComputerDecision;
    $("#policy-explanation").textContent =
      `The computer sampled ${decision.point} at ${formatPercent(decision.probability)}. ` +
      `Before that move, its value estimate was ${formatSigned(decision.value)}.`;
  } else {
    $("#policy-explanation").textContent =
      `The network sees ${colorName(state.game.currentPlayer)} from its own perspective. ` +
      `Brighter points have higher policy probability; ${candidates[0]?.probability ? formatPoint(candidates[0].action, BOARD_SIZE) : "pass"} currently leads.`;
  }
  $("#value-meter").style.setProperty("--value-percent", `${percent}%`);
}

function renderPlay() {
  const prediction = getActionPrediction(state.game);
  const score = state.gameOver ? scoreGame(state.game) : null;
  let turnTitle = `${colorName(state.game.currentPlayer)} to play`;
  if (state.aiBusy) turnTitle = "Computer is considering…";
  if (state.gameOver && score) {
    turnTitle =
      `${colorName(score.winner)} wins ` +
      `${Math.abs(score.margin).toFixed(1)} pts`;
  }

  $("#game-turn-title").textContent = turnTitle;
  $("#game-move-number").textContent = `Move ${state.game.moveNumber}`;
  $("#black-captures").textContent = state.game.captures[BLACK];
  $("#white-captures").textContent = state.game.captures[WHITE];
  $("#undo-button").disabled =
    state.gameHistory.length === 0 || state.aiBusy;
  $("#pass-button").disabled =
    state.gameOver ||
    state.aiBusy ||
    state.game.currentPlayer !== state.humanColor;
  renderPlayBoard(prediction, score);
  renderPolicyLens(prediction);
  if (state.gameOver && score) {
    $("#policy-explanation").textContent =
      `Final area: Black ${score.black.toFixed(1)}, White ${score.white.toFixed(1)} ` +
      `including ${score.komi} komi. Highlighted empties are enclosed territory.`;
  }
}

function finishIfNeeded() {
  if (!isGameOver(state.game)) return false;
  state.gameOver = true;
  state.aiBusy = false;
  const score = scoreGame(state.game);
  showToast(
    `${colorName(score.winner)} wins by ${Math.abs(score.margin).toFixed(1)} points.`,
    5200,
  );
  return true;
}

function startComputerMove() {
  if (state.gameOver || state.game.currentPlayer === state.humanColor) return;
  state.aiBusy = true;
  state.aiRevision += 1;
  const revision = state.aiRevision;
  renderPlay();
  clearTimeout(state.aiTimer);
  state.aiTimer = setTimeout(() => {
    if (revision !== state.aiRevision || state.gameOver) return;
    const prediction = getActionPrediction(state.game, 0.55);
    const action = state.game.lastMove?.pass
      ? PASS
      : chooseProbabilityAction(prediction);
    state.lastComputerDecision = {
      action,
      point: formatPoint(action, BOARD_SIZE),
      probability: prediction.probabilities[action],
      value: prediction.value,
    };
    state.game = applyMove(state.game, action);
    state.aiBusy = false;
    finishIfNeeded();
    renderPlay();
  }, 520);
}

function playHumanMove(action) {
  if (
    state.gameOver ||
    state.aiBusy ||
    state.game.currentPlayer !== state.humanColor
  ) {
    return;
  }
  try {
    const previous = cloneGame(state.game);
    const next = applyMove(state.game, action);
    state.gameHistory.push(previous);
    state.game = next;
    state.lastComputerDecision = null;
    if (!finishIfNeeded()) startComputerMove();
    else renderPlay();
  } catch (error) {
    if (error instanceof GoRuleError) {
      showToast(error.message);
      return;
    }
    throw error;
  }
}

function newGame() {
  clearTimeout(state.aiTimer);
  state.aiRevision += 1;
  state.game = createGame(BOARD_SIZE);
  state.gameHistory = [];
  state.gameOver = false;
  state.aiBusy = false;
  state.lastComputerDecision = null;
  if (state.humanColor === WHITE) startComputerMove();
  else renderPlay();
}

function undoTurn() {
  if (state.gameHistory.length === 0 || state.aiBusy) return;
  clearTimeout(state.aiTimer);
  state.aiRevision += 1;
  state.game = state.gameHistory.pop();
  state.gameOver = false;
  state.aiBusy = false;
  state.lastComputerDecision = null;
  renderPlay();
}

function explainCurrentPosition() {
  const prediction = getActionPrediction(state.game, 1);
  const candidate = topActions(prediction, 1)[0];
  const actionName = candidate
    ? formatPoint(candidate.action, BOARD_SIZE)
    : "no point";
  const legalCount =
    getLegalMask(state.game).reduce(
      (count, legal) => count + (legal ? 1 : 0),
      0,
    ) - 1;
  renderPolicyLens(
    prediction,
    `The policy gives ${formatPercent(candidate?.probability)} to ${actionName}. ` +
      `There are ${legalCount} legal placements, and the value head estimates ` +
      `${formatSigned(prediction.value)} for ${colorName(state.game.currentPlayer)}. ` +
      "Probability is not certainty: this is a sampleable policy, not a guarantee.",
  );
  showToast("The policy lens now explains the current board.");
}

function drawNetworkDiagram() {
  const svg = $("#network-svg");
  const model = state.model;
  const step = state.trainingLastStep;
  const prediction =
    step?.prediction ??
    model.predict(createGame(BOARD_SIZE), getLegalMask(createGame(BOARD_SIZE)));
  const inputLabels = [
    "your stones",
    "opponent",
    "liberties",
    "atari risk",
    "legal point",
    "game context",
  ];
  const inputY = [42, 87, 132, 177, 222, 267];
  const hiddenCount = 12;
  const hiddenX = 342;
  const hiddenY = Array.from(
    { length: hiddenCount },
    (_, index) => 27 + index * 24,
  );
  const outputX = 642;
  const outputY = [70, 135, 200, 269];
  const inputIndices = [0, 81, 162, 243, 324, model.inputSize - 1];
  const outputTop = topActions(prediction, 1)[0];
  const outputActions = [
    outputTop?.action ?? 40,
    81,
    40,
  ];
  const weightOpacity = (weight) =>
    Math.min(0.62, 0.05 + Math.abs(weight) * 2.8).toFixed(3);
  const parts = [
    `<rect x="0" y="0" width="720" height="320" fill="transparent" />`,
  ];

  for (let input = 0; input < inputIndices.length; input += 1) {
    for (let hidden = 0; hidden < hiddenCount; hidden += 1) {
      const weight =
        model.inputWeights[hidden * model.inputSize + inputIndices[input]];
      parts.push(
        `<line x1="105" y1="${inputY[input]}" x2="${hiddenX - 11}" y2="${hiddenY[hidden]}" ` +
          `stroke="${weight >= 0 ? "#ef764d" : "#7fa38a"}" stroke-width="${Math.min(1.8, 0.3 + Math.abs(weight) * 8).toFixed(2)}" ` +
          `stroke-opacity="${weightOpacity(weight)}" />`,
      );
    }
  }

  outputActions.forEach((action, outputIndex) => {
    for (let hidden = 0; hidden < hiddenCount; hidden += 1) {
      const weight =
        model.policyWeights[action * model.hiddenSize + hidden];
      parts.push(
        `<line x1="${hiddenX + 11}" y1="${hiddenY[hidden]}" x2="${outputX - 12}" y2="${outputY[outputIndex]}" ` +
          `stroke="${weight >= 0 ? "#ef764d" : "#7fa38a"}" stroke-width="${Math.min(1.8, 0.3 + Math.abs(weight) * 7).toFixed(2)}" ` +
          `stroke-opacity="${weightOpacity(weight)}" />`,
      );
    }
  });
  for (let hidden = 0; hidden < hiddenCount; hidden += 1) {
    const weight = model.valueWeights[hidden];
    parts.push(
      `<line x1="${hiddenX + 11}" y1="${hiddenY[hidden]}" x2="${outputX - 12}" y2="${outputY[3]}" ` +
        `stroke="${weight >= 0 ? "#e9b94d" : "#7fa38a"}" stroke-width="${Math.min(1.8, 0.3 + Math.abs(weight) * 7).toFixed(2)}" ` +
        `stroke-opacity="${weightOpacity(weight)}" />`,
    );
  }

  inputLabels.forEach((label, index) => {
    const value =
      prediction.input?.[inputIndices[index]] ??
      prediction.observation?.[inputIndices[index]] ??
      0;
    parts.push(
      `<circle cx="105" cy="${inputY[index]}" r="7" fill="${value > 0.05 ? "#ef764d" : "#d9d5ca"}" stroke="#17251f" stroke-width="1" />`,
      `<text x="10" y="${inputY[index] + 3}" fill="#4e5d56" font-size="9" font-family="monospace">${label}</text>`,
    );
  });
  for (let hidden = 0; hidden < hiddenCount; hidden += 1) {
    const activation = prediction.hidden?.[hidden] ?? 0;
    const intensity = Math.min(1, Math.abs(activation) / 1.7);
    parts.push(
      `<circle cx="${hiddenX}" cy="${hiddenY[hidden]}" r="${7 + intensity * 3}" ` +
        `fill="rgb(${Math.round(239 - intensity * 80)} ${Math.round(215 - intensity * 70)} ${Math.round(199 - intensity * 70)})" ` +
        `stroke="#17251f" stroke-width="1" />`,
    );
  }
  parts.push(
    `<text x="258" y="18" fill="#8d918b" font-size="8" font-family="monospace">LEARNED WEIGHTS</text>`,
    `<text x="489" y="18" fill="#8d918b" font-size="8" font-family="monospace">TWO HEADS</text>`,
  );

  const outputLabels = [
    `best: ${formatPoint(outputActions[0], BOARD_SIZE)}`,
    `pass: ${formatPercent(prediction.probabilities[PASS])}`,
    `example: ${formatPoint(outputActions[2], BOARD_SIZE)}`,
    `value: ${formatSigned(prediction.value)}`,
  ];
  outputY.forEach((y, index) => {
    const value =
      index === 3
        ? prediction.value
        : prediction.probabilities[outputActions[index]];
    const fill =
      index === 3 ? "#f1c75b" : value > 0.03 ? "#ef764d" : "#ddd7cc";
    parts.push(
      `<circle cx="${outputX}" cy="${y}" r="${index === 3 ? 12 : 9}" fill="${fill}" stroke="#17251f" stroke-width="1.2" />`,
      `<text x="${outputX + 20}" y="${y + 3}" fill="#17251f" font-size="9" font-family="monospace">${outputLabels[index]}</text>`,
    );
  });
  svg.innerHTML = parts.join("");
}

function renderNetworkDiagram() {
  drawNetworkDiagram();
}

function renderTrainingBoard(step) {
  if (!step) {
    const game = createGame(BOARD_SIZE);
    const prediction = state.model.predict(
      game,
      getLegalMask(game),
    );
    step = {
      board: game.board,
      probabilities: prediction.probabilities,
      value: prediction.value,
      hidden: prediction.hidden,
      number: 0,
      moveNumber: 0,
      action: null,
      prediction,
    };
  }
  const probabilities = step.probabilities ?? [];
  const maxProbability = Math.max(...probabilities.slice(0, PASS), 0.001);
  const points = $("#training-board").querySelectorAll(".training-point");
  for (let action = 0; action < BOARD_SIZE * BOARD_SIZE; action += 1) {
    points[action].innerHTML = pointContents(
      action,
      step.board,
      { action: step.action, pass: step.action === PASS },
      probabilities,
      maxProbability,
    );
  }
  $("#training-position-title").textContent =
    step.number > 0
      ? `Game ${step.number} · move ${step.moveNumber}`
      : "Example: fresh board";
  $("#training-value-pill").textContent = `v = ${formatSigned(step.value, 2)}`;
}

const NARRATION = {
  observe: {
    label: "Observe",
    title: "Turn the board into numbers",
    copy:
      "The current player’s stones, opponent stones, liberties, legal points, and game context become 409 input features.",
    equation: "board → [own, rival, liberties, legal, context]",
    question:
      "Why should the same position be encoded from the player who is about to move?",
  },
  choose: {
    label: "Choose",
    title: "The policy samples one move",
    copy:
      "The network assigns a probability to every intersection and pass. Illegal moves are masked, then one legal action is sampled and played.",
    equation: "hidden patterns → policy logits → masked softmax",
    question:
      "What would happen to exploration if the network always chose its highest probability?",
  },
  play: {
    label: "Play",
    title: "The sampled action changes the state",
    copy:
      "The selected legal action becomes a stone or pass. Captures are applied, then the next player sees a new board to encode.",
    equation: "π(action) → board update → next position",
    question:
      "Which parts of the board must be recomputed after a capture?",
  },
  reward: {
    label: "Reward",
    title: "The finished game supplies feedback",
    copy:
      "Area and komi determine the winner. Moves made by that color receive +1; the other side’s moves receive −1.",
    equation: "winner +1  /  loser −1  →  every stored move",
    question:
      "Why can one final outcome still be useful for every move in the game?",
  },
  update: {
    label: "Update",
    title: "Backpropagation nudges the weights",
    copy:
      "Policy loss pushes useful sampled moves upward, while value loss teaches the scalar prediction. A clipped gradient keeps the update stable.",
    equation: "loss → gradients → old weights − learning rate × gradient",
    question:
      "Which chart should show generalization: loss alone, or a held-out evaluation opponent?",
  },
};

function setNarration(phase, details = null) {
  const content = NARRATION[phase] ?? NARRATION.observe;
  $("#lesson-step").textContent = content.label;
  $("#narration-title").textContent = content.title;
  $("#narration-copy").textContent = details?.copy ?? content.copy;
  $("#narration-equation").textContent =
    details?.equation ?? content.equation;
  $("#teacher-question").textContent =
    details?.question ?? content.question;
  for (const item of $$("[data-learning-step]")) {
    item.classList.toggle(
      "is-current",
      item.dataset.learningStep === phase,
    );
  }
}

function renderMetrics(checkpoint) {
  const metrics = checkpoint?.metrics ?? {};
  const latest = metrics.baseline;
  const initial = metrics.initialBaseline;
  const games = metrics.games ?? 0;
  const moves = metrics.moves ?? 0;
  const improvement =
    latest && initial
      ? latest.winRate - initial.winRate
      : Number.NaN;
  $("#metric-games").textContent = formatNumber(games);
  $("#metric-moves").textContent = formatNumber(moves);
  $("#metric-avg-length").textContent =
    `${Math.round(metrics.averageGameLength || 0)} moves / game`;
  $("#metric-win-rate").textContent = latest
    ? formatPercent(latest.winRate)
    : "—";
  $("#metric-win-sample").textContent = latest
    ? `${latest.wins} wins / ${latest.games} games`
    : "12 fixed-seed games";
  $("#metric-improvement").textContent = Number.isFinite(improvement)
    ? `${improvement >= 0 ? "+" : ""}${Math.round(improvement * 100)} pts`
    : "—";
  $("#metric-improvement-detail").textContent =
    initial && latest
      ? `${formatPercent(initial.winRate)} → ${formatPercent(latest.winRate)}`
      : "waiting for a baseline";
  $("#metric-run-status").textContent = state.trainingRunning
    ? "network updating"
    : state.trainingSingleGame
      ? "one game in progress"
      : games
        ? "checkpoint ready"
        : "ready to learn";
}

function chartSetup(canvas) {
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(320, Math.round(rect.width || canvas.width));
  const height = Math.max(180, Math.round(rect.height || canvas.height));
  const dpr = window.devicePixelRatio || 1;
  canvas.width = width * dpr;
  canvas.height = height * dpr;
  const context = canvas.getContext("2d");
  context.setTransform(dpr, 0, 0, dpr, 0, 0);
  context.clearRect(0, 0, width, height);
  return { context, width, height };
}

function drawLineChart(canvas, series, options = {}) {
  const { context: ctx, width, height } = chartSetup(canvas);
  const padding = { top: 14, right: 18, bottom: 26, left: 42 };
  const plotWidth = width - padding.left - padding.right;
  const plotHeight = height - padding.top - padding.bottom;
  const values = series.flatMap((line) =>
    line.points.map((point) => point.y).filter(Number.isFinite),
  );
  let yMin = options.yMin ?? Math.min(...values, 0);
  let yMax = options.yMax ?? Math.max(...values, 1);
  if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) {
    yMin = 0;
    yMax = 1;
  }
  if (yMin === yMax) {
    yMin -= 1;
    yMax += 1;
  }
  const allX = series.flatMap((line) => line.points.map((point) => point.x));
  const xMin = options.xMin ?? Math.min(...allX, 0);
  let xMax = options.xMax ?? Math.max(...allX, 1);
  if (xMax === xMin) xMax += 1;

  ctx.font = '8px "SFMono-Regular", monospace';
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let index = 0; index <= 4; index += 1) {
    const ratio = index / 4;
    const y = padding.top + ratio * plotHeight;
    const value = yMax - ratio * (yMax - yMin);
    ctx.strokeStyle = "#e4dfd5";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padding.left, y);
    ctx.lineTo(width - padding.right, y);
    ctx.stroke();
    ctx.fillStyle = "#78827c";
    ctx.fillText(
      options.percent ? `${Math.round(value * 100)}%` : value.toFixed(2),
      padding.left - 7,
      y,
    );
  }

  if (options.reference !== undefined) {
    const ratio = (yMax - options.reference) / (yMax - yMin);
    const y = padding.top + ratio * plotHeight;
    ctx.setLineDash([4, 5]);
    ctx.strokeStyle = "#9fa8a2";
    ctx.beginPath();
    ctx.moveTo(padding.left, y);
    ctx.lineTo(width - padding.right, y);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  for (const line of series) {
    if (line.points.length === 0) continue;
    ctx.strokeStyle = line.color;
    ctx.lineWidth = 2.2;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.beginPath();
    line.points.forEach((point, index) => {
      const x =
        padding.left +
        ((point.x - xMin) / Math.max(1, xMax - xMin)) * plotWidth;
      const y =
        padding.top +
        ((yMax - point.y) / (yMax - yMin)) * plotHeight;
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    if (line.fill) {
      const lastX =
        padding.left +
        ((line.points.at(-1).x - xMin) /
          Math.max(1, xMax - xMin)) *
          plotWidth;
      const firstX =
        padding.left +
        ((line.points[0].x - xMin) / Math.max(1, xMax - xMin)) *
          plotWidth;
      ctx.lineTo(lastX, padding.top + plotHeight);
      ctx.lineTo(firstX, padding.top + plotHeight);
      ctx.closePath();
      ctx.fillStyle = line.fill;
      ctx.fill();
      ctx.strokeStyle = line.color;
      ctx.beginPath();
      line.points.forEach((point, index) => {
        const x =
          padding.left +
          ((point.x - xMin) / Math.max(1, xMax - xMin)) * plotWidth;
        const y =
          padding.top +
          ((yMax - point.y) / (yMax - yMin)) * plotHeight;
        if (index === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    } else {
      ctx.stroke();
    }

    const point = line.points.at(-1);
    const pointX =
      padding.left +
      ((point.x - xMin) / Math.max(1, xMax - xMin)) * plotWidth;
    const pointY =
      padding.top + ((yMax - point.y) / (yMax - yMin)) * plotHeight;
    ctx.fillStyle = line.color;
    ctx.beginPath();
    ctx.arc(pointX, pointY, 3.5, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.fillStyle = "#78827c";
  ctx.textAlign = "left";
  ctx.textBaseline = "bottom";
  ctx.fillText(`${Math.round(xMin)}`, padding.left, height - 4);
  ctx.textAlign = "right";
  ctx.fillText(
    `${Math.round(xMax)} games`,
    width - padding.right,
    height - 4,
  );
}

function renderTrainingCharts(checkpoint) {
  if ($("#training-view").hidden) return;
  const history = checkpoint?.history ?? [];
  const policy = history.map((game) => ({
    x: game.game,
    y: Number(game.policyLoss),
  }));
  const value = history.map((game) => ({
    x: game.game,
    y: Number(game.valueLoss),
  }));
  drawLineChart(
    $("#loss-chart"),
    [
      { color: "#ef764d", points: policy },
      { color: "#7fa38a", points: value },
    ],
  );

  const rewardHistory = history.slice(-40);
  const rewardBars = $("#reward-bars");
  rewardBars.innerHTML = rewardHistory
    .map((game) => {
      const reward = game.winner === BLACK ? 1 : -1;
      return (
        `<span class="reward-bar-slot ${reward > 0 ? "is-positive" : "is-negative"}" ` +
        `title="Game ${game.game}: Black reward ${reward > 0 ? "+1" : "−1"}">` +
        `<span></span></span>`
      );
    })
    .join("");
  rewardBars.setAttribute(
    "aria-label",
    rewardHistory.length
      ? `Terminal Black-perspective reward for the latest ${rewardHistory.length} self-play games: plus one for Black wins and minus one for White wins.`
      : "No terminal rewards recorded yet.",
  );

  const evaluations = [];
  if (checkpoint?.metrics.initialBaseline) {
    evaluations.push({
      x: 0,
      y: checkpoint.metrics.initialBaseline.winRate,
    });
  }
  for (const game of history) {
    if (Number.isFinite(game.winRate)) {
      evaluations.push({ x: game.game, y: game.winRate });
    }
  }
  if (
    checkpoint?.metrics.baseline &&
    evaluations.at(-1)?.x !== checkpoint.metrics.games
  ) {
    evaluations.push({
      x: checkpoint.metrics.games,
      y: checkpoint.metrics.baseline.winRate,
    });
  }
  drawLineChart(
    $("#win-chart"),
    [
      {
        color: "#ef764d",
        fill: "rgba(239, 118, 77, 0.1)",
        points: evaluations,
      },
    ],
    { yMin: 0, yMax: 1, reference: 0.5, percent: true },
  );
}

function renderRecentGames(checkpoint) {
  const history = (checkpoint?.history ?? []).slice(-8).reverse();
  $("#recent-game-count").textContent =
    `${formatNumber(checkpoint?.history.length ?? 0)} recorded`;
  $("#recent-games-body").innerHTML =
    history.length === 0
      ? '<tr><td class="empty-row" colspan="5">No completed self-play games yet.</td></tr>'
      : history
          .map(
            (game) =>
              `<tr>` +
              `<td>#${game.game}</td>` +
              `<td><span class="winner-chip"><i class="stone-dot ${game.winner === BLACK ? "black-dot" : "white-dot"}"></i>${colorName(game.winner)}</span></td>` +
              `<td>${game.moves}</td>` +
              `<td>${Number(game.policyLoss).toFixed(3)}</td>` +
              `<td>${Number(game.valueLoss).toFixed(3)}</td>` +
              `</tr>`,
          )
          .join("");
}

function renderModelFacts(checkpoint) {
  const summary = modelSummary(state.model);
  $("#model-architecture").textContent =
    `${summary.inputSize} → ${summary.hiddenSize} → ${summary.actionSize} + 1`;
  $("#model-parameter-count").textContent = formatNumber(summary.parameters);
  const games = checkpoint?.metrics.games ?? 0;
  $("#model-checkpoint-label").textContent =
    games > 0 ? `game ${games} · seed ${checkpoint.seed}` : "fresh · seed 2026";
  $("#policy-model-games").textContent = `${games} games`;
  $("#header-model-state").textContent =
    `${games}-game model · ${state.trainingRunning ? "training" : "ready"}`;
}

function renderTrainingAll() {
  renderMetrics(state.checkpoint);
  renderRecentGames(state.checkpoint);
  renderModelFacts(state.checkpoint);
  renderTrainingBoard(state.trainingLastStep);
  renderNetworkDiagram();
  renderTrainingCharts(state.checkpoint);
}

function persistCheckpoint(checkpoint) {
  try {
    localStorage.setItem(CHECKPOINT_KEY, JSON.stringify(checkpoint));
  } catch (error) {
    showToast(`Checkpoint could not be saved locally: ${error.message}`);
  }
}

function readLocalCheckpoint() {
  try {
    const stored = localStorage.getItem(CHECKPOINT_KEY);
    return stored ? JSON.parse(stored) : null;
  } catch (error) {
    showToast(`Stored checkpoint could not be read: ${error.message}`);
    return null;
  }
}

function readLocalSettings() {
  try {
    const stored = localStorage.getItem(SETTINGS_KEY);
    return stored ? JSON.parse(stored) : {};
  } catch (error) {
    showToast(`Saved settings could not be read: ${error.message}`);
    return {};
  }
}

function persistSettings() {
  try {
    localStorage.setItem(
      SETTINGS_KEY,
      JSON.stringify({
        humanColor: state.humanColor,
        speed: $("#training-speed").value,
      }),
    );
  } catch (error) {
    showToast(`Settings could not be saved locally: ${error.message}`);
  }
}

async function fetchDemoCheckpoint() {
  const response = await fetch("./demo/checkpoint.json", {
    cache: "no-store",
  });
  if (!response.ok) {
    throw new Error(`Demo checkpoint returned ${response.status}.`);
  }
  return response.json();
}

function applyCheckpoint(checkpoint, { persist = true } = {}) {
  const model = PolicyValueNetwork.fromJSON(checkpoint.model);
  state.checkpoint = checkpoint;
  state.model = model;
  state.lastComputerDecision = null;
  if (persist) persistCheckpoint(checkpoint);
  renderTrainingAll();
  renderPlay();
}

function setTrainingRunning(running, single = false) {
  state.trainingRunning = running;
  state.trainingSingleGame = single;
  $("#start-training-button").disabled = running || single;
  $("#pause-training-button").disabled = !running;
  $("#step-game-button").disabled = running || single;
  const indicator = $("#training-live-indicator");
  indicator.classList.toggle("is-running", running || single);
  indicator.lastChild.textContent = running
    ? " learning"
    : single
      ? " one game"
      : " idle";
  renderMetrics(state.checkpoint);
  renderModelFacts(state.checkpoint);
}

function handleWorkerMessage(event) {
  const message = event.data;
  if (message.type === "ready") {
    applyCheckpoint(message.checkpoint);
    setTrainingRunning(false);
    setNarration("observe");
    showToast(
      `Loaded a ${message.checkpoint.metrics.games}-game checkpoint (seed ${message.checkpoint.seed}).`,
      2800,
    );
  }
  if (message.type === "paused" || message.type === "checkpoint") {
    if (message.checkpoint) applyCheckpoint(message.checkpoint);
    setTrainingRunning(false);
  }
  if (message.type === "phase") {
    clearTimeout(trainingPhaseTimer);
    setNarration("observe");
  }
  if (message.type === "move") {
    const step = message.step;
    state.trainingLastStep = {
      ...step,
      prediction: {
        input: null,
        hidden: step.hidden,
        probabilities: step.probabilities,
        logits: step.probabilities,
        value: step.value,
      },
    };
    renderTrainingBoard(state.trainingLastStep);
    renderNetworkDiagram();
    setNarration("choose", {
      copy:
        `At move ${step.moveNumber}, the legal policy sampled ${step.point}. ` +
        `Its value head estimated ${formatSigned(step.value)} before the move.`,
      equation:
        `${step.point} chosen from ${step.candidates.length} visible top candidates`,
      question:
        "Is a low-probability move an error, or a necessary exploration attempt?",
    });
    clearTimeout(trainingPhaseTimer);
    trainingPhaseTimer = setTimeout(() => {
      if (
        state.trainingLastStep?.number === step.number &&
        state.trainingLastStep?.moveNumber === step.moveNumber
      ) {
        setNarration("play", {
          copy:
            `${step.beforePlayer === BLACK ? "Black" : "White"} played ${step.point}. ` +
            "Captures and liberties were updated; the resulting board is now the next network input.",
          equation: `${step.point} applied → the next position is ready`,
          question:
            "Which move features can change for points far away from the new stone?",
        });
      }
    }, 18);
  }
  if (message.type === "reward") {
    clearTimeout(trainingPhaseTimer);
    const step = message.step;
    state.trainingLastStep = {
      ...step,
      prediction: {
        input: null,
        hidden: step.hidden,
        probabilities: step.probabilities,
        logits: step.probabilities,
        value: step.value,
      },
    };
    renderTrainingBoard(state.trainingLastStep);
    renderNetworkDiagram();
    const winner = colorName(step.score.winner);
    setNarration("reward", {
      copy:
        `${winner} scored ${Math.abs(step.score.margin).toFixed(1)} points more. ` +
        "That terminal result is attached to every stored action from each player’s perspective.",
      equation:
        `${winner} receives +1 · opponent receives −1 · ${step.moveNumber} training positions`,
      question:
        "Why can assigning the same final reward to every action be noisy?",
    });
  }
  if (message.type === "update") {
    clearTimeout(trainingPhaseTimer);
    applyCheckpoint(message.checkpoint);
    setNarration("update", {
      copy:
        `Game ${message.result.game} changed the weights. Policy loss was ` +
        `${message.result.policyLoss.toFixed(3)}, value loss ${message.result.valueLoss.toFixed(3)}, ` +
        `and the clipped gradient norm was ${message.gradient.toFixed(3)}.`,
      equation:
        `∇ norm ${message.gradient.toFixed(3)} → W ← W − η∇L`,
      question:
        "If loss falls but evaluation does not improve, what might the model be learning?",
    });
    if (message.evaluation) {
      showToast(
        `Evaluation: ${formatPercent(message.evaluation.winRate)} win rate against the random baseline.`,
        4200,
      );
    }
    setTrainingRunning(
      Boolean(message.running),
      state.trainingSingleGame,
    );
  }
  if (message.type === "idle") {
    setTrainingRunning(false);
    showToast(message.message);
  }
  if (message.type === "error") {
    setTrainingRunning(false);
    showToast(`Training worker error: ${message.message}`, 6000);
  }
}

async function initializeTraining() {
  let checkpoint = readLocalCheckpoint();
  if (!checkpoint) {
    try {
      checkpoint = await fetchDemoCheckpoint();
    } catch (error) {
      console.warn("GoLab demo checkpoint unavailable:", error);
      showToast(
        "No demo checkpoint found yet; the network will begin from a fresh seed.",
      );
    }
  }
  if (checkpoint) {
    try {
      applyCheckpoint(checkpoint, { persist: false });
    } catch (error) {
      showToast(`Checkpoint ignored: ${error.message}`, 5200);
      checkpoint = null;
    }
  }
  state.worker = new Worker("./src/training-worker.js", { type: "module" });
  state.worker.addEventListener("message", handleWorkerMessage);
  state.worker.addEventListener("error", (event) => {
    showToast(`Training worker could not start: ${event.message}`, 6000);
  });
  state.worker.postMessage({
    type: "init",
    checkpoint,
    seed: 2026,
    speed: $("#training-speed").value,
  });
}

function exportCheckpoint() {
  if (!state.checkpoint) {
    showToast("There is no checkpoint to export yet.");
    return;
  }
  const blob = new Blob(
    [`${JSON.stringify(state.checkpoint, null, 2)}\n`],
    { type: "application/json" },
  );
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download =
    `golab-seed-${state.checkpoint.seed}-game-${state.checkpoint.metrics.games}.json`;
  document.body.append(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
  showToast("Checkpoint exported as JSON.");
}

async function loadDemo() {
  try {
    const checkpoint = await fetchDemoCheckpoint();
    PolicyValueNetwork.fromJSON(checkpoint.model);
    state.trainingLastStep = null;
    state.worker.postMessage({ type: "load", checkpoint });
    setNarration("observe");
  } catch (error) {
    showToast(`Demo checkpoint could not be loaded: ${error.message}`, 5200);
  }
}

function bindControls() {
  for (const tab of $$(".view-tab")) {
    tab.addEventListener("click", () => setView(tab.dataset.view));
  }
  $(".brand").addEventListener("click", (event) => {
    event.preventDefault();
    setView("play");
  });
  $("[data-open-training]").addEventListener("click", () =>
    setView("training"),
  );
  $("#new-game-button").addEventListener("click", newGame);
  $("#undo-button").addEventListener("click", undoTurn);
  $("#pass-button").addEventListener("click", () => playHumanMove(PASS));
  $("#hint-button").addEventListener("click", explainCurrentPosition);
  for (const option of $$(".color-option")) {
    option.addEventListener("click", () => {
      state.humanColor = Number(option.dataset.humanColor);
      for (const peer of $$(".color-option")) {
        const selected = peer === option;
        peer.classList.toggle("is-selected", selected);
        peer.setAttribute("aria-checked", selected ? "true" : "false");
      }
      persistSettings();
      newGame();
    });
  }

  $("#start-training-button").addEventListener("click", () => {
    setTrainingRunning(true);
    state.worker?.postMessage({ type: "start" });
  });
  $("#pause-training-button").addEventListener("click", () => {
    state.worker?.postMessage({ type: "pause" });
    setTrainingRunning(false);
  });
  $("#step-game-button").addEventListener("click", () => {
    setTrainingRunning(false, true);
    state.worker?.postMessage({ type: "step-game" });
  });
  $("#training-speed").addEventListener("change", (event) => {
    state.worker?.postMessage({
      type: "set-speed",
      speed: event.target.value,
    });
    persistSettings();
  });
  $("#reset-training-button").addEventListener("click", () => {
    const seed = Number($("#training-seed").value);
    if (!Number.isInteger(seed)) {
      showToast("Enter an integer seed before resetting.");
      return;
    }
    if (
      !window.confirm(
        "Reset the neural network and erase the current browser checkpoint?",
      )
    ) {
      return;
    }
    state.trainingLastStep = null;
    state.worker?.postMessage({ type: "reset", seed });
    setTrainingRunning(false);
  });
  $("#load-demo-button").addEventListener("click", loadDemo);
  $("#export-checkpoint-button").addEventListener("click", exportCheckpoint);
  window.addEventListener("resize", () =>
    renderTrainingCharts(state.checkpoint),
  );
}

function initialize() {
  buildBoards();
  const settings = readLocalSettings();
  if (settings.humanColor === WHITE || settings.humanColor === BLACK) {
    state.humanColor = settings.humanColor;
  }
  for (const option of $$(".color-option")) {
    const selected =
      Number(option.dataset.humanColor) === state.humanColor;
    option.classList.toggle("is-selected", selected);
    option.setAttribute("aria-checked", selected ? "true" : "false");
  }
  if (["slow", "normal", "fast", "turbo"].includes(settings.speed)) {
    $("#training-speed").value = settings.speed;
  }
  bindControls();
  renderTrainingAll();
  setNarration("observe");
  if (window.location.hash === "#train") setView("training");
  if (state.humanColor === WHITE) startComputerMove();
  else renderPlay();
  initializeTraining();
}

initialize();
