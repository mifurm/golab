import {
  DEFAULT_TRAINING_OPTIONS,
  advanceSelfPlay,
  createTrainingSession,
  evaluateModel,
  finishSelfPlay,
  restoreTrainingSession,
  snapshotTrainingSession,
} from "./trainer.js";

const SPEEDS = {
  slow: 110,
  normal: 38,
  fast: 8,
  turbo: 0,
};

let session = createTrainingSession();
let running = false;
let oneGame = false;
let pendingFinish = false;
let speed = "normal";
let timer = null;

function postCheckpoint(type = "checkpoint") {
  self.postMessage({
    type,
    checkpoint: snapshotTrainingSession(session),
    running,
  });
}

function scheduleTick() {
  clearTimeout(timer);
  timer = setTimeout(tick, SPEEDS[speed] ?? SPEEDS.normal);
}

function finishPendingGame() {
  const { result, score, update } = finishSelfPlay(session);
  const interval = DEFAULT_TRAINING_OPTIONS.evaluationEvery;
  let evaluation = null;

  if (session.metrics.games % interval === 0) {
    evaluation = evaluateModel(session.model, {
      games: DEFAULT_TRAINING_OPTIONS.evaluationGames,
      seed: 83091 + session.metrics.games,
    });
    session.metrics.baseline = evaluation;
    const historyEntry = session.history.at(-1);
    historyEntry.winRate = evaluation.winRate;
  }

  pendingFinish = false;
  postMessage({
    type: "update",
    phase: "update",
    result,
    score,
    gradient: update.gradientNorm,
    evaluation,
    checkpoint: snapshotTrainingSession(session),
    running,
  });
}

function tick() {
  if (!running && !oneGame) return;

  if (pendingFinish) {
    finishPendingGame();
    if (oneGame) {
      oneGame = false;
      postMessage({
        type: "idle",
        message: "One self-play game is complete.",
      });
      return;
    }
    scheduleTick();
    return;
  }

  if (!session.activeGame) {
    postMessage({
      type: "phase",
      phase: "observe",
      game: session.metrics.games + 1,
      message:
        "A fresh position is encoded from the current player’s perspective.",
    });
  }

  const step = advanceSelfPlay(session);
  if (step.done) {
    pendingFinish = true;
    postMessage({
      type: "reward",
      phase: "reward",
      step: {
        ...step,
        board: Array.from(step.board),
        probabilities: Array.from(step.probabilities),
        hidden: Array.from(step.hidden),
      },
    });
  } else {
    postMessage({
      type: "move",
      phase: "choose",
      step: {
        ...step,
        board: Array.from(step.board),
        probabilities: Array.from(step.probabilities),
        hidden: Array.from(step.hidden),
      },
    });
  }
  scheduleTick();
}

function start() {
  if (running) return;
  running = true;
  oneGame = false;
  scheduleTick();
}

function reset(seed = 2026) {
  clearTimeout(timer);
  running = false;
  oneGame = false;
  pendingFinish = false;
  session = createTrainingSession({ seed });
  const initialEvaluation = evaluateModel(session.model, {
    games: DEFAULT_TRAINING_OPTIONS.evaluationGames,
    seed: 83091,
  });
  session.metrics.baseline = initialEvaluation;
  session.metrics.initialBaseline = initialEvaluation;
  postCheckpoint("ready");
}

function stop() {
  running = false;
  clearTimeout(timer);
  postCheckpoint("paused");
}

self.onmessage = (event) => {
  const { type } = event.data ?? {};

  try {
    if (type === "init") {
      speed = SPEEDS[event.data.speed] !== undefined
        ? event.data.speed
        : "normal";
      if (event.data.checkpoint) {
        session = restoreTrainingSession(event.data.checkpoint);
        if (!session.metrics.baseline) {
          session.metrics.baseline = evaluateModel(session.model, {
            games: DEFAULT_TRAINING_OPTIONS.evaluationGames,
            seed: 83091,
          });
        }
        if (!session.metrics.initialBaseline) {
          session.metrics.initialBaseline = session.metrics.baseline;
        }
      } else {
        session = createTrainingSession({ seed: event.data.seed });
        session.metrics.baseline = evaluateModel(session.model, {
          games: DEFAULT_TRAINING_OPTIONS.evaluationGames,
          seed: 83091,
        });
        session.metrics.initialBaseline = session.metrics.baseline;
      }
      postCheckpoint("ready");
    }

    if (type === "start") start();
    if (type === "pause") stop();
    if (type === "step-game") {
      if (running) stop();
      oneGame = true;
      scheduleTick();
    }
    if (type === "set-speed") {
      speed = SPEEDS[event.data.speed] !== undefined
        ? event.data.speed
        : "normal";
      if (running || oneGame) scheduleTick();
    }
    if (type === "reset") reset(event.data.seed);
    if (type === "checkpoint") postCheckpoint();
    if (type === "load") {
      clearTimeout(timer);
      session = restoreTrainingSession(event.data.checkpoint);
      running = false;
      oneGame = false;
      pendingFinish = false;
      postCheckpoint("ready");
    }
  } catch (error) {
    self.postMessage({
      type: "error",
      message: error instanceof Error ? error.message : String(error),
    });
  }
};
