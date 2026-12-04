import {
  BLACK,
  WHITE,
  applyMove,
  createGame,
  formatPoint,
  getLegalActions,
  getLegalMask,
  isGameOver,
  scoreGame,
} from "./go-engine.js";
import {
  PolicyValueNetwork,
  encodePosition,
  sampleAction,
  topActions,
} from "./neural-model.js";
import { SeededRandom } from "./random.js";

export const DEFAULT_TRAINING_OPTIONS = Object.freeze({
  maxMoves: 130,
  evaluationGames: 12,
  evaluationEvery: 10,
  explorationTemperature: 1.15,
});

export function createTrainingSession({
  model = new PolicyValueNetwork(),
  seed = 2026,
  maxMoves = DEFAULT_TRAINING_OPTIONS.maxMoves,
} = {}) {
  return {
    model,
    random: new SeededRandom(seed),
    seed: seed >>> 0,
    maxMoves,
    metrics: {
      games: 0,
      moves: 0,
      policyLoss: 0,
      valueLoss: 0,
      averageGameLength: 0,
      baseline: null,
      initialBaseline: null,
    },
    history: [],
    activeGame: null,
  };
}

export function beginSelfPlay(session) {
  session.activeGame = {
    game: createGame(session.model.boardSize),
    trajectory: [],
    number: session.metrics.games + 1,
  };
  return session.activeGame;
}

export function advanceSelfPlay(session) {
  if (!session.activeGame) beginSelfPlay(session);
  const activeGame = session.activeGame;
  const before = activeGame.game;
  const legalMask = getLegalMask(before);
  const observation = encodePosition(before, legalMask);
  const prediction = session.model.forward(
    observation,
    legalMask,
    DEFAULT_TRAINING_OPTIONS.explorationTemperature,
  );
  const action = sampleAction(prediction.probabilities, session.random);

  activeGame.trajectory.push({
    observation,
    mask: legalMask,
    action,
    player: before.currentPlayer,
    temperature: DEFAULT_TRAINING_OPTIONS.explorationTemperature,
  });
  const after = applyMove(before, action);
  activeGame.game = after;

  return {
    number: activeGame.number,
    board: new Uint8Array(after.board),
    beforePlayer: before.currentPlayer,
    action,
    point: formatPoint(action, after.size),
    value: prediction.value,
    candidates: topActions(prediction, 5),
    probabilities: prediction.probabilities,
    hidden: prediction.hidden,
    moveNumber: after.moveNumber,
    done: isGameOver(after, session.maxMoves),
    score: isGameOver(after, session.maxMoves)
      ? scoreGame(after)
      : null,
  };
}

export function finishSelfPlay(session, options = {}) {
  if (!session.activeGame) {
    throw new Error("There is no active self-play game to finish.");
  }

  const { game, trajectory, number } = session.activeGame;
  const score = scoreGame(game);
  const rewardedTrajectory = trajectory.map((record) => ({
    ...record,
    reward: record.player === score.winner ? 1 : -1,
  }));
  const update = session.model.train(rewardedTrajectory, options);
  session.metrics.games = number;
  session.metrics.moves += game.moveNumber;
  session.metrics.policyLoss = update.policyLoss;
  session.metrics.valueLoss = update.valueLoss;
  session.metrics.averageGameLength =
    session.metrics.moves / session.metrics.games;
  const result = {
    game: number,
    moves: game.moveNumber,
    winner: score.winner,
    margin: score.margin,
    policyLoss: update.policyLoss,
    valueLoss: update.valueLoss,
    gradientNorm: update.gradientNorm,
  };
  session.history.push(result);
  if (session.history.length > 250) session.history.shift();
  session.activeGame = null;
  return { result, score, update };
}

export function playRandomMove(game, random) {
  return applyMove(game, random.choose(getLegalActions(game)));
}

export function playEvaluationGame(
  model,
  random,
  modelPlayer = BLACK,
  { maxMoves = DEFAULT_TRAINING_OPTIONS.maxMoves } = {},
) {
  let game = createGame(model.boardSize);
  while (!isGameOver(game, maxMoves)) {
    if (game.currentPlayer === modelPlayer) {
      const mask = getLegalMask(game);
      const prediction = model.predict(game, mask, 0.75);
      game = applyMove(game, sampleAction(prediction.probabilities, random));
    } else {
      game = playRandomMove(game, random);
    }
  }
  const score = scoreGame(game);
  return {
    winner: score.winner,
    modelWon: score.winner === modelPlayer,
    margin: score.margin * (modelPlayer === BLACK ? 1 : -1),
    moves: game.moveNumber,
  };
}

export function evaluateModel(
  model,
  {
    games = DEFAULT_TRAINING_OPTIONS.evaluationGames,
    seed = 83091,
    maxMoves = DEFAULT_TRAINING_OPTIONS.maxMoves,
  } = {},
) {
  const random = new SeededRandom(seed);
  const results = [];
  for (let index = 0; index < games; index += 1) {
    const modelPlayer = index % 2 === 0 ? BLACK : WHITE;
    results.push(
      playEvaluationGame(model, random, modelPlayer, { maxMoves }),
    );
  }
  const wins = results.filter((game) => game.modelWon).length;
  return {
    games,
    wins,
    losses: games - wins,
    winRate: wins / games,
    averageMargin:
      results.reduce((sum, game) => sum + game.margin, 0) / games,
    results,
  };
}

export function snapshotTrainingSession(session) {
  return {
    version: 1,
    createdAt: new Date().toISOString(),
    seed: session.seed,
    randomState: session.random.toJSON(),
    model: session.model.toJSON(),
    metrics: { ...session.metrics },
    history: session.history.slice(-250),
  };
}

export function restoreTrainingSession(checkpoint) {
  if (!checkpoint || checkpoint.version !== 1) {
    throw new Error("This training checkpoint version is not supported.");
  }
  const model = PolicyValueNetwork.fromJSON(checkpoint.model);
  const session = createTrainingSession({
    model,
    seed: checkpoint.seed,
  });
  session.random = SeededRandom.fromJSON(checkpoint.randomState);
  session.metrics = {
    ...session.metrics,
    ...checkpoint.metrics,
  };
  session.history = Array.isArray(checkpoint.history)
    ? checkpoint.history
    : [];
  return session;
}
