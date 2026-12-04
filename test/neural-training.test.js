import test from "node:test";
import assert from "node:assert/strict";

import {
  BLACK,
  createGame,
  getLegalMask,
} from "../src/go-engine.js";
import {
  PolicyValueNetwork,
  encodePosition,
  topActions,
} from "../src/neural-model.js";
import { SeededRandom } from "../src/random.js";
import {
  advanceSelfPlay,
  createTrainingSession,
  finishSelfPlay,
  restoreTrainingSession,
  snapshotTrainingSession,
} from "../src/trainer.js";

test("policy probabilities contain only legal actions and sum to one", () => {
  const model = new PolicyValueNetwork({ hiddenSize: 8, seed: 41 });
  const game = createGame();
  game.board[0] = BLACK;
  const mask = getLegalMask(game);
  const prediction = model.predict(game, mask);
  const total = prediction.probabilities.reduce(
    (sum, value) => sum + value,
    0,
  );

  assert.ok(Math.abs(total - 1) < 1e-10);
  assert.equal(prediction.probabilities[0], 0);
  assert.ok(prediction.probabilities[81] > 0);
  assert.ok(prediction.value >= -1 && prediction.value <= 1);
  const top = topActions(prediction, 3);
  assert.equal(top.length, 3);
  assert.notEqual(top[0].action, 0);
  assert.ok(top[0].probability >= top[1].probability);
});

test("a training update changes model weights and reports finite losses", () => {
  const model = new PolicyValueNetwork({ hiddenSize: 8, seed: 99 });
  const game = createGame();
  const mask = getLegalMask(game);
  const observation = encodePosition(game, mask);
  const weightsBefore = Array.from(model.inputWeights);

  const update = model.train([
    {
      observation,
      mask,
      action: 40,
      reward: 1,
      temperature: 1,
    },
  ]);

  assert.notDeepEqual(Array.from(model.inputWeights), weightsBefore);
  assert.ok(Number.isFinite(update.policyLoss));
  assert.ok(Number.isFinite(update.valueLoss));
  assert.equal(update.samples, 1);
  assert.equal(model.trainingSteps, 1);
});

test("seeded self-play and checkpoint restoration are reproducible", () => {
  const sessionA = createTrainingSession({
    model: new PolicyValueNetwork({ hiddenSize: 8, seed: 17 }),
    seed: 17,
    maxMoves: 6,
  });
  const sessionB = createTrainingSession({
    model: new PolicyValueNetwork({ hiddenSize: 8, seed: 17 }),
    seed: 17,
    maxMoves: 6,
  });

  for (let move = 0; move < 6; move += 1) {
    const stepA = advanceSelfPlay(sessionA);
    const stepB = advanceSelfPlay(sessionB);
    assert.equal(stepA.action, stepB.action);
    assert.deepEqual(stepA.board, stepB.board);
  }
  finishSelfPlay(sessionA);
  finishSelfPlay(sessionB);

  const checkpoint = snapshotTrainingSession(sessionA);
  const restored = restoreTrainingSession(checkpoint);
  assert.equal(restored.metrics.games, sessionA.metrics.games);
  assert.deepEqual(
    Array.from(restored.model.inputWeights),
    Array.from(sessionA.model.inputWeights),
  );
  assert.equal(restored.random.state, sessionA.random.state);
});

test("seeded random samples return valid indexes", () => {
  const random = new SeededRandom(5);
  for (let index = 0; index < 100; index += 1) {
    const sample = random.sample(
      Float64Array.from([0, 0.25, 0.75]),
    );
    assert.ok(sample === 1 || sample === 2);
  }
});
