import { mkdir, writeFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";

import {
  DEFAULT_TRAINING_OPTIONS,
  advanceSelfPlay,
  createTrainingSession,
  evaluateModel,
  finishSelfPlay,
  snapshotTrainingSession,
} from "../src/trainer.js";

function readOption(name, fallback) {
  const index = process.argv.indexOf(`--${name}`);
  if (index === -1) return fallback;
  return process.argv[index + 1] ?? fallback;
}

const games = Number(readOption("games", 40));
const seed = Number(readOption("seed", 2026));
const output = resolve(readOption("output", "demo/checkpoint.json"));

if (!Number.isInteger(games) || games < 1 || games > 5000) {
  throw new Error("--games must be an integer from 1 to 5000.");
}
if (!Number.isInteger(seed)) {
  throw new Error("--seed must be an integer.");
}

const session = createTrainingSession({ seed });
session.metrics.baseline = evaluateModel(session.model, {
  games: DEFAULT_TRAINING_OPTIONS.evaluationGames,
  seed: 83091,
});
session.metrics.initialBaseline = session.metrics.baseline;
console.log(
  `Initial baseline: ${(session.metrics.baseline.winRate * 100).toFixed(0)}%`,
);

for (let completed = 0; completed < games; completed += 1) {
  while (true) {
    const step = advanceSelfPlay(session);
    if (step.done) break;
  }
  const { result } = finishSelfPlay(session);

  if (
    session.metrics.games % DEFAULT_TRAINING_OPTIONS.evaluationEvery === 0 ||
    session.metrics.games === games
  ) {
    const evaluation = evaluateModel(session.model, {
      games: DEFAULT_TRAINING_OPTIONS.evaluationGames,
      seed: 83091 + session.metrics.games,
    });
    session.metrics.baseline = evaluation;
    session.history.at(-1).winRate = evaluation.winRate;
  }

  if (
    session.metrics.games === 1 ||
    session.metrics.games % 5 === 0 ||
    session.metrics.games === games
  ) {
    console.log(
      `game=${session.metrics.games} moves=${result.moves} ` +
        `policy=${result.policyLoss.toFixed(3)} ` +
        `value=${result.valueLoss.toFixed(3)}`,
    );
  }
}

await mkdir(dirname(output), { recursive: true });
await writeFile(
  output,
  `${JSON.stringify(snapshotTrainingSession(session), null, 2)}\n`,
);
console.log(`Checkpoint written to ${output}`);
console.log(
  `Latest evaluation: ${(session.metrics.baseline.winRate * 100).toFixed(0)}% ` +
    `(${session.metrics.baseline.wins}/${session.metrics.baseline.games})`,
);
