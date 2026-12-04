import {
  BLACK,
  EMPTY,
  WHITE,
  findGroup,
} from "./go-engine.js";

const MODEL_VERSION = 1;
const CELL_FEATURES = 5;
const GLOBAL_FEATURES = 4;

function relu(value) {
  return value > 0 ? value : 0;
}

function clamp(value, low, high) {
  return Math.min(high, Math.max(low, value));
}

function softmaxWithMask(logits, mask, temperature = 1) {
  const probabilities = new Float64Array(logits.length);
  let maximum = -Infinity;
  const safeTemperature = Math.max(temperature, 1e-6);

  for (let index = 0; index < logits.length; index += 1) {
    if (mask[index] && logits[index] / safeTemperature > maximum) {
      maximum = logits[index] / safeTemperature;
    }
  }

  let sum = 0;
  for (let index = 0; index < logits.length; index += 1) {
    if (!mask[index]) continue;
    const value = Math.exp(logits[index] / safeTemperature - maximum);
    probabilities[index] = value;
    sum += value;
  }

  if (sum === 0) {
    const legalCount = mask.reduce(
      (count, value) => count + (value ? 1 : 0),
      0,
    );
    for (let index = 0; index < probabilities.length; index += 1) {
      if (mask[index]) probabilities[index] = 1 / legalCount;
    }
    return probabilities;
  }

  for (let index = 0; index < probabilities.length; index += 1) {
    probabilities[index] /= sum;
  }
  return probabilities;
}

function fillRandom(array, random, limit) {
  for (let index = 0; index < array.length; index += 1) {
    array[index] = (random.next() * 2 - 1) * limit;
  }
}

export function encodePosition(game, legalMask) {
  const pointCount = game.board.length;
  const values = new Float64Array(
    pointCount * CELL_FEATURES + GLOBAL_FEATURES,
  );
  const ownLiberties = new Float64Array(pointCount);
  const opponentVulnerability = new Float64Array(pointCount);
  const visited = new Uint8Array(pointCount);
  const player = game.currentPlayer;
  const opponent = player === BLACK ? WHITE : BLACK;

  for (let point = 0; point < pointCount; point += 1) {
    const stone = game.board[point];
    if (stone === EMPTY || visited[point]) continue;

    const group = findGroup(game.board, point, game.size);
    for (const member of group.stones) visited[member] = 1;
    const liberty = Math.min(group.liberties.size, 8) / 8;

    for (const member of group.stones) {
      if (stone === player) {
        ownLiberties[member] = liberty;
      } else {
        opponentVulnerability[member] = 1 - liberty;
      }
    }
  }

  for (let point = 0; point < pointCount; point += 1) {
    const offset = point * CELL_FEATURES;
    const stone = game.board[point];
    values[offset] = stone === player ? 1 : 0;
    values[offset + 1] = stone === opponent ? 1 : 0;
    values[offset + 2] = ownLiberties[point];
    values[offset + 3] = opponentVulnerability[point];
    values[offset + 4] = legalMask?.[point] ? 1 : 0;
  }

  const occupied = game.board.reduce(
    (count, stone) => count + (stone === EMPTY ? 0 : 1),
    0,
  );
  const globalOffset = pointCount * CELL_FEATURES;
  const captureDifference =
    game.captures[player] - game.captures[opponent];
  values[globalOffset] = occupied / pointCount;
  values[globalOffset + 1] = clamp(
    Math.tanh(game.moveNumber / Math.max(pointCount, 1)),
    0,
    1,
  );
  values[globalOffset + 2] = clamp(captureDifference / 8, -1, 1);
  values[globalOffset + 3] = game.lastMove?.pass ? 1 : 0;

  return values;
}

export class PolicyValueNetwork {
  constructor({
    boardSize = 9,
    hiddenSize = 24,
    seed = 2026,
  } = {}) {
    this.version = MODEL_VERSION;
    this.boardSize = boardSize;
    this.actionSize = boardSize * boardSize + 1;
    this.hiddenSize = hiddenSize;
    this.inputSize =
      boardSize * boardSize * CELL_FEATURES + GLOBAL_FEATURES;
    this.seed = seed >>> 0;
    this.trainingSteps = 0;

    this.inputWeights = new Float64Array(
      this.hiddenSize * this.inputSize,
    );
    this.hiddenBias = new Float64Array(this.hiddenSize);
    this.policyWeights = new Float64Array(
      this.actionSize * this.hiddenSize,
    );
    this.policyBias = new Float64Array(this.actionSize);
    this.valueWeights = new Float64Array(this.hiddenSize);
    this.valueBias = 0;

    let state = this.seed || 0x6d2b79f5;
    const random = {
      next() {
        state ^= state << 13;
        state ^= state >>> 17;
        state ^= state << 5;
        state >>>= 0;
        return state / 4294967296;
      },
    };

    fillRandom(
      this.inputWeights,
      random,
      Math.sqrt(6 / (this.inputSize + this.hiddenSize)),
    );
    fillRandom(
      this.policyWeights,
      random,
      Math.sqrt(6 / (this.hiddenSize + this.actionSize)),
    );
    fillRandom(
      this.valueWeights,
      random,
      Math.sqrt(6 / (this.hiddenSize + 1)),
    );
  }

  forward(input, mask, temperature = 1) {
    if (input.length !== this.inputSize) {
      throw new Error(
        `Expected ${this.inputSize} input features, received ${input.length}.`,
      );
    }
    if (mask.length !== this.actionSize) {
      throw new Error(
        `Expected ${this.actionSize} action flags, received ${mask.length}.`,
      );
    }

    const hidden = new Float64Array(this.hiddenSize);
    for (let hiddenIndex = 0; hiddenIndex < this.hiddenSize; hiddenIndex += 1) {
      let sum = this.hiddenBias[hiddenIndex];
      const offset = hiddenIndex * this.inputSize;
      for (let inputIndex = 0; inputIndex < this.inputSize; inputIndex += 1) {
        sum +=
          this.inputWeights[offset + inputIndex] * input[inputIndex];
      }
      hidden[hiddenIndex] = relu(sum);
    }

    const logits = new Float64Array(this.actionSize);
    for (let action = 0; action < this.actionSize; action += 1) {
      let sum = this.policyBias[action];
      const offset = action * this.hiddenSize;
      for (
        let hiddenIndex = 0;
        hiddenIndex < this.hiddenSize;
        hiddenIndex += 1
      ) {
        sum +=
          this.policyWeights[offset + hiddenIndex] *
          hidden[hiddenIndex];
      }
      logits[action] = sum;
    }

    let valueLogit = this.valueBias;
    for (
      let hiddenIndex = 0;
      hiddenIndex < this.hiddenSize;
      hiddenIndex += 1
    ) {
      valueLogit +=
        this.valueWeights[hiddenIndex] * hidden[hiddenIndex];
    }

    return {
      input,
      hidden,
      logits,
      probabilities: softmaxWithMask(logits, mask, temperature),
      value: Math.tanh(valueLogit),
    };
  }

  train(records, {
    learningRate = 0.035,
    valueWeight = 0.55,
    gradientClip = 4,
  } = {}) {
    if (records.length === 0) {
      return {
        policyLoss: 0,
        valueLoss: 0,
        gradientNorm: 0,
        samples: 0,
      };
    }

    const inputGradient = new Float64Array(this.inputWeights.length);
    const hiddenBiasGradient = new Float64Array(this.hiddenBias.length);
    const policyGradient = new Float64Array(this.policyWeights.length);
    const policyBiasGradient = new Float64Array(this.policyBias.length);
    const valueGradient = new Float64Array(this.valueWeights.length);
    let valueBiasGradient = 0;
    let policyLoss = 0;
    let valueLoss = 0;
    const scale = 1 / records.length;

    for (const record of records) {
      const prediction = this.forward(
        record.observation,
        record.mask,
        record.temperature ?? 1,
      );
      const target = clamp(record.reward, -1, 1);
      const advantage = clamp(target - prediction.value, -2, 2);
      const selectedProbability = Math.max(
        prediction.probabilities[record.action],
        1e-8,
      );
      policyLoss += -advantage * Math.log(selectedProbability);
      valueLoss += 0.5 * (prediction.value - target) ** 2;

      const policyLogitGradient = new Float64Array(this.actionSize);
      for (let action = 0; action < this.actionSize; action += 1) {
        if (!record.mask[action]) continue;
        policyLogitGradient[action] =
          (advantage *
            prediction.probabilities[action] *
            scale);
      }
      policyLogitGradient[record.action] -= advantage * scale;

      const valueOutputGradient =
        valueWeight *
        (prediction.value - target) *
        (1 - prediction.value ** 2) *
        scale;
      const hiddenGradient = new Float64Array(this.hiddenSize);

      for (
        let hiddenIndex = 0;
        hiddenIndex < this.hiddenSize;
        hiddenIndex += 1
      ) {
        let derivative = 0;
        for (let action = 0; action < this.actionSize; action += 1) {
          const dLogit = policyLogitGradient[action];
          if (!dLogit) continue;
          const weightIndex =
            action * this.hiddenSize + hiddenIndex;
          policyGradient[weightIndex] +=
            dLogit * prediction.hidden[hiddenIndex];
        }
        valueGradient[hiddenIndex] +=
          valueOutputGradient * prediction.hidden[hiddenIndex];

        for (let action = 0; action < this.actionSize; action += 1) {
          derivative +=
            policyLogitGradient[action] *
            this.policyWeights[
              action * this.hiddenSize + hiddenIndex
            ];
        }
        derivative += valueOutputGradient * this.valueWeights[hiddenIndex];
        hiddenGradient[hiddenIndex] =
          prediction.hidden[hiddenIndex] > 0 ? derivative : 0;
      }

      for (let action = 0; action < this.actionSize; action += 1) {
        policyBiasGradient[action] += policyLogitGradient[action];
      }
      valueBiasGradient += valueOutputGradient;

      for (
        let hiddenIndex = 0;
        hiddenIndex < this.hiddenSize;
        hiddenIndex += 1
      ) {
        const dHidden = hiddenGradient[hiddenIndex];
        hiddenBiasGradient[hiddenIndex] += dHidden;
        const offset = hiddenIndex * this.inputSize;
        for (
          let inputIndex = 0;
          inputIndex < this.inputSize;
          inputIndex += 1
        ) {
          inputGradient[offset + inputIndex] +=
            dHidden * record.observation[inputIndex];
        }
      }
    }

    const gradients = [
      inputGradient,
      hiddenBiasGradient,
      policyGradient,
      policyBiasGradient,
      valueGradient,
    ];
    let squaredNorm = valueBiasGradient ** 2;
    for (const gradient of gradients) {
      for (const value of gradient) squaredNorm += value * value;
    }
    const gradientNorm = Math.sqrt(squaredNorm);
    const clip = gradientNorm > gradientClip
      ? gradientClip / gradientNorm
      : 1;

    const update = (weights, gradient) => {
      for (let index = 0; index < weights.length; index += 1) {
        weights[index] -= learningRate * gradient[index] * clip;
      }
    };
    update(this.inputWeights, inputGradient);
    update(this.hiddenBias, hiddenBiasGradient);
    update(this.policyWeights, policyGradient);
    update(this.policyBias, policyBiasGradient);
    update(this.valueWeights, valueGradient);
    this.valueBias -= learningRate * valueBiasGradient * clip;
    this.trainingSteps += 1;

    return {
      policyLoss: policyLoss / records.length,
      valueLoss: valueLoss / records.length,
      gradientNorm,
      samples: records.length,
    };
  }

  predict(game, legalMask, temperature = 1) {
    const observation = encodePosition(game, legalMask);
    return {
      ...this.forward(observation, legalMask, temperature),
      observation,
    };
  }

  toJSON() {
    return {
      version: this.version,
      boardSize: this.boardSize,
      hiddenSize: this.hiddenSize,
      seed: this.seed,
      trainingSteps: this.trainingSteps,
      inputWeights: Array.from(this.inputWeights),
      hiddenBias: Array.from(this.hiddenBias),
      policyWeights: Array.from(this.policyWeights),
      policyBias: Array.from(this.policyBias),
      valueWeights: Array.from(this.valueWeights),
      valueBias: this.valueBias,
    };
  }

  static fromJSON(data) {
    if (!data || data.version !== MODEL_VERSION) {
      throw new Error("This model checkpoint version is not supported.");
    }
    const model = new PolicyValueNetwork({
      boardSize: data.boardSize,
      hiddenSize: data.hiddenSize,
      seed: data.seed,
    });
    const copy = (target, values, label) => {
      if (!Array.isArray(values) || target.length !== values.length) {
        throw new Error(`Checkpoint field ${label} has the wrong size.`);
      }
      for (let index = 0; index < target.length; index += 1) {
        target[index] = Number(values[index]);
        if (!Number.isFinite(target[index])) {
          throw new Error(`Checkpoint field ${label} contains invalid data.`);
        }
      }
    };
    copy(model.inputWeights, data.inputWeights, "inputWeights");
    copy(model.hiddenBias, data.hiddenBias, "hiddenBias");
    copy(model.policyWeights, data.policyWeights, "policyWeights");
    copy(model.policyBias, data.policyBias, "policyBias");
    copy(model.valueWeights, data.valueWeights, "valueWeights");
    model.valueBias = Number(data.valueBias);
    model.trainingSteps = Number(data.trainingSteps) || 0;
    if (!Number.isFinite(model.valueBias)) {
      throw new Error("Checkpoint valueBias is invalid.");
    }
    return model;
  }
}

export function sampleAction(probabilities, random) {
  return random.sample(probabilities);
}

export function topActions(prediction, limit = 5) {
  return Array.from(
    prediction.probabilities,
    (probability, action) => ({
      action,
      probability,
      logit: prediction.logits[action],
    }),
  )
    .filter((item) => item.probability > 0)
    .sort((left, right) => right.probability - left.probability)
    .slice(0, limit);
}

export function modelSummary(model) {
  return {
    boardSize: model.boardSize,
    inputSize: model.inputSize,
    hiddenSize: model.hiddenSize,
    actionSize: model.actionSize,
    parameters:
      model.inputWeights.length +
      model.hiddenBias.length +
      model.policyWeights.length +
      model.policyBias.length +
      model.valueWeights.length +
      1,
    trainingSteps: model.trainingSteps,
  };
}

