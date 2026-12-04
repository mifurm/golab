export class SeededRandom {
  constructor(seed = Date.now()) {
    this.state = this.normalizeSeed(seed);
  }

  normalizeSeed(seed) {
    const value = Number(seed) >>> 0;
    return value === 0 ? 0x6d2b79f5 : value;
  }

  next() {
    let value = this.state >>> 0;
    value ^= value << 13;
    value ^= value >>> 17;
    value ^= value << 5;
    this.state = value >>> 0;
    return this.state / 4294967296;
  }

  int(max) {
    return Math.floor(this.next() * max);
  }

  choose(values) {
    return values[this.int(values.length)];
  }

  sample(probabilities) {
    const target = this.next();
    let cumulative = 0;
    for (let index = 0; index < probabilities.length; index += 1) {
      cumulative += probabilities[index];
      if (target <= cumulative) return index;
    }
    return probabilities.length - 1;
  }

  toJSON() {
    return this.state;
  }

  static fromJSON(state) {
    const random = new SeededRandom(state);
    random.state = random.normalizeSeed(state);
    return random;
  }
}
