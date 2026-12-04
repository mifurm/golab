import test from "node:test";
import assert from "node:assert/strict";

import {
  BLACK,
  EMPTY,
  WHITE,
  applyMove,
  boardKey,
  createGame,
  getLegalActions,
  inspectMove,
  scoreGame,
} from "../src/go-engine.js";

function at(x, y, size) {
  return y * size + x;
}

test("alternating moves capture a surrounded stone", () => {
  let game = createGame(3);
  game.board[at(1, 1, 3)] = WHITE;
  game.board[at(0, 1, 3)] = BLACK;
  game.board[at(2, 1, 3)] = BLACK;
  game.board[at(1, 2, 3)] = BLACK;

  game = applyMove(game, at(1, 0, 3));

  assert.equal(game.board[at(1, 1, 3)], EMPTY);
  assert.equal(game.captures[BLACK], 1);
  assert.equal(game.currentPlayer, WHITE);
});

test("suicide is illegal even though the point is empty", () => {
  const game = createGame(3);
  game.board[at(0, 1, 3)] = WHITE;
  game.board[at(1, 0, 3)] = WHITE;

  assert.equal(inspectMove(game, at(0, 0, 3)).code, "SUICIDE");
  assert.throws(() => applyMove(game, at(0, 0, 3)), /liberties/);
});

test("capture may be legal when the placed group gains a liberty", () => {
  const game = createGame(3);
  game.board[at(0, 1, 3)] = WHITE;
  game.board[at(1, 0, 3)] = WHITE;
  game.board[at(0, 2, 3)] = BLACK;
  game.board[at(1, 1, 3)] = BLACK;

  const move = inspectMove(game, at(0, 0, 3));

  assert.equal(move.legal, true);
});

test("simple ko forbids immediate board repetition", () => {
  const size = 5;
  let game = createGame(size);
  game.board[at(2, 2, size)] = WHITE;
  game.board[at(1, 1, size)] = WHITE;
  game.board[at(3, 1, size)] = WHITE;
  game.board[at(2, 0, size)] = WHITE;
  game.board[at(1, 2, size)] = BLACK;
  game.board[at(3, 2, size)] = BLACK;
  game.board[at(2, 3, size)] = BLACK;
  const startingKey = boardKey(game.board);

  game = applyMove(game, at(2, 1, size));
  assert.notEqual(boardKey(game.board), startingKey);
  assert.equal(
    inspectMove(game, at(2, 2, size)).code,
    "KO",
  );
});

test("two passes end a game and pass remains a legal action", () => {
  let game = createGame(9);
  game = applyMove(game, 81);
  game = applyMove(game, 81);

  assert.equal(game.consecutivePasses, 2);
  assert.ok(getLegalActions(game).includes(81));
});

test("area scoring counts enclosed empties and komi", () => {
  const game = createGame(3);
  for (let index = 0; index < game.board.length; index += 1) {
    game.board[index] = index === at(1, 1, 3) ? EMPTY : BLACK;
  }

  const score = scoreGame(game, 6.5);

  assert.equal(score.black, 9);
  assert.equal(score.white, 6.5);
  assert.equal(score.margin, 2.5);
  assert.equal(score.territory[at(1, 1, 3)], BLACK);
});
