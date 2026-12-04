export const EMPTY = 0;
export const BLACK = 1;
export const WHITE = 2;
export const DEFAULT_KOMI = 6.5;

export class GoRuleError extends Error {
  constructor(message, code) {
    super(message);
    this.name = "GoRuleError";
    this.code = code;
  }
}

export function otherPlayer(player) {
  return player === BLACK ? WHITE : BLACK;
}

export function colorName(player) {
  return player === BLACK ? "Black" : "White";
}

export function passAction(size) {
  return size * size;
}

export function createGame(size = 9) {
  return {
    size,
    board: new Uint8Array(size * size),
    currentPlayer: BLACK,
    moveNumber: 0,
    consecutivePasses: 0,
    captures: [0, 0, 0],
    previousBoard: null,
    lastMove: null,
    moves: [],
  };
}

export function cloneGame(game) {
  return {
    ...game,
    board: new Uint8Array(game.board),
    captures: [...game.captures],
    previousBoard: game.previousBoard
      ? new Uint8Array(game.previousBoard)
      : null,
    moves: game.moves.map((move) => ({ ...move })),
  };
}

export function neighbors(index, size) {
  const x = index % size;
  const y = Math.floor(index / size);
  const result = [];

  if (x > 0) result.push(index - 1);
  if (x < size - 1) result.push(index + 1);
  if (y > 0) result.push(index - size);
  if (y < size - 1) result.push(index + size);

  return result;
}

export function findGroup(board, start, size) {
  const color = board[start];
  if (color === EMPTY) {
    return { stones: [], liberties: new Set() };
  }

  const stones = [];
  const liberties = new Set();
  const queue = [start];
  const seen = new Uint8Array(board.length);
  seen[start] = 1;

  while (queue.length > 0) {
    const index = queue.pop();
    stones.push(index);

    for (const neighbor of neighbors(index, size)) {
      if (board[neighbor] === EMPTY) {
        liberties.add(neighbor);
      } else if (
        board[neighbor] === color &&
        !seen[neighbor]
      ) {
        seen[neighbor] = 1;
        queue.push(neighbor);
      }
    }
  }

  return { stones, liberties };
}

function boardsEqual(left, right) {
  if (!left || !right || left.length !== right.length) return false;
  for (let index = 0; index < left.length; index += 1) {
    if (left[index] !== right[index]) return false;
  }
  return true;
}

export function inspectMove(game, action) {
  const pass = passAction(game.size);
  if (action === pass) {
    return {
      legal: true,
      board: new Uint8Array(game.board),
      captured: [],
      pass: true,
    };
  }

  if (
    !Number.isInteger(action) ||
    action < 0 ||
    action >= game.board.length
  ) {
    return { legal: false, code: "OUT_OF_RANGE" };
  }

  if (game.board[action] !== EMPTY) {
    return { legal: false, code: "OCCUPIED" };
  }

  const nextBoard = new Uint8Array(game.board);
  nextBoard[action] = game.currentPlayer;
  const opponent = otherPlayer(game.currentPlayer);
  const captured = [];
  const inspectedOpponentStones = new Set();

  for (const neighbor of neighbors(action, game.size)) {
    if (
      nextBoard[neighbor] !== opponent ||
      inspectedOpponentStones.has(neighbor)
    ) {
      continue;
    }

    const group = findGroup(nextBoard, neighbor, game.size);
    for (const stone of group.stones) inspectedOpponentStones.add(stone);

    if (group.liberties.size === 0) {
      captured.push(...group.stones);
    }
  }

  for (const index of captured) {
    nextBoard[index] = EMPTY;
  }

  const placedGroup = findGroup(nextBoard, action, game.size);
  if (placedGroup.liberties.size === 0) {
    return { legal: false, code: "SUICIDE" };
  }

  if (boardsEqual(nextBoard, game.previousBoard)) {
    return { legal: false, code: "KO" };
  }

  return {
    legal: true,
    board: nextBoard,
    captured,
    pass: false,
  };
}

export function applyMove(game, action) {
  const inspection = inspectMove(game, action);
  if (!inspection.legal) {
    const descriptions = {
      OUT_OF_RANGE: "That move is outside the board.",
      OCCUPIED: "That intersection already contains a stone.",
      SUICIDE: "A move cannot be played without liberties.",
      KO: "That move would immediately repeat the earlier position.",
    };
    throw new GoRuleError(
      descriptions[inspection.code] ?? "That move is illegal.",
      inspection.code,
    );
  }

  const captures = [...game.captures];
  captures[game.currentPlayer] += inspection.captured.length;
  const move = {
    action,
    player: game.currentPlayer,
    captured: [...inspection.captured],
    pass: inspection.pass,
    number: game.moveNumber + 1,
  };

  return {
    ...game,
    board: inspection.board,
    currentPlayer: otherPlayer(game.currentPlayer),
    moveNumber: game.moveNumber + 1,
    consecutivePasses: inspection.pass ? game.consecutivePasses + 1 : 0,
    captures,
    previousBoard: new Uint8Array(game.board),
    lastMove: move,
    moves: [...game.moves, move],
  };
}

export function isGameOver(game, maxMoves = Number.POSITIVE_INFINITY) {
  return (
    game.consecutivePasses >= 2 ||
    game.moveNumber >= maxMoves
  );
}

export function getLegalActions(game, includePass = true) {
  const actions = [];
  for (let action = 0; action < game.board.length; action += 1) {
    if (inspectMove(game, action).legal) actions.push(action);
  }
  if (includePass) actions.push(passAction(game.size));
  return actions;
}

export function getLegalMask(game) {
  const mask = new Uint8Array(game.board.length + 1);
  for (let action = 0; action < game.board.length; action += 1) {
    mask[action] = inspectMove(game, action).legal ? 1 : 0;
  }
  mask[game.board.length] = 1;
  return mask;
}

function collectEmptyRegion(board, start, size, seen) {
  const queue = [start];
  const region = [];
  const borders = new Set();
  seen[start] = 1;

  while (queue.length > 0) {
    const index = queue.pop();
    region.push(index);

    for (const neighbor of neighbors(index, size)) {
      if (board[neighbor] === EMPTY && !seen[neighbor]) {
        seen[neighbor] = 1;
        queue.push(neighbor);
      } else if (board[neighbor] !== EMPTY) {
        borders.add(board[neighbor]);
      }
    }
  }

  return { region, borders };
}

export function scoreGame(game, komi = DEFAULT_KOMI) {
  const territory = new Uint8Array(game.board.length);
  const seen = new Uint8Array(game.board.length);
  let black = 0;
  let white = 0;

  for (let index = 0; index < game.board.length; index += 1) {
    if (game.board[index] === BLACK) black += 1;
    if (game.board[index] === WHITE) white += 1;

    if (game.board[index] !== EMPTY || seen[index]) continue;

    const { region, borders } = collectEmptyRegion(
      game.board,
      index,
      game.size,
      seen,
    );
    const owner =
      borders.size === 1 ? borders.values().next().value : EMPTY;

    if (owner !== EMPTY) {
      for (const point of region) territory[point] = owner;
      if (owner === BLACK) black += region.length;
      if (owner === WHITE) white += region.length;
    }
  }

  const whiteWithKomi = white + komi;
  const margin = black - whiteWithKomi;

  return {
    black,
    white: whiteWithKomi,
    whiteStonesAndTerritory: white,
    komi,
    margin,
    winner: margin > 0 ? BLACK : WHITE,
    territory,
  };
}

export function formatPoint(action, size) {
  if (action === passAction(size)) return "Pass";
  const letters = "ABCDEFGHJKLMNOPQRST";
  const x = action % size;
  const y = Math.floor(action / size);
  return `${letters[x]}${size - y}`;
}

export function boardKey(board) {
  return Array.from(board, (stone) => stone.toString()).join("");
}
