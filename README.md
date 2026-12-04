# GoLab

GoLab is a local-first classroom app for playing 9×9 Go against a small
policy-value network and watching that network learn through self-play.

The product requirements and non-goals live in [scope.md](./scope.md).

## Run it

Requirements: Node.js 20 or newer. There are no runtime packages to install.

```bash
npm start
```

Open [http://127.0.0.1:4173](http://127.0.0.1:4173).

## What is included

- A complete 9×9 legal-move engine with captures, suicide prevention, simple
  ko, passing, and area-style scoring.
- Human versus computer play from either color, undo, move probabilities,
  a policy/value explanation, and a 6.5-point komi.
- A 409 → 24 → 82 policy-value neural network with a separate scalar value
  head.
- Browser Worker training so the UI remains responsive during self-play.
- A live network diagram, policy heat map, training loss, value loss,
  evaluation win rate, recent games, and phase-by-phase narration.
- Local checkpoint persistence plus human-readable JSON export.
- A deterministic 40-game checkpoint generated with seed `2026`. Its fixed
  12-game random-opponent evaluation changed from 50% at game 0 to 75% at
  game 40. This is a teaching example, not a strength guarantee.

## Suggested 10-minute lesson

1. **Play one position.** Ask students why the network’s move probabilities
   sum to one across legal moves.
2. **Open Train & see.** Point out the 409 board/context inputs and the two
   output heads.
3. **Run one game at classroom speed.** Follow Observe → Choose → Play →
   Reward → Update. The board, value estimate, and equation update in the narration
   panel.
4. **Inspect evaluation.** Explain why a model update and an evaluation are
   different, and why a 12-game sample is noisy.
5. **Reset with a known seed.** Students can reproduce the same starting
   network while changing speed or continuing from the bundled checkpoint.

The loss plotted here uses a reinforcement-learning policy gradient, so its
policy loss may be negative. Treat that as a signed training objective, not as
“the model lost a game.”

## Train a new checkpoint

Run the same self-play pipeline outside the browser:

```bash
npm run train -- --games 40 --seed 2026 --output demo/checkpoint.json
```

The trainer evaluates the initial model, then evaluates after every 10
completed games. Checkpoint JSON includes all learned weights, the RNG state,
the seed, per-game losses, and evaluation results.

To resume the class from scratch, press **Reset network** in the training lab.
The bundled 40-game example can be restored with **Load 40-game demo**.

## Test

```bash
npm test
```

The tests cover captures, suicide, ko, passing, area scoring, legal policy
masking, deterministic training, checkpoint restoration, and weight updates.

## Boundaries

The network is intentionally small and runs on one board in one browser
thread. It is useful for observing an ML loop, not for tournament Go. The MVP
does not include full-size 19×19 play, online multiplayer, SGF, or a hosted
training service.
