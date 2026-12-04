# GoLab: Product Requirements Document

## 1. Product vision

GoLab is a browser-based learning laboratory where students can:

1. Play 9×9 Go against a computer.
2. Watch a small neural network teach itself Go through self-play.
3. Connect each move, probability, reward, loss, and evaluation result to an
   understandable stage of the machine-learning process.

The product favors transparency over championship strength. Every important
game and training event should be visible, explainable, and reproducible enough
for a classroom demonstration.

## 2. Audience and learning goals

### Primary audience

- Secondary and introductory university students learning reinforcement
  learning.
- Teachers who need a live, visual explanation of self-play, policy, value,
  loss, and evaluation.

### What a student should learn

After a short session, a student should be able to explain that:

- A policy network assigns probabilities to possible moves.
- A value estimate predicts how well the current player is likely to do.
- Self-play supplies training games without a hand-written game database.
- A reward is assigned from the final game result and contributes to the
  policy update.
- Loss is a training signal, not the same thing as losing a Go game.
- Win rate must be measured against a fixed baseline, not by looking at
  training loss alone.

## 3. Product principles

- **Show the work.** Do not hide the policy, value, or training update behind
  an opaque “AI” label.
- **Keep one concept per visual.** Separate move selection, network flow,
  learning progress, and evaluation.
- **Start immediately.** The app must run locally without a build, account,
  API key, or server-side service.
- **Be honest about capability.** The computer is a small teaching model on
  9×9, not a strong 19×19 Go engine.
- **Never let the teaching UI freeze.** Training runs in a browser worker and
  yields progress frequently.

## 4. MVP user experience

### 4.1 Play mode

The student sees a 9×9 board and can:

- Play black or white against the current learned policy.
- Start or reset a game.
- Pass and end a game after two consecutive passes.
- See legal-move guidance, captures, move number, whose turn it is, and the
  game result.
- Inspect the computer’s move probabilities as a heat map.
- Ask for a teaching hint that explains the computer’s value estimate and
  highest-ranked legal candidates.
- Undo the most recent turn pair.

The rules enforced by the app are:

- Alternating black/white placement.
- Four-neighbor liberty and connected-group capture.
- No suicide moves.
- Simple ko: a position immediately repeating the previous board is illegal.
- Passing and two-pass game completion.
- Area-style final scoring, using a 9×9 board and a documented komi of 6.5
  points.

### 4.2 Training lab

The training lab must:

- Start, pause, resume, and reset a live training run.
- Run self-play games with legal moves.
- Use a small policy-value neural network rather than a canned move table.
- Update the model from completed games using policy-gradient and value-loss
  signals.
- Expose the number of games, steps, policy loss, value loss, average game
  length, and recent results.
- Evaluate every 10 completed games against a random legal-move baseline.
- Save the latest checkpoint in browser storage and restore it on reload.
- Allow a model reset and JSON export for classroom inspection.
- Provide deterministic seeded runs where a seed is supplied.

### 4.3 Learning dashboard

The dashboard must visualize:

- A forward-pass diagram: board input → hidden layer → policy and value heads.
- A move-probability overlay for the current training position.
- Recent activations as colored nodes and connection weights.
- Reward assignment from the final winner back through the game’s moves.
- Live policy-loss and value-loss sparklines.
- Win rate versus the random baseline, with a clearly labeled sample size.
- A narrated “what is happening now” panel tied to the current training
  phase.
- A compact lesson sequence: observe → predict → play → reward → update.

## 5. Learning model

The MVP uses a deliberately small, fully connected policy-value network so
its behavior can be inspected without GPU infrastructure.

### Input

For each intersection, the current-player-relative observation includes:

- Current player stones.
- Opponent stones.
- Four-direction liberty-edge features (normalized local support).
- Turn and normalized move-count context.
- A pass/legal-move bias feature.

### Output

- A policy head: one logit per intersection plus pass.
- A value head: a scalar estimate in `[-1, 1]` of the current player’s final
  result.

### Training

Each game is self-play:

1. Encode the current position.
2. Sample a legal move from the policy.
3. Store the policy distribution, selected action, observation, and player.
4. Score the completed position.
5. Convert the result to a `+1`/`-1` terminal reward for each perspective.
6. Compute policy-gradient and mean-squared value losses.
7. Apply a small gradient step.

To make progress visible in a short lesson, evaluation and visual examples use
the same legal-rules engine as play. The random-player baseline is fixed. The
application must label the model as “learning,” and must not claim broad Go
competence.

## 6. Functional requirements

| ID | Requirement | MVP acceptance |
| --- | --- | --- |
| FR-1 | Legal 9×9 play | Automated tests cover captures, suicide, ko, pass, and scoring. |
| FR-2 | Human versus computer | A student can complete a game from either color. |
| FR-3 | Explain move choice | Every computer turn provides legal candidate probabilities. |
| FR-4 | Real trainable network | Loss and weights change during self-play; model state can be exported. |
| FR-5 | Responsive training | Training in a worker does not block board interaction. |
| FR-6 | Progress evidence | Charts store and render loss, reward, and baseline win rate by game. |
| FR-7 | Persistence | Latest checkpoint and settings survive a page reload. |
| FR-8 | Learning narration | UI text changes by training phase and uses plain-language definitions. |
| FR-9 | Keyboard and reduced motion | Core controls work with a keyboard and respect reduced-motion settings. |
| FR-10 | Local-first operation | No user data leaves the browser and no network request is required. |

## 7. Non-functional requirements

- Open directly from a simple local HTTP server in current Chrome, Safari, or
  Firefox.
- No runtime dependency or hosted model.
- First board render in under one second on a modern laptop.
- A 100-game demonstration run remains usable and displays a progress update
  at least once every few hundred milliseconds.
- Unit tests run with the standard Node.js test runner.
- Source is split into rules, model, training, rendering, and UI modules.

## 8. Explicit non-goals

- Full-size 19×19 tournament play.
- Rulesets or scoring disputes beyond the documented 9×9 area-style mode.
- Ranked matchmaking, accounts, online multiplayer, or social features.
- GPU training, large language models, or a claim of AlphaGo-equivalent
  strength.
- A 24/7 cloud training service.
- SGF import/export in the first release.

## 9. Milestones

1. **Foundation:** PRD, 9×9 engine, and rule tests.
2. **Play:** board interaction, legal computer opponent, and move explanation.
3. **Learn:** worker-based self-play and model updates.
4. **Teach:** network diagram, phase narration, training charts, and evaluation.
5. **Verify:** test rules/training math, run a seeded demonstration, and
   browser-smoke the complete experience.

## 10. Classroom success criteria

The MVP is successful when a teacher can:

- Explain a legal move on the board and see it affect a policy input.
- Start self-play and identify the observe, reward, and update phases.
- Compare an early checkpoint with a later one against the same random
  baseline.
- Show that the exported JSON contains learned weights, history, and a seed.
- Hand the project to a student with one command and no package installation.
