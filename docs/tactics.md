# Krith 700 tactical layer

File: `backend/app/ai/tactics.py`. Used by `backend/app/ai/predictor.py`.

## Purpose

The SGDClassifier learns "which move did you play in positions like this". It has no notion of captures or
threats, so on its own it can miss a free queen or leave a piece hanging. The tactical layer verifies each
legal move and lets the model choose among the safe ones. It never replaces the model and it is not Stockfish.

## What is checked (all through python-chess legal move generation)

| Check | How |
|-------|-----|
| Material change | Quiescence search over every legal capture and promotion for both sides; either side may stop capturing. Values P=1 N=B=3 R=5 Q=9. |
| Free captures / hanging pieces | A piece is hanging when some legal capture nets the opponent material after the full recapture line. Defended pieces are not reported. |
| Poisoned captures | Same search: `Qxe5` that loses the queen to a recapture scores -8, not +1. |
| Checkmate | A move that checkmates scores +1000. |
| Allowing mate | A move after which the opponent has a mate in one scores -1000. |
| Check | Reported as a flag; never a reason on its own to choose a move. |
| Draws | Stalemate / insufficient material scored 0 against the current balance. |

## How the final ranking is built

1. `delta` = material change for the mover after the opponent's best capture reply.
2. `regret` = best `delta` among all legal moves minus this move's `delta`.
3. A move is *safe* when `regret <= tolerance` (default 0.5 pawns, settable per request).
4. Safe moves the model knows are ranked by model probability, renormalised over the safe set.
5. Safe moves the model never learned follow with probability 0, ordered by `delta` and a small tie-break
   (centralisation, castling, development) that is used only for ordering and never to reject a move.
6. If the model knows no safe move, the safe moves are ranked that way and `fallback_used` is true.
7. Tactical errors come last with probability 0.

When every move is equal tactically (most quiet positions) the model alone decides.

## Limits

* Sees captures, promotions, checks and mate-in-one. Does not see forks, skewers, discovered attacks, mate in
  two or longer plans, or positional factors.
* A pawn offered as a gambit that is won back by a quiet move is judged as a pawn loss and demoted at the
  default tolerance. Raise `tolerance` (for example 1.5) to allow such moves.
* The search has a node budget per move; in extremely capture-heavy positions it falls back to the current
  material count for the unsearched part.
* Speed: median about 40 ms per prediction, worst case about 1 s in chaotic positions (measured on a
  development container).
