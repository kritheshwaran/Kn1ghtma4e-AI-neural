# Krith 700 real-data evaluation

All numbers below are MEASURED on held-out games by `app.evaluation.imitation` (copied from its JSON output). Interpretations are labelled as such.

## Split

- Games: train 582, validation 124, held-out test 124
- Positions: train 18601, test 4040 (White 1799, Black 2241)
- Split: split_70_15_15_v1 (seed 2026); game-level 70/15/15; test games chosen only from games the original model never saw
- Original classifier independence: 0 test games were in its training data -> **independent test**.

## Headline (same held-out positions for every model)

| Model | Top-1 | Top-3 | Top-5 | Coverage | Fallback | Mean P(your move) | NLL | Top-1 95% CI (by game) |
|---|---|---|---|---|---|---|---|---|
| classifier (original) | 24.4% | 45.1% | 55.8% | 100.0% | 0.0% | 0.186 | 3.15 | 22.9% - 26.0% |
| baseline: most common move | 16.3% | 32.7% | 40.4% | 100.0% | 0.0% | 0.100 | 3.59 | 14.9% - 17.7% |
| baseline: exact-position memory | 18.9% | 34.1% | 41.0% | 100.0% | 0.0% | 0.153 | 3.59 | 17.5% - 20.5% |
| classifier (reproduced, 70% train) | 22.5% | 44.1% | 54.6% | 100.0% | 0.0% | 0.178 | 3.30 | 21.0% - 24.2% |
| ranker_v1 (pointwise) | 35.5% | 62.8% | 73.1% | 100.0% | 0.0% | 0.230 | 2.18 | 33.7% - 37.2% |
| ranker_v2 softmax, FEN only | 36.5% | 64.0% | 74.5% | 100.0% | 0.0% | 0.247 | 2.12 | 34.7% - 38.2% |
| ranker_v2 softmax + history | 39.0% | 65.2% | 76.7% | 100.0% | 0.0% | 0.271 | 2.05 | 37.2% - 40.9% |
| ranker_v2 + history, FINAL (train+validation) | 39.2% | 65.6% | 76.8% | 100.0% | 0.0% | 0.271 | 2.03 | 37.3% - 41.0% |

### Head to head vs classifier (original)

| Model | Top-1 difference | 95% CI (game bootstrap) | Only this right | Only reference right | Sign-test p | Promotable |
|---|---|---|---|---|---|---|
| baseline: most common move | -8.12 pts | -9.59 .. -6.75 | 244 | 572 | 0.0000 | no |
| baseline: exact-position memory | -5.47 pts | -6.99 .. -4.18 | 254 | 475 | 0.0000 | no |
| classifier (reproduced, 70% train) | -1.88 pts | -2.84 .. -0.94 | 214 | 290 | 0.0008 | no |
| ranker_v1 (pointwise) | +11.06 pts | +9.26 .. +12.92 | 843 | 396 | 0.0000 | yes |
| ranker_v2 softmax, FEN only | +12.08 pts | +10.32 .. +14.00 | 871 | 383 | 0.0000 | yes |
| ranker_v2 softmax + history | +14.60 pts | +12.73 .. +16.50 | 913 | 323 | 0.0000 | yes |
| ranker_v2 + history, FINAL (train+validation) | +14.80 pts | +13.00 .. +16.66 | 919 | 321 | 0.0000 | yes |

`Promotable` = higher top-1 and lower NLL, sign test p<0.05, and the game-level 95% CI of the top-1 difference excludes zero.

## Top-1 by Game phase

| Game phase | n | classifier (original) | baseline: most common move | baseline: exact-position memory | classifier (reproduced, 70% train) | ranker_v1 (pointwise) | ranker_v2 softmax, FEN only | ranker_v2 softmax + history | ranker_v2 + history, FINAL (train+validation) |
|---|---|---|---|---|---|---|---|---|---|
| endgame | 939 | 19.8% | 17.4% | 17.4% | 18.6% | 40.7% | 41.5% | 41.4% | 41.3% |
| middlegame | 1867 | 17.1% | 10.7% | 10.7% | 16.4% | 31.4% | 32.1% | 34.3% | 34.6% |
| opening | 1234 | 39.0% | 23.9% | 32.6% | 34.7% | 37.7% | 39.2% | 44.2% | 44.6% |

## Top-1 by Colour

| Colour | n | classifier (original) | baseline: most common move | baseline: exact-position memory | classifier (reproduced, 70% train) | ranker_v1 (pointwise) | ranker_v2 softmax, FEN only | ranker_v2 softmax + history | ranker_v2 + history, FINAL (train+validation) |
|---|---|---|---|---|---|---|---|---|---|
| black | 2241 | 24.9% | 15.0% | 17.4% | 22.2% | 35.1% | 35.4% | 38.6% | 38.7% |
| white | 1799 | 23.8% | 17.9% | 20.8% | 23.0% | 35.9% | 37.8% | 39.5% | 39.9% |

## Top-1 by Move frequency in training

| Move frequency in training | n | classifier (original) | baseline: most common move | baseline: exact-position memory | classifier (reproduced, 70% train) | ranker_v1 (pointwise) | ranker_v2 softmax, FEN only | ranker_v2 softmax + history | ranker_v2 + history, FINAL (train+validation) |
|---|---|---|---|---|---|---|---|---|---|
| common | 2571 | 33.9% | 23.5% | 27.7% | 31.0% | 36.3% | 37.5% | 40.6% | 41.1% |
| rare | 1387 | 8.3% | 3.9% | 3.9% | 8.1% | 34.0% | 34.5% | 36.4% | 36.0% |
| unseen_in_training | 82 | 0.0% | 0.0% | 0.0% | 0.0% | 35.4% | 37.8% | 31.7% | 32.9% |

## Top-1 by Type of the move you played

| Type of the move you played | n | classifier (original) | baseline: most common move | baseline: exact-position memory | classifier (reproduced, 70% train) | ranker_v1 (pointwise) | ranker_v2 softmax, FEN only | ranker_v2 softmax + history | ranker_v2 + history, FINAL (train+validation) |
|---|---|---|---|---|---|---|---|---|---|
| capture | 912 | 19.1% | 5.4% | 9.3% | 15.4% | 63.3% | 63.3% | 67.0% | 68.1% |
| castling | 89 | 68.5% | 36.0% | 36.0% | 57.3% | 56.2% | 51.7% | 50.6% | 53.9% |
| check_given | 433 | 8.5% | 2.3% | 2.3% | 8.8% | 46.7% | 47.6% | 47.8% | 47.8% |
| in_check_evasion | 448 | 46.4% | 45.5% | 45.5% | 47.3% | 56.2% | 57.6% | 57.1% | 56.2% |
| promotion | 5 | 20.0% | 0.0% | 0.0% | 20.0% | 60.0% | 60.0% | 80.0% | 80.0% |
| quiet | 2729 | 26.6% | 20.9% | 23.5% | 25.4% | 25.2% | 26.7% | 29.1% | 29.1% |

## Calibration (stated top-1 probability vs real accuracy)

**classifier (original)**

| Confidence | n | Mean stated | Real accuracy |
|---|---|---|---|
| 0.0-0.2 | 550 | 16.4% | 8.2% |
| 0.2-0.4 | 1795 | 29.7% | 13.9% |
| 0.4-0.6 | 1006 | 48.4% | 28.4% |
| 0.6-0.8 | 500 | 69.4% | 53.4% |
| 0.8-1.0 | 189 | 93.1% | 73.5% |

**baseline: most common move**

| Confidence | n | Mean stated | Real accuracy |
|---|---|---|---|
| 0.0-0.2 | 2766 | 12.6% | 12.9% |
| 0.2-0.4 | 733 | 27.2% | 10.8% |
| 0.4-0.6 | 302 | 47.6% | 24.8% |
| 0.6-0.8 | 128 | 67.8% | 43.0% |
| 0.8-1.0 | 111 | 95.4% | 83.8% |

**baseline: exact-position memory**

| Confidence | n | Mean stated | Real accuracy |
|---|---|---|---|
| 0.0-0.2 | 2338 | 12.4% | 7.6% |
| 0.2-0.4 | 748 | 27.4% | 11.8% |
| 0.4-0.6 | 369 | 47.9% | 26.6% |
| 0.6-0.8 | 240 | 69.7% | 56.2% |
| 0.8-1.0 | 345 | 94.8% | 77.4% |

**classifier (reproduced, 70% train)**

| Confidence | n | Mean stated | Real accuracy |
|---|---|---|---|
| 0.0-0.2 | 375 | 16.8% | 7.2% |
| 0.2-0.4 | 1801 | 29.7% | 12.0% |
| 0.4-0.6 | 1161 | 48.6% | 24.7% |
| 0.6-0.8 | 526 | 67.5% | 48.9% |
| 0.8-1.0 | 177 | 94.1% | 68.9% |

**ranker_v1 (pointwise)**

| Confidence | n | Mean stated | Real accuracy |
|---|---|---|---|
| 0.0-0.2 | 1098 | 14.8% | 15.6% |
| 0.2-0.4 | 1556 | 28.8% | 29.4% |
| 0.4-0.6 | 800 | 48.3% | 46.2% |
| 0.6-0.8 | 289 | 68.0% | 58.8% |
| 0.8-1.0 | 297 | 92.0% | 89.2% |

**ranker_v2 softmax, FEN only**

| Confidence | n | Mean stated | Real accuracy |
|---|---|---|---|
| 0.0-0.2 | 916 | 15.3% | 16.8% |
| 0.2-0.4 | 1579 | 29.0% | 27.7% |
| 0.4-0.6 | 823 | 48.6% | 44.2% |
| 0.6-0.8 | 354 | 67.9% | 56.5% |
| 0.8-1.0 | 368 | 89.6% | 86.4% |

**ranker_v2 softmax + history**

| Confidence | n | Mean stated | Real accuracy |
|---|---|---|---|
| 0.0-0.2 | 795 | 15.4% | 17.4% |
| 0.2-0.4 | 1498 | 29.2% | 27.9% |
| 0.4-0.6 | 866 | 48.8% | 44.6% |
| 0.6-0.8 | 489 | 69.2% | 60.7% |
| 0.8-1.0 | 392 | 92.2% | 86.0% |

**ranker_v2 + history, FINAL (train+validation)**

| Confidence | n | Mean stated | Real accuracy |
|---|---|---|---|
| 0.0-0.2 | 810 | 15.3% | 17.4% |
| 0.2-0.4 | 1506 | 29.2% | 28.5% |
| 0.4-0.6 | 854 | 49.1% | 44.6% |
| 0.6-0.8 | 432 | 68.1% | 59.0% |
| 0.8-1.0 | 438 | 91.0% | 86.3% |

## Per-game results (top-1 across the held-out games)

| Model | Mean per game | Std | Worst game | Best game |
|---|---|---|---|---|
| classifier (original) | 26.3% | 10.9% | 4.0% | 68.8% |
| baseline: most common move | 16.8% | 7.0% | 3.8% | 33.8% |
| baseline: exact-position memory | 20.4% | 10.8% | 5.0% | 80.0% |
| classifier (reproduced, 70% train) | 24.2% | 9.8% | 6.5% | 62.5% |
| ranker_v1 (pointwise) | 35.6% | 9.7% | 9.1% | 60.0% |
| ranker_v2 softmax, FEN only | 36.6% | 10.1% | 7.1% | 61.5% |
| ranker_v2 softmax + history | 39.4% | 10.5% | 15.2% | 80.0% |
| ranker_v2 + history, FINAL (train+validation) | 40.0% | 11.2% | 12.1% | 100.0% |

Per-game numbers for every game are in the JSON (`per_game.games_detail`).

## Example positions: ranker_v2 + history, FINAL (train+validation)

### Confident and correct

- game 3, ply 1: you played **e4** (model gave it 0.91); model: e4 (0.91), d4 (0.07), e3 (0.00)
  `rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1`
- game 3, ply 11: you played **Bd2** (model gave it 0.61); model: Bd2 (0.61), c3 (0.20), Nbd2 (0.14)
  `r1b1kbnr/pp1ppppp/2n5/1B6/1q1pP3/5N2/P1P2PPP/RNBQK2R w KQkq - 0 6`
- game 3, ply 35: you played **Qxf4** (model gave it 0.52); model: Qxf4 (0.52), Nd6+ (0.11), cxb6 (0.06)
  `r1bnk1nr/p2ppp2/1pq3p1/2P1P2p/3pNb1P/5Q2/P4PP1/2R2RK1 w kq - 0 18`
- game 8, ply 2: you played **d5** (model gave it 0.66); model: d5 (0.66), e5 (0.27), Nc6 (0.02)
  `rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1`
- game 8, ply 16: you played **Nxc4** (model gave it 0.96); model: Nxc4 (0.96), O-O-O (0.02), Nc6 (0.01)
  `r3kb1r/ppp1pppp/5n2/n2P1b2/1PB5/5N2/P4PPP/RNBQK2R b KQkq - 0 8`
- game 8, ply 18: you played **O-O-O** (model gave it 0.56); model: O-O-O (0.56), e5 (0.10), e6 (0.04)
  `r3kb1r/ppp1pppp/5n2/3P1b2/1Pn5/5N2/P4PPP/RNBQ1RK1 b kq - 1 9`

### Confident and wrong

- game 3, ply 13: you played **Na3** (model gave it 0.30); model: Nc3 (0.52), Na3 (0.30), a4 (0.03)
  `r1b1kbnr/pp1ppppp/2n5/1q6/3pP3/5N2/P1PB1PPP/RN1QK2R w KQkq - 0 7`
- game 8, ply 4: you played **Nc6** (model gave it 0.09); model: dxe4 (0.60), Nf6 (0.19), Nc6 (0.09)
  `rnbqkbnr/ppp1pppp/8/3p4/3PP3/8/PPP2PPP/RNBQKBNR b KQkq - 0 2`
- game 8, ply 40: you played **b6** (model gave it 0.00); model: Nxf3+ (0.95), Bxf1 (0.01), Ng4 (0.01)
  `2kr4/ppp4Q/8/4n3/1P6/5NPb/P4P1P/RN3RK1 b - - 0 20`
- game 8, ply 48: you played **Ka6** (model gave it 0.24); model: Kc7 (0.54), Ka6 (0.24), Kb8 (0.11)
  `3r4/1k6/1pP5/p3N3/8/6PQ/P4P1P/RN3RK1 b - - 0 24`
- game 8, ply 52: you played **b5** (model gave it 0.01); model: Rxd3 (0.94), Ka5 (0.02), Ka7 (0.02)
  `3r4/8/kpP5/4N3/p7/3Q2P1/P4P1P/RN3RK1 b - - 1 26`
- game 8, ply 58: you played **Kb5** (model gave it 0.08); model: Kb6 (0.54), Kb7 (0.19), b3 (0.10)
  `3Q4/2P5/k7/4N3/1p6/p5P1/P2N1P1P/R4RK1 b - - 0 29`

### Misses on rare / never-seen moves

- game 3, ply 29: you played **Ne4** (model gave it 0.07); model: Rfd1 (0.14), Rfe1 (0.13), Nh3 (0.08)
  `r1bnk1nr/pp1ppp2/q5pb/2P1P1Np/3p1B2/5Q2/P4PPP/R4RK1 w kq - 6 15`
- game 8, ply 32: you played **Bh3** (model gave it 0.00); model: Rxg2+ (0.13), Ne4 (0.11), Ng4 (0.09)
  `2k3r1/ppp2Q1p/5n2/3r1b2/1P6/5N2/P4PPP/RN3RK1 b - - 0 16`
- game 8, ply 36: you played **Rd8** (model gave it 0.09); model: Nf6 (0.22), Rf8 (0.20), Rd8 (0.09)
  `2k3r1/ppp4p/8/3Q4/1P4n1/5NPb/P4P1P/RN3RK1 b - - 0 18`
- game 8, ply 38: you played **Ne5** (model gave it 0.01); model: Nh6 (0.40), h6 (0.10), Rh8 (0.08)
  `2kr4/ppp2Q1p/8/8/1P4n1/5NPb/P4P1P/RN3RK1 b - - 2 19`
- game 8, ply 58: you played **Kb5** (model gave it 0.08); model: Kb6 (0.54), Kb7 (0.19), b3 (0.10)
  `3Q4/2P5/k7/4N3/1p6/p5P1/P2N1P1P/R4RK1 b - - 0 29`
- game 8, ply 60: you played **Ka4** (model gave it 0.18); model: b3 (0.82), Ka4 (0.18)
  `2QQ4/8/8/1k2N3/1p6/p5P1/P2N1P1P/R4RK1 b - - 0 30`

### No learned move (fallback)

None in the held-out games (measured).

## Opponent replay (held-out games)

Clean comparisons stop at the first divergence; later numbers are NOT style evidence.

| Model | Clean comparisons | Agreement | Games reproduced | Median first divergence ply | After divergence (not clean) |
|---|---|---|---|---|---|
| classifier (original) | 351 | 64.7% | 0/124 | 5.0 | 12.0% |
| ranker_v2 + history FINAL | 363 | 66.1% | 1/124 | 5 | 9.8% |


## Addendum: opening book and from-scratch neural control (same test games)

| Model | Top-1 | Top-3 | Top-5 |
|---|---|---|---|
| classifier (original) | 24.4% | 45.1% | 55.8% |
| classifier + opening book | 25.0% | 45.1% | 55.8% |
| ranker_v2 + history, FINAL | 39.2% | 65.6% | 76.8% |
| ranker_v2 + history, FINAL + opening book | 39.7% | 65.7% | 77.0% |
| neural from scratch (no pretraining, control) | 22.6% | 42.9% | 52.8% |
| neural from scratch + opening book | 23.6% | 43.4% | 53.1% |

Source: `reports/imitation_book_and_neural_control.json`. The book was built from train games only for this test. A pretrained neural model has not been measured.
