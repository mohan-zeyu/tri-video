Layer 29, p00:1. Attention mass per query on a key set: min / median / max over the 10800 query tokens of one head.

| head | logits | self | within 1 cell (≤ 27 keys) | same frame (900 keys) | same site, any frame (12 keys) | effective keys exp(entropy) |
|---|---|---|---|---|---|---|
| H9 | full | 0.000 / 0.000 / 1.000 | 0.657 / 1.000 / 1.000 | 0.000 / 0.000 / 1.000 | 0.033 / 1.000 / 1.000 | 1.0 / 1.0 / 2.5 |
| H9 | position only | 0.000 / 0.000 / 1.000 | 1.000 / 1.000 / 1.000 | 0.000 / 0.000 / 1.000 | 1.000 / 1.000 / 1.000 | 1.0 / 1.0 / 1.0 |
| H0 | full | 0.000 / 0.001 / 0.014 | 0.000 / 0.713 / 0.956 | 0.000 / 0.687 / 0.982 | 0.000 / 0.001 / 0.016 | 4.1 / 13.2 / 1094.8 |
| H0 | position only | 0.001 / 0.001 / 0.049 | 0.081 / 0.694 / 0.949 | 0.618 / 0.618 / 0.782 | 0.001 / 0.001 / 0.063 | 4.1 / 16.1 / 18.0 |
| H2 | full | 0.001 / 0.004 / 0.048 | 0.010 / 0.668 / 0.980 | 0.041 / 0.777 / 0.966 | 0.002 / 0.006 / 0.069 | 3.3 / 9.0 / 2825.6 |
| H2 | position only | 0.005 / 0.005 / 0.462 | 0.614 / 0.677 / 0.986 | 0.707 / 0.709 / 0.907 | 0.007 / 0.007 / 0.509 | 2.7 / 11.2 / 17.7 |

Fixed-offset test (one row per head; counts are query tokens; errors are over the stated query set):

| head | modal offset (dt, dh, dw) | queries with that neighbour | strongest key is the neighbour | weight on it ≥ 0.9 | smallest weight on it | hard-gather error | position-only error, with neighbour | position-only error, without |
|---|---|---|---|---|---|---|---|---|
| H9 | (-1, 0, 0) | 9900 | 9862 | 9776 | 0.501 | 0.0336 | 0.0336 | 0.0228 |
| H0 | (0, 0, 1) | 10440 | 10440 | 0 | 0.206 | 0.2081 | 0.0595 | 1.4538 |
| H2 | (0, 1, 0) | 10440 | 10440 | 0 | 0.263 | 0.2554 | 0.0571 | 0.8377 |
