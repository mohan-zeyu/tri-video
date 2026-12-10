Layer 29, p00:10. Attention mass per query on a key set: min / median / max over the 10800 query tokens of one head.

| head | logits | self | within 1 cell (≤ 27 keys) | same frame (900 keys) | same site, any frame (12 keys) | effective keys exp(entropy) |
|---|---|---|---|---|---|---|
| H9 | full | 0.000 / 0.000 / 1.000 | 1.000 / 1.000 / 1.000 | 0.000 / 0.000 / 1.000 | 0.998 / 1.000 / 1.000 | 1.0 / 1.0 / 1.0 |
| H9 | position only | 0.000 / 0.000 / 0.997 | 0.997 / 1.000 / 1.000 | 0.000 / 0.000 / 0.997 | 1.000 / 1.000 / 1.000 | 1.0 / 1.0 / 1.0 |
| H0 | full | 0.000 / 0.002 / 0.061 | 0.000 / 0.970 / 1.000 | 0.001 / 0.852 / 0.998 | 0.000 / 0.002 / 0.062 | 1.3 / 2.3 / 1408.8 |
| H0 | position only | 0.002 / 0.002 / 0.803 | 0.960 / 0.972 / 0.996 | 0.663 / 0.663 / 0.846 | 0.003 / 0.003 / 0.949 | 1.8 / 3.6 / 3.8 |
| H2 | full | 0.002 / 0.009 / 0.125 | 0.014 / 0.977 / 0.999 | 0.032 / 0.883 / 0.996 | 0.002 / 0.010 / 0.157 | 1.5 / 2.6 / 2678.3 |
| H2 | position only | 0.009 / 0.009 / 0.736 | 0.874 / 0.972 / 0.993 | 0.748 / 0.749 / 0.874 | 0.012 / 0.012 / 0.842 | 2.0 / 3.9 / 5.3 |

Fixed-offset test (one row per head; counts are query tokens; errors are over the stated query set):

| head | modal offset (dt, dh, dw) | queries with that neighbour | strongest key is the neighbour | weight on it ≥ 0.9 | smallest weight on it | hard-gather error | position-only error, with neighbour | position-only error, without |
|---|---|---|---|---|---|---|---|---|
| H9 | (-1, 0, 0) | 9900 | 9900 | 9900 | 0.999 | 0.0000 | 0.0000 | 0.0035 |
| H0 | (0, 0, 1) | 10440 | 10440 | 162 | 0.580 | 0.0863 | 0.1237 | 3.8889 |
| H2 | (0, 1, 0) | 10440 | 10440 | 27 | 0.639 | 0.1175 | 0.1050 | 1.8547 |
