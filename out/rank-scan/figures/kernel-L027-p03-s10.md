Layer 27, p03:10. Attention mass per query on a key set: min / median / max over the 10800 query tokens of one head.

| head | logits | self | within 1 cell (≤ 27 keys) | same frame (900 keys) | same site, any frame (12 keys) | effective keys exp(entropy) |
|---|---|---|---|---|---|---|
| H11 | full | 0.000 / 0.000 / 0.090 | 0.000 / 0.846 / 1.000 | 0.002 / 0.761 / 1.000 | 0.000 / 0.000 / 0.246 | 1.0 / 3.0 / 2347.5 |
| H11 | position only | 0.000 / 0.000 / 0.033 | 0.038 / 0.943 / 0.991 | 0.773 / 0.776 / 0.875 | 0.000 / 0.000 / 0.038 | 1.5 / 2.6 / 2.6 |
| H9 | full | 0.014 / 0.030 / 0.244 | 0.189 / 0.843 / 0.982 | 0.141 / 0.551 / 0.995 | 0.022 / 0.056 / 0.433 | 4.3 / 13.0 / 386.4 |
| H9 | position only | 0.033 / 0.033 / 0.835 | 0.844 / 0.848 / 0.984 | 0.527 / 0.528 / 0.912 | 0.062 / 0.063 / 0.916 | 2.3 / 14.5 / 15.1 |
| H6 | full | 0.049 / 0.135 / 0.343 | 0.418 / 0.695 / 0.925 | 0.750 / 0.935 / 0.999 | 0.050 / 0.147 / 0.409 | 8.7 / 29.6 / 59.4 |
| H6 | position only | 0.142 / 0.145 / 0.416 | 0.704 / 0.713 / 0.887 | 0.903 / 0.905 / 0.969 | 0.158 / 0.160 / 0.429 | 8.2 / 33.1 / 36.8 |
| H7 | full | 0.005 / 0.054 / 0.464 | 0.209 / 0.662 / 0.996 | 0.248 / 0.927 / 0.999 | 0.005 / 0.060 / 0.642 | 2.0 / 9.5 / 347.1 |
| H7 | position only | 0.062 / 0.063 / 0.764 | 0.693 / 0.699 / 0.981 | 0.877 / 0.882 / 0.942 | 0.071 / 0.071 / 0.811 | 3.0 / 11.1 / 11.8 |

Fixed-offset test (one row per head; counts are query tokens; errors are over the stated query set):

| head | modal offset (dt, dh, dw) | queries with that neighbour | strongest key is the neighbour | weight on it ≥ 0.9 | smallest weight on it | hard-gather error | position-only error, with neighbour | position-only error, without |
|---|---|---|---|---|---|---|---|---|
| H11 | (0, 0, -1) | 10440 | 8975 | 2116 | 0.174 | 0.0742 | 0.1293 | 1.8692 |
| H9 | (0, -1, -1) | 10092 | 9852 | 0 | 0.165 | 0.4509 | 0.0875 | 0.1960 |
| H6 | (0, 0, 0) | 10800 | 6541 | 0 | 0.089 | 0.6607 | 0.1249 | n/a |
| H7 | (0, 0, -1) | 10440 | 9765 | 0 | 0.142 | 0.1939 | 0.1444 | 0.3510 |
