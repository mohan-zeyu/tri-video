Layer 29, p03:10. Attention mass per query on a key set: min / median / max over the 10800 query tokens of one head.

| head | logits | self | within 1 cell (≤ 27 keys) | same frame (900 keys) | same site, any frame (12 keys) | effective keys exp(entropy) |
|---|---|---|---|---|---|---|
| H9 | full | 0.000 / 0.000 / 1.000 | 1.000 / 1.000 / 1.000 | 0.000 / 0.000 / 1.000 | 0.998 / 1.000 / 1.000 | 1.0 / 1.0 / 1.0 |
| H9 | position only | 0.000 / 0.000 / 0.994 | 0.994 / 1.000 / 1.000 | 0.000 / 0.000 / 0.994 | 1.000 / 1.000 / 1.000 | 1.0 / 1.0 / 1.0 |
| H0 | full | 0.000 / 0.001 / 0.080 | 0.000 / 0.937 / 1.000 | 0.000 / 0.911 / 0.999 | 0.000 / 0.001 / 0.085 | 1.3 / 2.5 / 1061.1 |
| H0 | position only | 0.002 / 0.002 / 0.775 | 0.851 / 0.941 / 0.999 | 0.831 / 0.831 / 0.941 | 0.002 / 0.002 / 0.823 | 1.5 / 3.0 / 4.0 |
| H2 | full | 0.001 / 0.007 / 0.156 | 0.018 / 0.981 / 0.999 | 0.051 / 0.936 / 0.997 | 0.001 / 0.007 / 0.182 | 1.4 / 2.8 / 1801.9 |
| H2 | position only | 0.008 / 0.008 / 0.800 | 0.918 / 0.976 / 0.998 | 0.875 / 0.875 / 0.954 | 0.009 / 0.009 / 0.838 | 1.8 / 3.4 / 4.2 |

Fixed-offset test (one row per head; counts are query tokens; errors are over the stated query set):

| head | modal offset (dt, dh, dw) | queries with that neighbour | strongest key is the neighbour | weight on it ≥ 0.9 | smallest weight on it | hard-gather error | position-only error, with neighbour | position-only error, without |
|---|---|---|---|---|---|---|---|---|
| H9 | (-1, 0, 0) | 9900 | 9900 | 9900 | 0.998 | 0.0000 | 0.0000 | 0.0099 |
| H0 | (0, 0, 1) | 10440 | 10440 | 938 | 0.544 | 0.0605 | 0.0951 | 4.2041 |
| H2 | (0, 1, 0) | 10440 | 10440 | 89 | 0.581 | 0.0812 | 0.0789 | 1.9463 |
