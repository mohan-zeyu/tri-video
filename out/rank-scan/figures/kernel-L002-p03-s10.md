Layer 2, p03:10. Attention mass per query on a key set: min / median / max over the 10800 query tokens of one head.

| head | logits | self | within 1 cell (≤ 27 keys) | same frame (900 keys) | same site, any frame (12 keys) | effective keys exp(entropy) |
|---|---|---|---|---|---|---|
| H3 | full | 0.000 / 0.006 / 0.285 | 0.059 / 0.969 / 0.997 | 0.121 / 0.856 / 0.995 | 0.000 / 0.007 / 0.492 | 1.2 / 3.0 / 512.8 |
| H3 | position only | 0.006 / 0.006 / 0.408 | 0.485 / 0.939 / 0.969 | 0.731 / 0.732 / 0.846 | 0.008 / 0.008 / 0.482 | 2.4 / 4.6 / 16.4 |
| H11 | full | 0.000 / 0.002 / 0.218 | 0.003 / 0.886 / 0.997 | 0.016 / 0.783 / 0.998 | 0.000 / 0.003 / 0.270 | 1.2 / 3.4 / 3556.7 |
| H11 | position only | 0.002 / 0.002 / 0.253 | 0.313 / 0.868 / 0.959 | 0.655 / 0.660 / 0.782 | 0.003 / 0.003 / 0.324 | 2.4 / 5.0 / 19.9 |
| H4 | full | 0.000 / 0.007 / 0.148 | 0.005 / 0.901 / 0.998 | 0.001 / 0.008 / 0.508 | 0.001 / 0.911 / 0.987 | 1.1 / 2.3 / 2908.9 |
| H4 | position only | 0.015 / 0.016 / 0.317 | 0.340 / 0.838 / 0.972 | 0.019 / 0.019 / 0.348 | 0.829 / 0.832 / 0.911 | 1.9 / 3.8 / 8.3 |

Fixed-offset test (one row per head; counts are query tokens; errors are over the stated query set):

| head | modal offset (dt, dh, dw) | queries with that neighbour | strongest key is the neighbour | weight on it ≥ 0.9 | smallest weight on it | hard-gather error | position-only error, with neighbour | position-only error, without |
|---|---|---|---|---|---|---|---|---|
| H3 | (0, -1, 0) | 10440 | 10440 | 144 | 0.384 | 0.2279 | 0.1376 | 0.6651 |
| H11 | (0, 0, -1) | 10440 | 10439 | 832 | 0.223 | 0.2983 | 0.1939 | 0.9804 |
| H4 | (1, 0, 0) | 9900 | 9900 | 969 | 0.423 | 0.2010 | 0.1295 | 0.9183 |
