Layer 29, p00:20. Attention mass per query on a key set: min / median / max over the 10800 query tokens of one head.

| head | logits | self | within 1 cell (≤ 27 keys) | same frame (900 keys) | same site, any frame (12 keys) | effective keys exp(entropy) |
|---|---|---|---|---|---|---|
| H9 | full | 0.000 / 0.000 / 1.000 | 0.999 / 1.000 / 1.000 | 0.000 / 0.000 / 1.000 | 0.984 / 1.000 / 1.000 | 1.0 / 1.0 / 1.1 |
| H9 | position only | 0.000 / 0.000 / 0.975 | 0.975 / 1.000 / 1.000 | 0.000 / 0.000 / 0.975 | 1.000 / 1.000 / 1.000 | 1.0 / 1.0 / 1.1 |
| H0 | full | 0.000 / 0.013 / 0.906 | 0.000 / 0.996 / 1.000 | 0.003 / 0.968 / 1.000 | 0.001 / 0.014 / 0.908 | 1.1 / 1.4 / 2082.6 |
| H0 | position only | 0.012 / 0.012 / 0.923 | 0.985 / 0.995 / 0.999 | 0.822 / 0.822 / 0.947 | 0.015 / 0.015 / 0.974 | 1.4 / 2.3 / 2.3 |
| H2 | full | 0.005 / 0.037 / 0.187 | 0.017 / 0.993 / 1.000 | 0.057 / 0.975 / 0.999 | 0.005 / 0.039 / 0.244 | 1.2 / 1.8 / 2998.6 |
| H2 | position only | 0.037 / 0.037 / 0.858 | 0.931 / 0.988 / 0.993 | 0.868 / 0.869 / 0.938 | 0.042 / 0.042 / 0.914 | 1.8 / 2.7 / 2.9 |

Fixed-offset test (one row per head; counts are query tokens; errors are over the stated query set):

| head | modal offset (dt, dh, dw) | queries with that neighbour | strongest key is the neighbour | weight on it ≥ 0.9 | smallest weight on it | hard-gather error | position-only error, with neighbour | position-only error, without |
|---|---|---|---|---|---|---|---|---|
| H9 | (-1, 0, 0) | 9900 | 9900 | 9900 | 0.992 | 0.0002 | 0.0003 | 0.0349 |
| H0 | (0, 0, 1) | 10440 | 10440 | 9654 | 0.831 | 0.0494 | 0.1160 | 4.1620 |
| H2 | (0, 1, 0) | 10440 | 10440 | 3332 | 0.734 | 0.0964 | 0.0973 | 2.2673 |
