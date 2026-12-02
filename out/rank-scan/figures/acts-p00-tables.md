**Layer level, centered** — each value is one layer's N×1536 (or N×3072) matrix; cell = `min r90 (layer) – max r90 (layer) / min r99 – max r99` over the 30 layers of that step.

| step (timestep) | attn input x | K pre-RoPE | K post-RoPE | V | [K;V] pre-RoPE (3072) | [K;V] post-RoPE (3072) | head outputs z |
|---|---|---|---|---|---|---|---|
| 1 (999) | 53 (L0) – 342 (L7) / 63 – 988 | 18 (L28) – 159 (L4) / 64 – 582 | 6 (L28) – 146 (L6) / 17 – 710 | 28 (L0) – 167 (L18) / 57 – 589 | 29 (L0) – 170 (L5) / 57 – 694 | 6 (L28) – 181 (L15) / 23 – 899 | 23 (L27) – 156 (L2) / 153 – 510 |
| 10 (786) | 53 (L0) – 526 (L22) / 63 – 1123 | 50 (L1) – 162 (L5) / 64 – 607 | 7 (L28) – 161 (L6) / 21 – 755 | 32 (L0) – 302 (L23) / 58 – 737 | 32 (L0) – 285 (L21) / 59 – 850 | 10 (L28) – 292 (L22) / 81 – 1035 | 68 (L0) – 375 (L24) / 173 – 1004 |
| 20 (138) | 21 (L0) – 412 (L23) / 53 – 1043 | 14 (L0) – 146 (L8) / 42 – 587 | 8 (L28) – 128 (L14) / 21 – 727 | 17 (L0) – 274 (L23) / 39 – 699 | 17 (L0) – 223 (L21) / 39 – 765 | 10 (L28) – 214 (L22) / 62 – 933 | 13 (L0) – 315 (L24) / 86 – 881 |

**Head level, centered** — each cell of the source map is one head of one layer (N×128); table cell = `min – max r90 of 128 over the 360 heads; heads with r90 ≤ 16 / ≤ 32 / ≤ 64`.

| step | Q pre | K pre | K post | V | head output z | post-RoPE logits, K mean removed |
|---|---|---|---|---|---|---|
| 1 | 1 – 66; 12 / 51 / 355 | 2 – 69; 13 / 51 / 349 | 3 – 76; 52 / 160 / 341 | 7 – 79; 5 / 51 / 277 | 2 – 54; 252 / 338 / 360 | 1 – 30; 340 / 360 / 360 |
| 10 | 2 – 76; 7 / 30 / 284 | 11 – 71; 4 / 27 / 345 | 3 – 79; 27 / 108 / 300 | 15 – 96; 1 / 16 / 86 | 2 – 87; 96 / 176 / 313 | 2 – 31; 304 / 360 / 360 |
| 20 | 2 – 73; 19 / 42 / 309 | 5 – 69; 15 / 43 / 350 | 3 – 77; 26 / 126 / 340 | 10 – 93; 12 / 23 / 97 | 2 – 86; 77 / 152 / 310 | 2 – 32; 293 / 360 / 360 |

**K post-RoPE, one pair index across the 12 heads of a layer (N×24), centered** — number of (layer, pair) cells with r90 ≤ 4 of 24; 210 cells per band (240 for t-high).

| step | t-high | t-middle | t-low | h-high | h-middle | h-low | w-high | w-middle | w-low |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 95 | 0 | 0 | 131 | 0 | 0 | 137 | 0 | 0 |
| 10 | 69 | 0 | 0 | 126 | 0 | 0 | 128 | 0 | 0 |
| 20 | 82 | 3 | 0 | 153 | 0 | 0 | 153 | 1 | 2 |

**K pre-RoPE, one pair index across the 12 heads of a layer (N×24), centered** — number of (layer, pair) cells with r90 ≤ 4 of 24; 210 cells per band (240 for t-high).

| step | t-high | t-middle | t-low | h-high | h-middle | h-low | w-high | w-middle | w-low |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 7 | 0 | 0 | 3 | 0 | 0 | 5 | 0 | 0 |
| 10 | 6 | 0 | 0 | 1 | 0 | 0 | 4 | 0 | 0 |
| 20 | 8 | 3 | 0 | 4 | 0 | 0 | 5 | 1 | 2 |

**Q post-RoPE, one pair index across the 12 heads of a layer (N×24), centered** — number of (layer, pair) cells with r90 ≤ 4 of 24; 210 cells per band (240 for t-high).

| step | t-high | t-middle | t-low | h-high | h-middle | h-low | w-high | w-middle | w-low |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 42 | 0 | 0 | 82 | 0 | 0 | 80 | 0 | 0 |
| 10 | 36 | 0 | 0 | 84 | 0 | 0 | 81 | 1 | 0 |
| 20 | 65 | 2 | 0 | 144 | 1 | 0 | 142 | 2 | 1 |

**Q pre-RoPE, one pair index across the 12 heads of a layer (N×24), centered** — number of (layer, pair) cells with r90 ≤ 4 of 24; 210 cells per band (240 for t-high).

| step | t-high | t-middle | t-low | h-high | h-middle | h-low | w-high | w-middle | w-low |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 6 | 0 | 0 | 6 | 0 | 0 | 7 | 0 | 0 |
| 10 | 0 | 0 | 0 | 3 | 0 | 0 | 5 | 0 | 0 |
| 20 | 5 | 2 | 0 | 3 | 0 | 0 | 11 | 2 | 1 |

**K post-RoPE, inside one frequency third of one head (N×14, N×16 for t-high), centered** — number of heads (of 360) with r90 ≤ 6 dims, then the min – max r90.

| step | t-high | t-middle | t-low | h-high | h-middle | h-low | w-high | w-middle | w-low |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 152; 3 – 13 | 9; 3 – 12 | 8; 1 – 12 | 86; 2 – 12 | 10; 2 – 12 | 10; 4 – 12 | 90; 2 – 12 | 14; 1 – 12 | 11; 1 – 12 |
| 10 | 108; 3 – 14 | 4; 4 – 12 | 7; 4 – 12 | 44; 2 – 12 | 6; 3 – 12 | 5; 4 – 12 | 43; 2 – 12 | 11; 1 – 12 | 9; 4 – 12 |
| 20 | 125; 3 – 14 | 11; 3 – 12 | 12; 4 – 12 | 54; 2 – 12 | 13; 2 – 12 | 12; 3 – 12 | 54; 2 – 11 | 15; 2 – 12 | 11; 3 – 12 |

**K pre-RoPE, inside one frequency third of one head (N×14, N×16 for t-high), centered** — number of heads (of 360) with r90 ≤ 6 dims, then the min – max r90.

| step | t-high | t-middle | t-low | h-high | h-middle | h-low | w-high | w-middle | w-low |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 26; 1 – 13 | 8; 3 – 12 | 8; 1 – 12 | 21; 1 – 11 | 7; 2 – 12 | 10; 4 – 12 | 35; 2 – 11 | 10; 2 – 12 | 11; 1 – 12 |
| 10 | 25; 1 – 13 | 5; 4 – 12 | 7; 4 – 12 | 28; 3 – 11 | 7; 3 – 12 | 5; 4 – 12 | 36; 3 – 11 | 8; 2 – 12 | 9; 4 – 12 |
| 20 | 40; 1 – 13 | 12; 2 – 12 | 12; 4 – 12 | 36; 2 – 11 | 13; 2 – 12 | 12; 3 – 12 | 45; 2 – 11 | 15; 2 – 12 | 11; 3 – 12 |

**K post-RoPE: leading head principal components (of 128) needed for 90% of one pair's centered variance** — number of (layer, head, pair) cells needing ≤ 16; 2520 cells per band (2880 for t-high).

| step | t-high | t-middle | t-low | h-high | h-middle | h-low | w-high | w-middle | w-low |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 681 | 8 | 8 | 857 | 12 | 7 | 776 | 14 | 6 |
| 10 | 404 | 1 | 3 | 676 | 6 | 3 | 622 | 11 | 2 |
| 20 | 430 | 6 | 12 | 770 | 12 | 9 | 696 | 16 | 10 |

**K pre-RoPE: leading head principal components (of 128) needed for 90% of one pair's centered variance** — number of (layer, head, pair) cells needing ≤ 16; 2520 cells per band (2880 for t-high).

| step | t-high | t-middle | t-low | h-high | h-middle | h-low | w-high | w-middle | w-low |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 224 | 38 | 34 | 168 | 42 | 38 | 199 | 47 | 41 |
| 10 | 236 | 11 | 15 | 162 | 27 | 17 | 190 | 22 | 18 |
| 20 | 325 | 80 | 89 | 187 | 89 | 84 | 230 | 92 | 83 |
