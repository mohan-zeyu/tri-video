**Layer level, centered** — each value is one layer's N×1536 (or N×3072) matrix; cell = `min r90 (layer) – max r90 (layer) / min r99 – max r99` over the 30 layers of that step.

| step (timestep) | attn input x | K pre-RoPE | K post-RoPE | V | [K;V] pre-RoPE (3072) | [K;V] post-RoPE (3072) | head outputs z |
|---|---|---|---|---|---|---|---|
| 1 (999) | 53 (L0) – 350 (L18) / 63 – 1016 | 20 (L28) – 160 (L4) / 64 – 580 | 6 (L28) – 159 (L15) / 17 – 753 | 28 (L0) – 178 (L18) / 57 – 628 | 29 (L0) – 177 (L21) / 57 – 696 | 7 (L28) – 208 (L15) / 23 – 949 | 22 (L27) – 161 (L2) / 171 – 549 |
| 5 (923) | 53 (L0) – 430 (L22) / 63 – 1064 | 35 (L28) – 136 (L5) / 64 – 566 | 7 (L28) – 140 (L6) / 20 – 720 | 31 (L0) – 268 (L24) / 58 – 688 | 31 (L0) – 211 (L21) / 58 – 742 | 9 (L28) – 230 (L22) / 55 – 964 | 32 (L26) – 197 (L5) / 180 – 709 |
| 10 (786) | 53 (L0) – 433 (L22) / 63 – 1061 | 36 (L1) – 120 (L5) / 64 – 550 | 7 (L28) – 134 (L16) / 21 – 707 | 31 (L0) – 288 (L24) / 58 – 702 | 31 (L0) – 210 (L21) / 58 – 745 | 9 (L28) – 220 (L22) / 72 – 952 | 44 (L26) – 203 (L24) / 156 – 790 |
| 15 (563) | 50 (L0) – 431 (L22) / 63 – 1060 | 28 (L1) – 108 (L16) / 62 – 543 | 7 (L28) – 130 (L16) / 21 – 700 | 28 (L0) – 291 (L24) / 56 – 707 | 28 (L0) – 211 (L24) / 57 – 748 | 9 (L28) – 214 (L22) / 79 – 944 | 17 (L0) – 242 (L24) / 118 – 865 |
| 20 (138) | 12 (L0) – 438 (L24) / 47 – 1065 | 7 (L0) – 122 (L8) / 28 – 571 | 8 (L28) – 118 (L16) / 21 – 697 | 14 (L0) – 266 (L22) / 33 – 690 | 14 (L0) – 213 (L24) / 35 – 732 | 9 (L28) – 211 (L24) / 60 – 931 | 9 (L0) – 244 (L24) / 60 – 896 |

**Head level, centered** — each cell of the source map is one head of one layer (N×128); table cell = `min – max r90 of 128 over the 360 heads; heads with r90 ≤ 16 / ≤ 32 / ≤ 64`.

| step | Q pre | K pre | K post | V | head output z | post-RoPE logits, K mean removed |
|---|---|---|---|---|---|---|
| 1 | 1 – 66; 11 / 48 / 356 | 3 – 69; 11 / 44 / 348 | 3 – 77; 53 / 142 / 337 | 7 – 81; 6 / 49 / 266 | 2 – 55; 244 / 335 / 360 | 2 – 30; 337 / 360 / 360 |
| 5 | 1 – 70; 8 / 38 / 349 | 6 – 68; 7 / 55 / 359 | 3 – 73; 28 / 108 / 339 | 13 – 91; 2 / 33 / 147 | 2 – 68; 134 / 255 / 356 | 2 – 26; 352 / 360 / 360 |
| 10 | 1 – 70; 8 / 41 / 346 | 5 – 68; 9 / 64 / 359 | 3 – 73; 25 / 108 / 339 | 15 – 94; 1 / 30 / 137 | 2 – 74; 109 / 232 / 352 | 2 – 27; 350 / 360 / 360 |
| 15 | 2 – 71; 11 / 44 / 339 | 6 – 67; 12 / 67 / 358 | 3 – 75; 24 / 113 / 345 | 14 – 95; 2 / 26 / 132 | 2 – 78; 96 / 223 / 341 | 2 – 28; 342 / 360 / 360 |
| 20 | 2 – 74; 22 / 55 / 325 | 4 – 68; 25 / 64 / 354 | 3 – 77; 24 / 123 / 342 | 8 – 94; 17 / 32 / 136 | 1 – 83; 79 / 203 / 331 | 1 – 28; 331 / 360 / 360 |

**K post-RoPE, one pair index across the 12 heads of a layer (N×24), centered** — number of (layer, pair) cells with r90 ≤ 4 of 24; 210 cells per band (240 for t-high).

| step | t-high | t-middle | t-low | h-high | h-middle | h-low | w-high | w-middle | w-low |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 85 | 0 | 0 | 128 | 0 | 0 | 124 | 0 | 0 |
| 5 | 78 | 0 | 0 | 115 | 0 | 0 | 88 | 0 | 0 |
| 10 | 79 | 0 | 0 | 120 | 0 | 0 | 99 | 0 | 0 |
| 15 | 82 | 1 | 0 | 135 | 0 | 0 | 107 | 1 | 1 |
| 20 | 89 | 7 | 6 | 152 | 4 | 5 | 126 | 4 | 8 |

**K pre-RoPE, one pair index across the 12 heads of a layer (N×24), centered** — number of (layer, pair) cells with r90 ≤ 4 of 24; 210 cells per band (240 for t-high).

| step | t-high | t-middle | t-low | h-high | h-middle | h-low | w-high | w-middle | w-low |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 6 | 0 | 0 | 3 | 0 | 0 | 5 | 0 | 0 |
| 5 | 7 | 0 | 0 | 1 | 0 | 0 | 1 | 0 | 0 |
| 10 | 7 | 0 | 0 | 1 | 0 | 0 | 1 | 0 | 0 |
| 15 | 9 | 1 | 0 | 1 | 0 | 0 | 1 | 1 | 1 |
| 20 | 12 | 7 | 6 | 4 | 4 | 5 | 4 | 5 | 8 |

**Q post-RoPE, one pair index across the 12 heads of a layer (N×24), centered** — number of (layer, pair) cells with r90 ≤ 4 of 24; 210 cells per band (240 for t-high).

| step | t-high | t-middle | t-low | h-high | h-middle | h-low | w-high | w-middle | w-low |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 39 | 0 | 0 | 83 | 0 | 0 | 69 | 0 | 0 |
| 5 | 45 | 0 | 0 | 68 | 0 | 0 | 41 | 0 | 0 |
| 10 | 50 | 0 | 0 | 83 | 0 | 0 | 49 | 0 | 0 |
| 15 | 52 | 0 | 0 | 104 | 1 | 0 | 65 | 1 | 0 |
| 20 | 63 | 4 | 4 | 134 | 1 | 0 | 106 | 3 | 2 |

**Q pre-RoPE, one pair index across the 12 heads of a layer (N×24), centered** — number of (layer, pair) cells with r90 ≤ 4 of 24; 210 cells per band (240 for t-high).

| step | t-high | t-middle | t-low | h-high | h-middle | h-low | w-high | w-middle | w-low |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 6 | 0 | 0 | 6 | 0 | 0 | 6 | 0 | 0 |
| 5 | 4 | 0 | 0 | 3 | 0 | 0 | 4 | 0 | 0 |
| 10 | 3 | 0 | 0 | 3 | 0 | 0 | 4 | 0 | 0 |
| 15 | 6 | 0 | 0 | 2 | 0 | 0 | 4 | 0 | 0 |
| 20 | 10 | 4 | 4 | 9 | 2 | 0 | 10 | 4 | 2 |

**K post-RoPE, inside one frequency third of one head (N×14, N×16 for t-high), centered** — number of heads (of 360) with r90 ≤ 6 dims, then the min – max r90.

| step | t-high | t-middle | t-low | h-high | h-middle | h-low | w-high | w-middle | w-low |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 144; 3 – 13 | 9; 4 – 12 | 8; 1 – 12 | 79; 2 – 12 | 9; 3 – 12 | 10; 4 – 12 | 85; 2 – 12 | 12; 1 – 12 | 12; 1 – 12 |
| 5 | 133; 3 – 14 | 7; 4 – 12 | 8; 4 – 12 | 43; 2 – 12 | 9; 3 – 12 | 6; 4 – 11 | 46; 2 – 12 | 11; 1 – 12 | 13; 4 – 11 |
| 10 | 132; 3 – 13 | 9; 4 – 12 | 14; 4 – 12 | 40; 2 – 12 | 10; 3 – 12 | 11; 4 – 12 | 38; 2 – 12 | 12; 1 – 12 | 15; 4 – 11 |
| 15 | 134; 3 – 13 | 13; 3 – 12 | 20; 4 – 12 | 40; 2 – 11 | 13; 3 – 12 | 15; 3 – 12 | 34; 2 – 12 | 14; 2 – 12 | 14; 3 – 12 |
| 20 | 151; 3 – 13 | 16; 2 – 12 | 22; 2 – 12 | 44; 2 – 11 | 19; 2 – 12 | 21; 2 – 12 | 41; 2 – 12 | 17; 2 – 12 | 16; 2 – 12 |

**K pre-RoPE, inside one frequency third of one head (N×14, N×16 for t-high), centered** — number of heads (of 360) with r90 ≤ 6 dims, then the min – max r90.

| step | t-high | t-middle | t-low | h-high | h-middle | h-low | w-high | w-middle | w-low |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 25; 1 – 13 | 8; 4 – 12 | 8; 1 – 12 | 15; 1 – 11 | 7; 2 – 12 | 10; 4 – 12 | 30; 2 – 11 | 10; 2 – 12 | 12; 1 – 12 |
| 5 | 33; 2 – 13 | 7; 4 – 12 | 8; 4 – 12 | 27; 2 – 11 | 9; 3 – 12 | 6; 4 – 11 | 42; 3 – 11 | 8; 2 – 12 | 13; 4 – 11 |
| 10 | 41; 2 – 13 | 9; 4 – 12 | 14; 4 – 12 | 29; 2 – 11 | 10; 3 – 12 | 11; 4 – 12 | 46; 2 – 11 | 10; 2 – 12 | 15; 4 – 11 |
| 15 | 50; 1 – 13 | 13; 3 – 12 | 20; 4 – 12 | 34; 2 – 11 | 13; 3 – 12 | 15; 3 – 12 | 47; 3 – 11 | 14; 2 – 12 | 14; 3 – 12 |
| 20 | 50; 1 – 13 | 17; 2 – 12 | 22; 2 – 12 | 37; 3 – 11 | 20; 2 – 12 | 21; 2 – 12 | 49; 3 – 11 | 18; 2 – 12 | 16; 2 – 12 |

**K post-RoPE: leading head principal components (of 128) needed for 90% of one pair's centered variance** — number of (layer, head, pair) cells needing ≤ 16; 2520 cells per band (2880 for t-high).

| step | t-high | t-middle | t-low | h-high | h-middle | h-low | w-high | w-middle | w-low |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 635 | 6 | 7 | 855 | 10 | 6 | 683 | 10 | 4 |
| 5 | 517 | 5 | 15 | 590 | 17 | 11 | 472 | 17 | 18 |
| 10 | 483 | 13 | 35 | 611 | 22 | 26 | 468 | 22 | 31 |
| 15 | 466 | 23 | 43 | 615 | 27 | 36 | 492 | 26 | 34 |
| 20 | 497 | 42 | 64 | 608 | 42 | 60 | 528 | 37 | 61 |

**K pre-RoPE: leading head principal components (of 128) needed for 90% of one pair's centered variance** — number of (layer, head, pair) cells needing ≤ 16; 2520 cells per band (2880 for t-high).

| step | t-high | t-middle | t-low | h-high | h-middle | h-low | w-high | w-middle | w-low |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 226 | 34 | 31 | 141 | 34 | 30 | 176 | 36 | 33 |
| 5 | 256 | 45 | 56 | 162 | 54 | 53 | 168 | 40 | 61 |
| 10 | 286 | 59 | 86 | 177 | 69 | 72 | 184 | 56 | 90 |
| 15 | 314 | 72 | 98 | 183 | 88 | 98 | 188 | 64 | 102 |
| 20 | 365 | 142 | 191 | 219 | 166 | 184 | 245 | 138 | 183 |
