# Mixed KV pool comparison

Each row summarizes one measured arm. Slot-wait medians include only requests with a recorded denial, and their counts are shown alongside. Queue medians include every request of that size.

| Repeat | Routing | Tier | Topology | Offered | Long / short turns | D0 / D1 / D2 turns | P peak | P slot waits L/S | Median wait L/S (ms) | Median queue L/S (ms) | P capacity evictions | NIXL MiB | GPU → LMCache / LMCache → GPU MiB | Disk read/write MiB |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | fixed_d0 | memory | per_engine | 1 | 3/0 | 3/0/0 | 65 | 0/0 | —/— | 6.136/— | 26 | 355.50 | 720.00/0.00 | 0.00/0.00 |
| 1 | fixed_d0 | memory | per_engine | 2 | 6/0 | 6/0/0 | 130 | 0/0 | —/— | 11.593/— | 183 | 713.25 | 1440.00/0.00 | 0.00/0.00 |
| 1 | fixed_d0 | memory | per_engine | 3 | 6/3 | 9/0/0 | 130 | 0/3 | —/595.515 | 10.934/606.569 | 209 | 780.75 | 1440.00/0.00 | 0.00/0.00 |
| 1 | fixed_d0 | memory | per_engine | 4 | 9/3 | 12/0/0 | 130 | 2/2 | 345.991/741.838 | 12.995/590.053 | 418 | 1296.00 | 2160.00/108.00 | 0.00/0.00 |
| 1 | fixed_d0 | memory | per_engine | 5 | 9/6 | 15/0/0 | 130 | 4/1 | 540.910/455.377 | 12.779/557.679 | 446 | 1365.75 | 2160.00/108.00 | 0.00/0.00 |
| 1 | fixed_d0 | memory | per_engine | 6 | 12/6 | 18/0/0 | 130 | 5/1 | 446.957/913.824 | 236.156/234.553 | 637 | 1806.75 | 2880.00/180.00 | 0.00/0.00 |
| 1 | fixed_d0 | memory | shared_engine | 1 | 3/0 | 3/0/0 | 65 | 0/0 | —/— | 10.368/— | 26 | 355.50 | 360.00/0.00 | 0.00/0.00 |
| 1 | fixed_d0 | memory | shared_engine | 2 | 6/0 | 6/0/0 | 130 | 0/0 | —/— | 11.758/— | 183 | 713.25 | 720.00/0.00 | 0.00/0.00 |
| 1 | fixed_d0 | memory | shared_engine | 3 | 6/3 | 9/0/0 | 130 | 2/1 | 299.500/886.341 | 11.292/10.130 | 224 | 776.25 | 720.00/36.00 | 0.00/0.00 |
| 1 | fixed_d0 | memory | shared_engine | 4 | 9/3 | 12/0/0 | 130 | 4/1 | 311.940/916.783 | 16.394/19.606 | 419 | 1273.50 | 1080.00/108.00 | 0.00/0.00 |
| 1 | fixed_d0 | memory | shared_engine | 5 | 9/6 | 15/0/0 | 130 | 4/1 | 359.857/897.283 | 17.227/249.301 | 445 | 1363.50 | 1080.00/108.00 | 0.00/0.00 |
| 1 | fixed_d0 | memory | shared_engine | 6 | 12/6 | 18/0/0 | 130 | 6/1 | 467.277/908.000 | 20.352/469.890 | 655 | 1802.25 | 1440.00/216.00 | 0.00/0.00 |
| 1 | fixed_d0 | disk | per_engine | 1 | 3/0 | 3/0/0 | 65 | 0/0 | —/— | 6.905/— | 26 | 355.50 | 720.00/0.00 | 0.00/720.00 |
| 1 | fixed_d0 | disk | per_engine | 2 | 6/0 | 6/0/0 | 130 | 0/0 | —/— | 14.485/— | 183 | 713.25 | 1440.00/0.00 | 0.00/1440.00 |
| 1 | fixed_d0 | disk | per_engine | 3 | 6/3 | 9/0/0 | 130 | 2/1 | 398.335/429.115 | 74.016/9.471 | 224 | 814.50 | 1440.00/36.00 | 72.00/1440.00 |
| 1 | fixed_d0 | disk | per_engine | 4 | 9/3 | 12/0/0 | 130 | 5/0 | 326.816/— | 370.648/9.122 | 419 | 1257.75 | 2160.00/108.00 | 216.00/2160.00 |
| 1 | fixed_d0 | disk | per_engine | 5 | 9/6 | 15/0/0 | 130 | 6/0 | 292.473/— | 437.112/8.423 | 465 | 1327.50 | 2160.00/144.00 | 252.00/2160.00 |
| 1 | fixed_d0 | disk | per_engine | 6 | 12/6 | 18/0/0 | 130 | 7/0 | 485.930/— | 538.346/9.383 | 642 | 1806.75 | 2880.00/180.00 | 396.00/2880.00 |
| 1 | fixed_d0 | disk | shared_engine | 1 | 3/0 | 3/0/0 | 65 | 0/0 | —/— | 8.407/— | 26 | 355.50 | 720.00/0.00 | 0.00/360.00 |
| 1 | fixed_d0 | disk | shared_engine | 2 | 6/0 | 6/0/0 | 130 | 0/0 | —/— | 14.587/— | 183 | 713.25 | 972.00/0.00 | 0.00/720.00 |
| 1 | fixed_d0 | disk | shared_engine | 3 | 6/3 | 9/0/0 | 75 | 3/0 | 245.474/— | 214.474/6.595 | 230 | 816.75 | 1080.00/72.00 | 144.00/720.00 |
| 1 | fixed_d0 | disk | shared_engine | 4 | 9/3 | 12/0/0 | 130 | 3/1 | 425.280/584.554 | 359.871/7.429 | 418 | 1255.50 | 1800.00/108.00 | 216.00/1080.00 |
| 1 | fixed_d0 | disk | shared_engine | 5 | 9/6 | 15/0/0 | 130 | 4/0 | 426.035/— | 423.543/8.167 | 429 | 1287.00 | 1584.00/72.00 | 144.00/1080.00 |
| 1 | fixed_d0 | disk | shared_engine | 6 | 12/6 | 18/0/0 | 130 | 8/0 | 358.687/— | 458.904/9.090 | 640 | 1766.25 | 2088.00/180.00 | 360.00/1440.00 |
| 1 | least_inflight | memory | per_engine | 1 | 3/0 | 3/0/0 | 65 | 0/0 | —/— | 8.847/— | 26 | 355.50 | 720.00/0.00 | 0.00/0.00 |
| 1 | least_inflight | memory | per_engine | 2 | 6/0 | 3/3/0 | 130 | 0/0 | —/— | 11.900/— | 183 | 713.25 | 1440.00/0.00 | 0.00/0.00 |
| 1 | least_inflight | memory | per_engine | 3 | 6/3 | 3/3/3 | 130 | 0/3 | —/628.880 | 10.148/639.974 | 209 | 774.00 | 1440.00/0.00 | 0.00/0.00 |
| 1 | least_inflight | memory | per_engine | 4 | 9/3 | 4/4/4 | 130 | 5/1 | 249.950/907.997 | 15.619/20.630 | 438 | 1212.75 | 2232.00/144.00 | 0.00/0.00 |
| 1 | least_inflight | memory | per_engine | 5 | 9/6 | 6/4/5 | 130 | 3/2 | 720.653/356.569 | 11.812/599.067 | 447 | 1237.50 | 2196.00/108.00 | 0.00/0.00 |
| 1 | least_inflight | memory | per_engine | 6 | 12/6 | 6/7/5 | 130 | 5/2 | 558.862/797.105 | 21.658/764.896 | 657 | 1633.50 | 2952.00/216.00 | 0.00/0.00 |
| 1 | least_inflight | memory | shared_engine | 1 | 3/0 | 3/0/0 | 65 | 0/0 | —/— | 6.898/— | 26 | 355.50 | 360.00/0.00 | 0.00/0.00 |
| 1 | least_inflight | memory | shared_engine | 2 | 6/0 | 3/3/0 | 130 | 0/0 | —/— | 11.203/— | 183 | 713.25 | 720.00/0.00 | 0.00/0.00 |
| 1 | least_inflight | memory | shared_engine | 3 | 6/3 | 3/3/3 | 130 | 1/2 | 52.519/763.374 | 12.608/607.106 | 223 | 774.00 | 720.00/36.00 | 0.00/0.00 |
| 1 | least_inflight | memory | shared_engine | 4 | 9/3 | 6/3/3 | 130 | 3/3 | 516.841/442.492 | 13.157/547.258 | 439 | 1129.50 | 1080.00/144.00 | 0.00/0.00 |
| 1 | least_inflight | memory | shared_engine | 5 | 9/6 | 5/6/4 | 130 | 3/2 | 347.985/634.707 | 19.462/479.690 | 446 | 1233.00 | 1080.00/108.00 | 0.00/0.00 |
| 1 | least_inflight | memory | shared_engine | 6 | 12/6 | 6/6/6 | 130 | 7/1 | 340.597/919.427 | 183.481/186.022 | 656 | 1545.75 | 1440.00/216.00 | 0.00/0.00 |
| 1 | least_inflight | disk | per_engine | 1 | 3/0 | 3/0/0 | 65 | 0/0 | —/— | 8.762/— | 26 | 355.50 | 720.00/0.00 | 0.00/720.00 |
| 1 | least_inflight | disk | per_engine | 2 | 6/0 | 3/3/0 | 130 | 0/0 | —/— | 14.265/— | 183 | 713.25 | 1440.00/0.00 | 0.00/1440.00 |
| 1 | least_inflight | disk | per_engine | 3 | 6/3 | 3/3/3 | 130 | 2/1 | 124.371/237.496 | 37.519/17.872 | 225 | 774.00 | 1440.00/36.00 | 36.00/1440.00 |
| 1 | least_inflight | disk | per_engine | 4 | 9/3 | 6/3/3 | 130 | 5/0 | 235.746/— | 373.163/9.322 | 428 | 1255.50 | 2268.00/144.00 | 144.00/2268.00 |
| 1 | least_inflight | disk | per_engine | 5 | 9/6 | 6/5/4 | 130 | 5/0 | 320.805/— | 514.436/9.922 | 447 | 1235.25 | 2196.00/108.00 | 108.00/2196.00 |
| 1 | least_inflight | disk | per_engine | 6 | 12/6 | 6/6/6 | 130 | 8/1 | 339.394/955.342 | 466.590/8.644 | 639 | 1791.00 | 3024.00/180.00 | 252.00/3024.00 |
| 1 | least_inflight | disk | shared_engine | 1 | 3/0 | 3/0/0 | 65 | 0/0 | —/— | 8.615/— | 26 | 355.50 | 612.00/0.00 | 0.00/360.00 |
| 1 | least_inflight | disk | shared_engine | 2 | 6/0 | 3/3/0 | 130 | 0/0 | —/— | 18.147/— | 183 | 713.25 | 828.00/0.00 | 0.00/720.00 |
| 1 | least_inflight | disk | shared_engine | 3 | 6/3 | 3/3/3 | 130 | 3/0 | 245.829/— | 122.306/6.296 | 235 | 774.00 | 1080.00/72.00 | 72.00/720.00 |
| 1 | least_inflight | disk | shared_engine | 4 | 9/3 | 4/4/4 | 130 | 4/1 | 439.458/577.203 | 424.455/7.059 | 402 | 1212.75 | 1440.00/72.00 | 144.00/1080.00 |
| 1 | least_inflight | disk | shared_engine | 5 | 9/6 | 6/4/5 | 130 | 5/1 | 402.019/615.828 | 313.760/9.137 | 448 | 1239.75 | 1584.00/108.00 | 144.00/1080.00 |
| 1 | least_inflight | disk | shared_engine | 6 | 12/6 | 6/6/6 | 130 | 9/0 | 342.361/— | 492.817/8.947 | 641 | 1750.50 | 2412.00/180.00 | 360.00/1440.00 |

## Observed admission sequences

Counts refer to distinct turns or, for queue stops, distinct short/long pairs. An em dash indicates missing hooks for that observation.

| Repeat | Routing | Tier | Topology | Offered | Short needed 10 at 0 | Long needed 65 at 55 | Short release supplied 10 before long grant | Short behind waiting-scan stop |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | fixed_d0 | memory | per_engine | 1 | 0 | 0 | 0 | 0 |
| 1 | fixed_d0 | memory | per_engine | 2 | 0 | 0 | 0 | 0 |
| 1 | fixed_d0 | memory | per_engine | 3 | 3 | 0 | 0 | 0 |
| 1 | fixed_d0 | memory | per_engine | 4 | 2 | 1 | 1 | 0 |
| 1 | fixed_d0 | memory | per_engine | 5 | 1 | 1 | 0 | 1 |
| 1 | fixed_d0 | memory | per_engine | 6 | 1 | 2 | 0 | 1 |
| 1 | fixed_d0 | memory | shared_engine | 1 | 0 | 0 | 0 | 0 |
| 1 | fixed_d0 | memory | shared_engine | 2 | 0 | 0 | 0 | 0 |
| 1 | fixed_d0 | memory | shared_engine | 3 | 1 | 2 | 0 | 0 |
| 1 | fixed_d0 | memory | shared_engine | 4 | 1 | 3 | 2 | 0 |
| 1 | fixed_d0 | memory | shared_engine | 5 | 1 | 2 | 1 | 2 |
| 1 | fixed_d0 | memory | shared_engine | 6 | 1 | 2 | 1 | 2 |
| 1 | fixed_d0 | disk | per_engine | 1 | 0 | 0 | 0 | 0 |
| 1 | fixed_d0 | disk | per_engine | 2 | 0 | 0 | 0 | 0 |
| 1 | fixed_d0 | disk | per_engine | 3 | 1 | 2 | 0 | 0 |
| 1 | fixed_d0 | disk | per_engine | 4 | 0 | 5 | 0 | 0 |
| 1 | fixed_d0 | disk | per_engine | 5 | 0 | 0 | 0 | 0 |
| 1 | fixed_d0 | disk | per_engine | 6 | 0 | 0 | 0 | 0 |
| 1 | fixed_d0 | disk | shared_engine | 1 | 0 | 0 | 0 | 0 |
| 1 | fixed_d0 | disk | shared_engine | 2 | 0 | 0 | 0 | 0 |
| 1 | fixed_d0 | disk | shared_engine | 3 | 0 | 3 | 0 | 0 |
| 1 | fixed_d0 | disk | shared_engine | 4 | 1 | 2 | 0 | 0 |
| 1 | fixed_d0 | disk | shared_engine | 5 | 0 | 0 | 0 | 0 |
| 1 | fixed_d0 | disk | shared_engine | 6 | 0 | 0 | 0 | 0 |
| 1 | least_inflight | memory | per_engine | 1 | 0 | 0 | 0 | 0 |
| 1 | least_inflight | memory | per_engine | 2 | 0 | 0 | 0 | 0 |
| 1 | least_inflight | memory | per_engine | 3 | 3 | 0 | 0 | 0 |
| 1 | least_inflight | memory | per_engine | 4 | 1 | 1 | 0 | 0 |
| 1 | least_inflight | memory | per_engine | 5 | 2 | 1 | 0 | 0 |
| 1 | least_inflight | memory | per_engine | 6 | 2 | 2 | 0 | 1 |
| 1 | least_inflight | memory | shared_engine | 1 | 0 | 0 | 0 | 0 |
| 1 | least_inflight | memory | shared_engine | 2 | 0 | 0 | 0 | 0 |
| 1 | least_inflight | memory | shared_engine | 3 | 2 | 1 | 1 | 0 |
| 1 | least_inflight | memory | shared_engine | 4 | 3 | 1 | 0 | 0 |
| 1 | least_inflight | memory | shared_engine | 5 | 2 | 2 | 0 | 2 |
| 1 | least_inflight | memory | shared_engine | 6 | 1 | 3 | 1 | 2 |
| 1 | least_inflight | disk | per_engine | 1 | 0 | 0 | 0 | 0 |
| 1 | least_inflight | disk | per_engine | 2 | 0 | 0 | 0 | 0 |
| 1 | least_inflight | disk | per_engine | 3 | 1 | 2 | 2 | 0 |
| 1 | least_inflight | disk | per_engine | 4 | 0 | 4 | 2 | 0 |
| 1 | least_inflight | disk | per_engine | 5 | 0 | 1 | 1 | 0 |
| 1 | least_inflight | disk | per_engine | 6 | 1 | 2 | 2 | 0 |
| 1 | least_inflight | disk | shared_engine | 1 | 0 | 0 | 0 | 0 |
| 1 | least_inflight | disk | shared_engine | 2 | 0 | 0 | 0 | 0 |
| 1 | least_inflight | disk | shared_engine | 3 | 0 | 3 | 1 | 0 |
| 1 | least_inflight | disk | shared_engine | 4 | 1 | 3 | 1 | 0 |
| 1 | least_inflight | disk | shared_engine | 5 | 1 | 0 | 0 | 0 |
| 1 | least_inflight | disk | shared_engine | 6 | 0 | 3 | 3 | 0 |

## Fixed D0 versus least-inflight

| Repeat | Tier | Topology | Offered | Output hashes equal / paired | Routed D0 / D1 / D2 turns | P capacity evictions fixed / routed | NIXL MiB fixed / routed |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | memory | per_engine | 1 | 3/3 | 3/0/0 | 26/26 | 355.50/355.50 |
| 1 | memory | per_engine | 2 | 6/6 | 3/3/0 | 183/183 | 713.25/713.25 |
| 1 | memory | per_engine | 3 | 9/9 | 3/3/3 | 209/209 | 780.75/774.00 |
| 1 | memory | per_engine | 4 | 12/12 | 4/4/4 | 418/438 | 1296.00/1212.75 |
| 1 | memory | per_engine | 5 | 15/15 | 6/4/5 | 446/447 | 1365.75/1237.50 |
| 1 | memory | per_engine | 6 | 18/18 | 6/7/5 | 637/657 | 1806.75/1633.50 |
| 1 | memory | shared_engine | 1 | 3/3 | 3/0/0 | 26/26 | 355.50/355.50 |
| 1 | memory | shared_engine | 2 | 6/6 | 3/3/0 | 183/183 | 713.25/713.25 |
| 1 | memory | shared_engine | 3 | 9/9 | 3/3/3 | 224/223 | 776.25/774.00 |
| 1 | memory | shared_engine | 4 | 12/12 | 6/3/3 | 419/439 | 1273.50/1129.50 |
| 1 | memory | shared_engine | 5 | 15/15 | 5/6/4 | 445/446 | 1363.50/1233.00 |
| 1 | memory | shared_engine | 6 | 18/18 | 6/6/6 | 655/656 | 1802.25/1545.75 |
| 1 | disk | per_engine | 1 | 3/3 | 3/0/0 | 26/26 | 355.50/355.50 |
| 1 | disk | per_engine | 2 | 6/6 | 3/3/0 | 183/183 | 713.25/713.25 |
| 1 | disk | per_engine | 3 | 9/9 | 3/3/3 | 224/225 | 814.50/774.00 |
| 1 | disk | per_engine | 4 | 12/12 | 6/3/3 | 419/428 | 1257.75/1255.50 |
| 1 | disk | per_engine | 5 | 15/15 | 6/5/4 | 465/447 | 1327.50/1235.25 |
| 1 | disk | per_engine | 6 | 18/18 | 6/6/6 | 642/639 | 1806.75/1791.00 |
| 1 | disk | shared_engine | 1 | 3/3 | 3/0/0 | 26/26 | 355.50/355.50 |
| 1 | disk | shared_engine | 2 | 6/6 | 3/3/0 | 183/183 | 713.25/713.25 |
| 1 | disk | shared_engine | 3 | 9/9 | 3/3/3 | 230/235 | 816.75/774.00 |
| 1 | disk | shared_engine | 4 | 12/12 | 4/4/4 | 418/402 | 1255.50/1212.75 |
| 1 | disk | shared_engine | 5 | 15/15 | 6/4/5 | 429/448 | 1287.00/1239.75 |
| 1 | disk | shared_engine | 6 | 18/18 | 6/6/6 | 640/641 | 1766.25/1750.50 |
