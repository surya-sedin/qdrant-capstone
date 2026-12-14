# Search Algorithm & Distance Metric Comparison

All experiments run on 6,000 documents from `20newsgroups` embedded with `all-MiniLM-L6-v2` (384 dimensions, unnormalized so document norms vary from `1.01` to `4.07`, mean `2.10`) and evaluated across the 5 test queries in `queries.md`.

---

## Part 2: Distance Metrics (Cosine vs. Euclidean vs. Dot Product)

Because `embed.py` drops the final L2-normalization layer from `all-MiniLM-L6-v2`, document vectors keep different lengths (magnitudes). On **Query 1** (`"people arguing about whether God exists"`, query norm `6.11`), the exact same vectors and HNSW settings produce noticeably different top-5 rankings:

| Rank | Cosine (`docs_cosine`) | Euclidean (`docs_euclid`) | Dot Product (`docs_dot`) |
|---|---|---|---|
| 1 | `760` (`alt.atheism`, `0.6280`, norm `1.90`) | `760` (`alt.atheism`, `5.1330`) | `2418` (`soc.religion.christian`, `8.1521`, norm `2.84`) |
| 2 | `3592` (`alt.atheism`, `0.6033`, norm `1.51`) | `531` (`alt.atheism`, `5.2338`) | `4544` (`sci.med`, `7.7749`, norm `2.38`) |
| 3 | `531` (`alt.atheism`, `0.5765`, norm `1.95`) | `4544` (`sci.med`, `5.2375`) | `760` (`alt.atheism`, `7.3018`, norm `1.90`) |
| 4 | `4369` (`alt.atheism`, `0.5649`) | `3592` (`alt.atheism`, `5.3352`) | `4700` (`talk.religion.misc`, `7.1534`) |
| 5 | `2694` (`alt.atheism`, `0.5409`) | `2694` (`alt.atheism`, `5.3530`) | `531` (`alt.atheism`, `6.8725`) |

**Why the rankings differ:**
- **Cosine similarity** measures only the **angle** between vectors (`(a · b) / (‖a‖‖b‖)`), ignoring magnitude. Every top-5 hit (`760`, `3592`, `531`, `4369`, `2694`) comes from `alt.atheism`.
- **Dot product** equals `‖a‖‖b‖ cos(θ)`, so it rewards **larger vector magnitude** alongside small angle. Document `2418` (`soc.religion.christian`) has a weaker cosine similarity (`0.4692`) than `760` (`0.6280`), yet its large norm (`2.84` vs. `1.90`) boosts its dot product to `8.1521`, pushing it to rank #1 while short-norm `3592` (`1.51`) drops out of the top 5.
- **Euclidean distance** (`‖a - b‖`) measures **straight-line distance** in 384-D space, so it is sensitive to both angle and length mismatch relative to the query (`norm = 6.11`), pulling `4544` (`norm = 2.38`, `5.2375`) ahead of `3592` (`norm = 1.51`, `5.3352`).

---

## Part 3: HNSW Configurations vs. Exact Search

In Qdrant, `full_scan_threshold` was lowered to `10` KB (from the `10000` KB default) so queries actually traverse the HNSW graph rather than falling back to brute-force scan on small segments.

| Method | Config (`m`, `ef_construct`, `ef`) | Avg top-5 overlap | Avg latency (ms) |
|---|---|---|---|
| `exact` | brute-force (`exact=True`) | 1.00 | 3.95 |
| `hnsw_default_efdefault` | `m=16`, `ef_construct=100`, default `ef` | 1.00 | 3.38 |
| `hnsw_default_ef16` | `m=16`, `ef_construct=100`, `ef=16` | 1.00 | 3.21 |
| `hnsw_default_ef64` | `m=16`, `ef_construct=100`, `ef=64` | 1.00 | 3.56 |
| `hnsw_default_ef128` | `m=16`, `ef_construct=100`, `ef=128` | 1.00 | 3.48 |
| `hnsw_weak_efdefault` | `m=4`, `ef_construct=8`, default `ef` | 0.72 | 2.93 |
| `hnsw_weak_ef16` | `m=4`, `ef_construct=8`, `ef=16` | 0.72 | 2.97 |
| `hnsw_weak_ef64` | `m=4`, `ef_construct=8`, `ef=64` | 0.96 | 3.06 |
| `hnsw_weak_ef128` | `m=4`, `ef_construct=8`, `ef=128` | 0.96 | 3.05 |

---

## Part 5: Combined Comparison & Findings

| Method | Avg top-5 overlap | Avg latency (ms) |
|---|---|---|
| `exact` (Qdrant brute-force) | 1.00 | 3.95 |
| `hnsw_default_efdefault` | 1.00 | 3.38 |
| `hnsw_default_ef16` | 1.00 | 3.21 |
| `hnsw_default_ef64` | 1.00 | 3.56 |
| `hnsw_default_ef128` | 1.00 | 3.48 |
| `hnsw_weak_efdefault` | 0.72 | 2.93 |
| `hnsw_weak_ef16` | 0.72 | 2.97 |
| `hnsw_weak_ef64` | 0.96 | 3.06 |
| `hnsw_weak_ef128` | 0.96 | 3.05 |
| `ivf_nprobe1` (custom IVF, 80 clusters) | 0.84 | 0.04 |
| `ivf_nprobe8` (custom IVF, 80 clusters) | 1.00 | 0.15 |

*(Note: `ivf_*` runs in-process on NumPy arrays, whereas Qdrant timings include local HTTP round-trip overhead, so compare latency trends within each engine rather than raw milliseconds across them.)*

### Speed/Accuracy Tradeoff & Metric vs. Index Separation

Both approximate methods traded latency for recall as we gave them more search-time work, and **custom IVF reached `1.00` overlap** (`0.84` at `nprobe=1` to `1.00` at `nprobe=8`), whereas the **under-tuned HNSW graph (`hnsw_weak`) climbed from `0.72` at `ef=16` to `0.96` at `ef=64` and plateaued at `0.96` at `ef=128`**. In IVF (`80` k-means clusters), `nprobe=1` searches only the single nearest Voronoi cell; when a query sits near a cluster boundary (such as Query 0 at `0.4` overlap or Query 3 at `0.8`), true nearest neighbors that fell into adjacent cells are missed. Raising `nprobe=8` inspects 10% of the clusters (~4× slower: `0.04` ms to `0.15` ms) and recovers all exact top-5 results. In `hnsw_weak` (`m=4, ef_construct=8`), raising `ef` from `16` to `64` widens the greedy beam during graph traversal and closes most misses, but because the graph itself was built with too few edges (`m=4`) and a narrow construction beam (`ef_construct=8`), Query 4's missing neighbor remains unreachable even at `ef=128`. By contrast, the default HNSW collection (`m=16, ef_construct=100`) already holds `1.00` overlap at `ef=16` while staying faster than exact scan (`3.21` ms vs. `3.95` ms).

Finally, Part 2 proves that **distance metric choice and index choice are independent decisions**: on Query 1, `docs_cosine`, `docs_euclid`, and `docs_dot` held the exact same 6,000 vectors and default HNSW parameters, yet `dot` ranked document `2418` (`soc.religion.christian`) first due to vector magnitude while `cosine` ranked `760` (`alt.atheism`) first. An index (HNSW or IVF) only approximates whichever distance function you configured; it does not define what "similar" means.
