| Method | Avg top-5 overlap | Avg latency (ms) |
|---|---|---|
| exact | 1.00 | 3.95 |
| hnsw_default_efdefault | 1.00 | 3.38 |
| hnsw_weak_efdefault | 0.72 | 2.93 |
| hnsw_default_ef16 | 1.00 | 3.21 |
| hnsw_weak_ef16 | 0.72 | 2.97 |
| hnsw_default_ef64 | 1.00 | 3.56 |
| hnsw_weak_ef64 | 0.96 | 3.06 |
| hnsw_default_ef128 | 1.00 | 3.48 |
| hnsw_weak_ef128 | 0.96 | 3.05 |
| ivf_nprobe1 | 0.84 | 0.04 |
| ivf_nprobe8 | 1.00 | 0.15 |