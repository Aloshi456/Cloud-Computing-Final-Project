### Job A (median seconds; ✓ = every run matched the single-node output)

| impl | cases | 1w | 2w | 4w | 8w |
|---|---:|---:|---:|---:|---:|
| hadoop/combiner | 600 | 2.69 ✓ | 2.75 ✓ | 2.70 ✓ | 2.73 ✓ |
| hadoop/combiner | 10K | 2.73 ✓ | 2.74 ✓ | 3.78 ✓ | 3.78 ✓ |
| hadoop/combiner | 100K | 3.74 ✓ | 4.12 ✓ | 4.60 ✓ | 4.19 ✓ |
| hadoop/combiner | 1M | 6.57 ✓ | 4.56 ✓ | 4.90 ✓ | 4.77 ✓ |
| hadoop/nocombiner | 600 | 2.69 ✓ | 2.68 ✓ | 2.73 ✓ | 2.74 ✓ |
| hadoop/nocombiner | 10K | 2.75 ✓ | 2.79 ✓ | 3.76 ✓ | 3.79 ✓ |
| hadoop/nocombiner | 100K | 3.81 ✓ | 4.06 ✓ | 4.29 ✓ | 4.12 ✓ |
| hadoop/nocombiner | 1M | 7.58 ✓ | 5.77 ✓ | 6.87 ✓ | 5.81 ✓ |
| python | 600 | 0.00 ✓ |  |  |  |
| python | 10K | 0.02 ✓ |  |  |  |
| python | 100K | 0.12 ✓ |  |  |  |
| python | 1M | 1.27 ✓ |  |  |  |
| spark/combine | 600 | 23.80 ✓ | 21.98 ✓ | 19.65 ✓ | 20.97 ✓ |
| spark/combine | 10K | 23.17 ✓ | 22.64 ✓ | 20.65 ✓ | 21.34 ✓ |
| spark/combine | 100K | 27.35 ✓ | 22.55 ✓ | 22.80 ✓ | 21.01 ✓ |
| spark/combine | 1M | 30.04 ✓ | 22.69 ✓ | 21.18 ✓ | 20.82 ✓ |
| spark/dataframe | 600 | 12.55 ✓ | 11.69 ✓ | 10.75 ✓ | 11.35 ✓ |
| spark/dataframe | 10K | 11.20 ✓ | 11.86 ✓ | 11.89 ✓ | 11.33 ✓ |
| spark/dataframe | 100K | 14.00 ✓ | 11.97 ✓ | 10.99 ✓ | 9.97 ✓ |
| spark/dataframe | 1M | 16.13 ✓ | 11.82 ✓ | 12.34 ✓ | 10.85 ✓ |
| spark/nocombine | 600 | 22.91 ✓ | 21.93 ✓ | 19.70 ✓ | 21.44 ✓ |
| spark/nocombine | 10K | 23.17 ✓ | 21.76 ✓ | 23.21 ✓ | 21.53 ✓ |
| spark/nocombine | 100K | 28.14 ✓ | 22.41 ✓ | 20.87 ✓ | 18.96 ✓ |
| spark/nocombine | 1M | 29.59 ✓ | 22.06 ✓ | 21.27 ✓ | 21.45 ✓ |

### Job B (median seconds; ✓ = every run matched the single-node output)

| impl | cases | 1w | 2w | 4w | 8w |
|---|---:|---:|---:|---:|---:|
| python/encoder | 600 | 23.60 ✓ |  |  |  |
| python/encoder | 10K | 384.71 ✓ |  |  |  |
| python/gpu | 10K | 30.77 ✓ |  |  |  |
| python/gpu | 100K | 275.57 ✓ |  |  |  |
| python/precomputed | 600 | 0.03 ✓ |  |  |  |
| python/precomputed | 10K | 0.73 ✓ |  |  |  |
| python/precomputed | 100K | 7.38 ✓ |  |  |  |
| spark/encoder | 600 | 85.18 ✓ | 54.89 ✓ | 44.89 ✓ | 50.20 ✓ |
| spark/encoder | 10K | 1279.45 ✓ | 691.00 ✓ | 444.60 ✓ | 340.56 ✓ |
| spark/encoder | 100K |  |  | 3913.99 ✓† |  |
| spark/precomputed | 600 | 6.32 ✓ | 8.10 ✓ | 12.98 ✓ | 25.40 ✓ |
| spark/precomputed | 10K | 6.12 ✓ | 8.60 ✓ | 13.24 ✓ | 25.08 ✓ |
| spark/precomputed | 100K | 10.35 ✓ | 10.98 ✓ | 14.86 ✓ | 26.03 ✓ |

† No single-node encoder reference exists at this size (about 1 h on CPU). At 10K the CPU-encoder and GPU-precomputed references agree, so the precomputed one is used:

* spark/encoder, 100K cases, 4w: checked afterwards against knn_local_precomputed (encoder_100k_check.json)
