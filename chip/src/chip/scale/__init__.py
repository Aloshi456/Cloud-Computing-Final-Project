"""The CHIP data layer on Hadoop Streaming and PySpark (course project: scaling study).

Job A  success statistics, an Aggregation: (failure_code, platform, firmware, action) -> (fixed, tried)
Job B  similar-case retrieval, a Selection: per-partition top-k merged in a final reduce

Every distributed job has a single-node reference here (``stats_local``, ``knn_local``) and
must produce the same output.
"""
