# Running the scaling study on AWS EMR

The local sweep (`python -m chip.scale.run_scaling all`) uses Spark `local[n]` and Hadoop's
local job runner. All of those workers are cores on one machine. This folder repeats the
same jobs on a real cluster, where workers are separate nodes, shuffles cross the network,
and every executor loads its own copy of the model.

**Nothing here has been run.** Creating a cluster starts billing on your AWS account.

## Files

| file | what it does |
|---|---|
| `upload.sh` | Packages the code (no venvs, no data_scale) and uploads it to S3, together with one data size and the streaming scripts. |
| `bootstrap.sh` | Bootstrap action on every node. Installs Python 3.11, CPU torch, transformers and pyarrow, installs the `chip` and `clm` packages, and downloads bge-base to `/opt/hf`. |
| `configurations.json` | Points PySpark at python3.11 and turns off dynamic allocation, so "workers" means a fixed executor count. |
| `create_cluster.sh` | Creates 1 master and N core nodes (m5.xlarge). The cluster auto-terminates after 1 h idle. |
| `run_step.sh` | One measured run. Copies the data to HDFS, runs Job A (Spark or Streaming, with or without the combiner) or Job B (precomputed or encoder), and writes a JSON result line to `s3://…/results/`. |
| `launch.py` | `spark-submit` entry point that runs a package module's `main()`. |
| `steps.json` | Example steps. Replace `BUCKET` with your bucket name. |

## Order

```bash
./upload.sh s3://YOUR-BUCKET/chip 1000000        # Job A
./upload.sh s3://YOUR-BUCKET/chip 100000         # Job B (precomputed and encoder)
./create_cluster.sh s3://YOUR-BUCKET/chip 4 YOUR-EC2-KEY
aws emr add-steps --cluster-id j-XXXX --steps file://steps.json
aws s3 ls s3://YOUR-BUCKET/chip/results/         # one JSON per run
aws emr terminate-clusters --cluster-ids j-XXXX  # do not rely on the idle timeout alone
```

To get a scaling curve, change the executor count (the last argument of `run_step.sh`) from
1 to 8 on an 8-core-node cluster. Each executor uses 1 core, so 8 m5.xlarge core nodes have
room for every point. Run each point 3 times, as in the local sweep.

## Approximate cost

Each node costs roughly the EC2 on-demand price of an m5.xlarge plus the EMR surcharge. In
us-east-1 that is about $0.24/h per node. Check current prices before you launch.

* 1 master + 8 core nodes for 2 h: about 9 × $0.24 × 2 ≈ **$4–5**, plus a few cents of S3.
* The encoder sweep at 100K is the slow part: about 85K texts at about 7 texts/s per core.
  1 executor needs about 3.5 h; 8 executors need about 30 min.

## Differences from the local runs

* Streaming on EMR ships its scripts with `-files`. Locally they run from absolute paths,
  because Hadoop's local runner on Windows can't create the distributed-cache links.
* Job B's executors read `hdfs:///chip/<size>` (`CHIP_SPARK_URI`). The driver reads its
  local copy to pick the queries.
