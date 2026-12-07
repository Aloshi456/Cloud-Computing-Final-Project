#!/bin/bash
# One measured run on the cluster (an EMR step via command-runner.jar):
#   run_step.sh s3://bucket/chip <job: a-spark|a-stream|a-stream-nocomb|b-pre|b-enc> <size> <executors>
# Results land in s3://bucket/chip/results/ as one JSON line per run.
set -euo pipefail
BUCKET="$1"; JOB="$2"; SIZE="$3"; EXE="$4"
export PYSPARK_PYTHON=python3.11 PYSPARK_DRIVER_PYTHON=python3.11 HF_HOME=/opt/hf TOKENIZERS_PARALLELISM=false
LOCAL=/mnt/chip/$SIZE; mkdir -p "$LOCAL"
aws s3 sync --quiet "$BUCKET/data/$SIZE" "$LOCAL"
aws s3 cp --quiet "$BUCKET/code/chip_head.pt" /mnt/chip/chip_head.pt
hdfs dfs -mkdir -p /chip && hdfs dfs -test -d "/chip/$SIZE" || hdfs dfs -put "$LOCAL" "/chip/$SIZE"
SUBMIT=(spark-submit --master yarn --deploy-mode client --num-executors "$EXE" --executor-cores 1
        --executor-memory 6g --driver-memory 8g --conf spark.dynamicAllocation.enabled=false)
OUT=/mnt/chip/out-$JOB-$SIZE-$EXE.json
case "$JOB" in
  a-spark)
    "${SUBMIT[@]}" --conf spark.default.parallelism=$((EXE*2)) /opt/chip/CLM/chip/src/chip/scale/emr/launch.py \
      chip.scale.job_a_spark "hdfs:///chip/$SIZE/cases.tsv" /mnt/chip/a.tsv --master yarn \
      --partitions $((EXE*2)) | tail -1 > "$OUT" ;;
  a-stream|a-stream-nocomb)
    COMB=(-combiner "python3.11 combiner.py"); [ "$JOB" = a-stream-nocomb ] && COMB=()
    hdfs dfs -rm -r -f "/chip/out/$JOB-$SIZE-$EXE"
    START=$(date +%s.%N)
    hadoop jar /usr/lib/hadoop-mapreduce/hadoop-streaming.jar \
      -D mapreduce.job.reduces=1 -D mapreduce.job.maps="$EXE" \
      -files "$BUCKET/code/streaming/mapper.py,$BUCKET/code/streaming/combiner.py,$BUCKET/code/streaming/reducer.py,$BUCKET/code/streaming/_common.py,$BUCKET/code/streaming/stats_local.py" \
      -input "/chip/$SIZE/cases.tsv" -output "/chip/out/$JOB-$SIZE-$EXE" \
      -mapper "python3.11 mapper.py" "${COMB[@]}" -reducer "python3.11 reducer.py" 2> /mnt/chip/stream.log
    END=$(date +%s.%N)
    SHUF=$(grep -oP 'Reduce shuffle bytes=\K\d+' /mnt/chip/stream.log || echo "")
    echo "{\"seconds\": $(echo "$END - $START" | bc), \"shuffle_bytes\": \"$SHUF\"}" > "$OUT" ;;
  b-pre|b-enc)
    MODE=precomputed; [ "$JOB" = b-enc ] && MODE=encoder
    CHIP_SPARK_URI="hdfs:///chip/$SIZE" "${SUBMIT[@]}" /opt/chip/CLM/chip/src/chip/scale/emr/launch.py \
      chip.scale.job_b_spark "$LOCAL" /mnt/chip/b.json --ckpt /mnt/chip/chip_head.pt --master yarn \
      --mode "$MODE" --partitions "$EXE" | tail -1 > "$OUT" ;;
  *) echo "unknown job $JOB"; exit 2 ;;
esac
python3.11 -c "import json,sys; d=json.load(open('$OUT')); d.update(job='$JOB', size=$SIZE, executors=$EXE); print(json.dumps(d))" \
  | aws s3 cp - "$BUCKET/results/$JOB-$SIZE-$EXE-$(date +%s).json"
