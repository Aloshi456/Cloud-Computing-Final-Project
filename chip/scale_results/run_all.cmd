@echo off
rem Remaining measurement pipeline for the scaling study.  Every step resumes where it stopped:
rem the GPU precompute skips finished chunks and the sweep skips runs already in scaling.csv,
rem so this script can be started again at any time.   Log: scale_results\run_all.log
cd /d "%~dp0.."
set PY3=..\.venv\Scripts\python.exe
set PYS=..\.venv-spark\Scripts\python.exe
set LOG=scale_results\run_all.log
echo === start %DATE% %TIME% >> %LOG%

rem 1. (dropped) GPU embeddings for 1M cases: running them blue-screened the machine (NVIDIA 0x113),
rem    so Job B is measured at 600..100K only, whose embeddings already exist.
rem 2. Job A: Hadoop Streaming and PySpark, sizes 600..1M, 1/2/4/8 workers, 3 repeats (about 25 min)
%PYS% -u -m chip.scale.run_scaling hadoop-a >> %LOG% 2>&1 || goto :fail
%PYS% -u -m chip.scale.run_scaling spark-a >> %LOG% 2>&1 || goto :fail
rem 3. Job B, precomputed embeddings, 600..100K (run_scaling's default for Job B): single node, then Spark 1/2/4/8 workers (about 30 min)
%PYS% -u -m chip.scale.run_scaling local-b --mode precomputed >> %LOG% 2>&1 || goto :fail
%PYS% -u -m chip.scale.run_scaling spark-b --mode precomputed >> %LOG% 2>&1 || goto :fail
rem 4. Job B, encoder in every partition (CPU bge-base; the long part, about 3 h)
%PYS% -u -m chip.scale.run_scaling local-b --mode encoder --sizes 600 --reps 3 >> %LOG% 2>&1 || goto :fail
%PYS% -u -m chip.scale.run_scaling spark-b --mode encoder --sizes 600 --reps 3 >> %LOG% 2>&1 || goto :fail
%PYS% -u -m chip.scale.run_scaling local-b --mode encoder --sizes 10000 --reps 1 >> %LOG% 2>&1 || goto :fail
%PYS% -u -m chip.scale.run_scaling spark-b --mode encoder --sizes 10000 --reps 1 >> %LOG% 2>&1 || goto :fail
%PYS% -u -m chip.scale.run_scaling spark-b --mode encoder --sizes 100000 --workers 4,8 --reps 1 >> %LOG% 2>&1 || goto :fail
rem 5. figures + summary table
%PYS% -u -m chip.scale.plots >> %LOG% 2>&1 || goto :fail
echo === ALL_DONE %DATE% %TIME% >> %LOG%
exit /b 0
:fail
echo === FAILED %DATE% %TIME% (run again to resume) >> %LOG%
exit /b 1
