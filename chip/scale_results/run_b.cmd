@echo off
rem Job B part of the scaling study (steps 3-5 of run_all.cmd), split out so it can run later.
rem Resumable: runs already in scaling.csv are skipped, so start it again after any interruption.
rem Precomputed: about 30 min.  Encoder (CPU bge-base): about 3 h.   Log: scale_results\run_b.log
cd /d "%~dp0.."
set PYS=..\.venv-spark\Scripts\python.exe
set LOG=scale_results\run_b.log
echo === start %DATE% %TIME% >> %LOG%

rem Job B, precomputed embeddings, 600..100K: single node, then Spark 1/2/4/8 workers
%PYS% -u -m chip.scale.run_scaling local-b --mode precomputed >> %LOG% 2>&1 || goto :fail
%PYS% -u -m chip.scale.run_scaling spark-b --mode precomputed >> %LOG% 2>&1 || goto :fail
rem Job B, encoder in every partition (CPU bge-base)
%PYS% -u -m chip.scale.run_scaling local-b --mode encoder --sizes 600 --reps 3 >> %LOG% 2>&1 || goto :fail
%PYS% -u -m chip.scale.run_scaling spark-b --mode encoder --sizes 600 --reps 3 >> %LOG% 2>&1 || goto :fail
%PYS% -u -m chip.scale.run_scaling local-b --mode encoder --sizes 10000 --reps 1 >> %LOG% 2>&1 || goto :fail
%PYS% -u -m chip.scale.run_scaling spark-b --mode encoder --sizes 10000 --reps 1 >> %LOG% 2>&1 || goto :fail
%PYS% -u -m chip.scale.run_scaling spark-b --mode encoder --sizes 100000 --workers 4,8 --reps 1 >> %LOG% 2>&1 || goto :fail
rem figures + summary table
%PYS% -u -m chip.scale.plots >> %LOG% 2>&1 || goto :fail
echo === ALL_DONE %DATE% %TIME% >> %LOG%
exit /b 0
:fail
echo === FAILED %DATE% %TIME% (run again to resume) >> %LOG%
exit /b 1
