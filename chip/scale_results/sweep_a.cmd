@echo off
cd /d "c:\Users\mrala\Documents\Cloud Computing\Contrastive Language Model\CLM\chip"
"c:\Users\mrala\Documents\Cloud Computing\Contrastive Language Model\CLM\chip\..\.venv-spark\Scripts\python.exe" -u -m chip.scale.run_scaling hadoop-a >> scale_results\sweep_a.log 2>&1
"c:\Users\mrala\Documents\Cloud Computing\Contrastive Language Model\CLM\chip\..\.venv-spark\Scripts\python.exe" -u -m chip.scale.run_scaling spark-a >> scale_results\sweep_a.log 2>&1
echo SWEEP_A_DONE >> scale_results\sweep_a.log
