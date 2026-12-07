@echo off
cd /d "c:\Users\mrala\Documents\Cloud Computing\Contrastive Language Model\CLM\chip"
"c:\Users\mrala\Documents\Cloud Computing\Contrastive Language Model\CLM\chip\..\.venv\Scripts\python.exe" -u -m chip.scale.precompute data_scale/1000000/export >> data_scale\1000000\precompute.log 2>&1
echo PRECOMPUTE_EXIT %ERRORLEVEL% >> data_scale\1000000\precompute.log
