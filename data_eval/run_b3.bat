@echo off
REM B3 training: 4 elements x 3 seeds. Run in the m1 folder.
for %%s in (1 2 3) do (
  for %%e in (place feature a b) do (
    python b3_official\train_element.py --element %%e --seed %%s
  )
  python b3_official\combine.py --split dev --seed %%s
  python evaluate.py --pred predictions\b3_dev_seed%%s.csv --split dev --out results\b3_dev_seed%%s
)
pause
