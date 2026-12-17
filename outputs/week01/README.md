# Week 01 outputs

- `run_20261115T104944859289Z/`: latest inspected user run; five prompts, five JSON files and `summary.csv`. Each result records 50 generated tokens and the requested revision.
- `environment.txt`: package versions captured during setup.
- `archive/initial_manual_runs/`: three original manual inference results; revision was not pinned.
- `archive/validation_runs/`: assistant validation run with three prompts, executed from a fresh Python process using the local cache.
- `archive/backups/`: notebook backup from before dataset integration.

No historical result was deleted. New notebook runs still create `run_<timestamp>/` here. Keep runs used in the report and move older runs into the archive when needed.

The latest inspected run does not by itself prove that every notebook cell output has been saved. Save the notebook in VS Code after execution completes.
