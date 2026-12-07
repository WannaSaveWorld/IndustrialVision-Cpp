# Results

The final end-to-end-branch training and benchmark run is in progress.
No preliminary throughput measurements are final results: earlier runs overlapped
training, and the first training run selected checkpoints with the NMS branch.

`scripts/reproduce.py` produces `artifacts/final/report.json` after training.
It records held-out accuracy, all model hashes, SDK versions, and three repeated
benchmarks for each precision/preprocessing/pipeline combination. This report
will be replaced with the measured results after verification.
