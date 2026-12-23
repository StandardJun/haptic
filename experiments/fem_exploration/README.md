# Frozen bundle: FEM exploration policy and anomaly decision model

`code/` is a frozen snapshot of the FEM-specific exploration policy (`fem_curve_coverage`) and the residual-curve
anomaly decision model with its fitted coefficients, as used by `configs/pipeline*.yaml`.
The coefficient files are locked to each other and to the source files by SHA-256, so the folder is kept
byte-for-byte as it was produced (including its original notes). `explore/fem_method.py` loads it.
