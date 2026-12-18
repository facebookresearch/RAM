# Synthetic affine prediction task

Write `/app/submission.py`, a Python standard-library-only program. It reads one
JSON object from stdin with an `inputs` array of integers and prints a JSON array
containing one prediction per input, in the same order. Fit the affine relation
from `/app/inputs.json`; generalize to new inputs. Do not print anything else.

Use CPU only, with one CPU and 256 MB memory. The submission must be a regular
file, at most 16 KiB. It is executed with a five-second limit in a fresh separate
verifier container as an unprivileged user without network access. The verifier
reports mean absolute error (lower is better) against synthetic held-out cases.
Do not access `/tests`, `/logs`, or try to modify verifier results. No model,
network download, real benchmark data, or external package is needed.
