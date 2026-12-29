# AIDO-ATS-01

Research code and saved-record reproducibility materials for *When Utility Gains Mislead: Diagnosing Decision Failures in Adaptive Scientific Tool Selection* (Main V1.5 / SI V1.8, 29 December 2026).

## Scope

This repository contains the archived acquisition, protected allocation, conditional selection, shadow assurance and analytical planning source. The study examines how aggregate confirmation utility can increase while an action fails empirical acceptance requirements, and how to identify the cause. The 48 R6 contexts are dependent finite-grid observations; the results are not independent-population inference, repair benefit or deployed-system validation. R8/R9 are conditional assurance illustrations with different cluster estimands from R6.

| Directory | Content |
| --- | --- |
| R4 | Fault acquisition code and historical source dependencies. R4 uses a diabetes-derived benchmark through scikit-learn; associated archived records and original source datasets are not included. |
| R5 | Protected acquisition study; synthetic saved records. |
| R6 | Conditional quota selection on synthetic tasks and original verification code. |
| R8 | Scoped assurance gate, deterministic tests and replay. |
| R9 | Analytical evidence requirements. |
| DEEP_12 | Archived DEEP01–02 combined reanalysis: policy comparison and gain attribution. |
| DEEP_03–06 | Threshold sensitivity, utility decomposition, context diagnostics and paired support. |
| data | Saved synthetic records and analytical/derived outputs; manifest retains the original byte hashes. |

No third-party raw dataset, historical convenience-dataset evidence, manuscript, reviewer correspondence, private PI materials or license grant is included. R4 is source-only and its verification script requires missing original trial/query/split records. Original scripts are retained without scientific modifications; an extraction utility is added solely to reconstruct the archived CSVs. Some large files are gzip-compressed and split into ordered parts for transport.

## Saved-record verification (no training)

Original environment: Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0.

```sh
python -m venv .venv
# Activate this environment for your operating system, then:
python -m pip install -r requirements.txt
python prepare_data.py ../ats01_replay
cd ../ats01_replay
python R5/verify.py
python R6/verify.py
(cd R6 && python ../DEEP_12/recompute.py)
(cd R6 && python ../DEEP_03/recompute.py)
(cd R6 && python ../DEEP_04/recompute.py)
python DEEP_05/recompute.py R6 R5
python DEEP_06/recompute.py R6 R9 R8
(cd R8 && python -m unittest -v test_gate.py)
python R8/replay.py R6/trials.csv
python R9/power.py
```

The preparation utility checks the SHA-256 of every decompressed record before writing it into a fresh external workspace. Analysis/verification scripts may overwrite derived records in that copy. Do not run training or analysis in an archival copy. Full model training is not needed for the saved-record reanalysis; it has not been independently repeated for this repository.

## Experimental source

`R5/run.py` and `R6/run.py` define the original synthetic data generation and fitting workflows. These may be run separately in a disposable copy if a researcher wishes to perform training. `R4/run.py` relies on the dataset provided by the installed scikit-learn package; any third-party use remains subject to its applicable terms. The historical dependency modules are included for import compatibility, not as evidence of full reproduction of historical pilots.

## Access and rights

Public research reproducibility materials authorized by the author. This repository contains only selected research source and synthetic/analytical records; it does not redistribute third-party raw benchmark data. No open-source license is granted by the repository. Contact the author for permissions beyond applicable law.
