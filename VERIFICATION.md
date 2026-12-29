# Saved-record validation

The archived source files and records were checked against the internal restricted archive manifest before staging. The data extraction tool recovered 40 archived synthetic/analytical record files byte-for-byte. Subsequently, in a disposable local workspace using the pinned numeric libraries:

- R5 verification: 12 checks passed.
- R6 verification: 11 checks passed.
- R8: 16 unit tests passed; saved selection replay executed.
- DEEP_12, DEEP_03, DEEP_04, DEEP_05, DEEP_06 and R9: 28 CSV outputs matched archived values within relative/absolute tolerance 1e-10 (including labels and shapes).
- R9 analytical planning script executed.

No model training, new experiments, or external deployment assessment was performed. R4 remains source-only; the R4 verification script references data not provided here. These are local saved-record checks, not independent full-workflow or external reproduction.
