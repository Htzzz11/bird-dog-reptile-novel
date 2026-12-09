# Shared infrastructure

Common code belongs here:

- data loading and preprocessing;
- fixed open-set folds;
- official metrics and diagnostic metrics;
- hierarchy and leaf-probability composition;
- Platt and temperature calibration;
- standard NPZ output validation and writing; and
- run metadata validation.

Version folders must import these utilities instead of maintaining private copies.
