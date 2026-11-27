#!/usr/bin/env bash
# Board probe "generated only": the MS2Mol-style model alone (the model in robertomanea/casmi26-ms2mol, m4a today),
# never answering a training-set structure nor any structure of the candidate pools the 0.487 pipeline searches
# (read in the kernel from the pipeline's own datasets: pool_meta.parquet, pool_popularity.csv, ...). The score is
# what generation adds beyond the pipeline's candidates, i.e. its class-3 score. Compare with the same model's
# provenance probe (training structures removed only): m4a 0.023, m2 0.032. One submission.
#   bash scripts/ship_gen_probe.sh > kout-logs/casmi26-ms2mol-gen.log 2>&1; tail -n 30 kout-logs/casmi26-ms2mol-gen.log
set -uo pipefail
SLUG=casmi26-ms2mol-gen MSG="Generated-only probe: MS2Mol-style model alone, no training-set and no pool structure" \
  EXTRA_DATASETS="dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets dmitriigluzdov/casmi26-pubchem-popularity-prior" \
  bash scripts/ship_ms2mol_probe.sh "EXCLUDE_POOL = False=>EXCLUDE_POOL = True"
grep -h -E "pool keys|EXCLUSION|no key column|pool file skipped" kout-casmi26-ms2mol-gen/*.log 2>/dev/null | cut -c1-200 | head -30
