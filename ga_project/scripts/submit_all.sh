#!/bin/bash
# Submit every job.slurm under a directory (VASP or Quantum ESPRESSO), skipping
# calculations whose last stage already finished.
#
# Usage (from ga_project): scripts/submit_all.sh runs/round1 [--dry-run] [--limit N]
#
# --limit N submits at most N jobs (useful for the benchmark and pilot stages,
# see "Spending controls" in the research plan).

set -u
ROOT=${1:?usage: submit_all.sh ROOT [--dry-run] [--limit N]}
shift
DRY=0
LIMIT=0
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY=1 ;;
        --limit) LIMIT=$2; shift ;;
    esac
    shift
done

N=0
while IFS= read -r JOB; do
    DIR=$(dirname "$JOB")
    LAST=$(grep -o 'STAGES="[^"]*"' "$JOB" | tr -d '"' | awk '{print $NF}')
    if { [ -f "$DIR/$LAST/OUTCAR" ] && grep -q "General timing and accounting" "$DIR/$LAST/OUTCAR"; } ||
       { [ -f "$DIR/$LAST/pw.out" ] && grep -q "JOB DONE" "$DIR/$LAST/pw.out"; }; then
        echo "done     $DIR"
        continue
    fi
    if [ "$LIMIT" -gt 0 ] && [ "$N" -ge "$LIMIT" ]; then
        break
    fi
    if [ "$DRY" -eq 1 ]; then
        echo "would submit $DIR"
    else
        (cd "$DIR" && sbatch job.slurm)
    fi
    N=$((N + 1))
done < <(find "$ROOT" -name job.slurm | sort)
echo "$N job(s) $([ "$DRY" -eq 1 ] && echo 'to submit' || echo 'submitted')"
