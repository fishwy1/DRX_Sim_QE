"""SLURM job scripts that run the Quantum ESPRESSO stages of one calculation in order.

The script skips stages that already finished, so a job that ran out of
wall time can simply be resubmitted.
"""

from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CLUSTER = PROJECT_DIR / "config" / "cluster.yaml"

_QE_TEMPLATE = """#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --account={account}
#SBATCH --partition={partition}
#SBATCH --nodes={nodes}
#SBATCH --ntasks-per-node={ntasks_per_node}
#SBATCH --time={time}
#SBATCH --output=slurm-%j.out
{mail}
set -u
# Outside SLURM (e.g. a laptop: `bash job.slurm`) run in the script's own folder
cd "${{SLURM_SUBMIT_DIR:-$(dirname "$0")}}"
JOB_ID="${{SLURM_JOB_ID:-local}}"
NTASKS="${{SLURM_NTASKS:-1}}"

{setup}

# drxqe (in ga_project) prepares each stage from the previous one
export PYTHONPATH="{project_dir}${{PYTHONPATH:+:$PYTHONPATH}}"
PW="{mpi_command} {pw_command} {pw_flags}"
PY="{python}"
STAGES="{stages}"
PREV=""

finished() {{  # $1 = stage dir; true if pw.x ended normally
    [ -f "$1/pw.out" ] && grep -q "JOB DONE" "$1/pw.out"
}}

for S in $STAGES; do
    if finished "$S"; then
        echo "[$(date)] $S already finished, skipping"
        PREV="$S"; continue
    fi
    if [ -n "$PREV" ]; then
        # write $PREV/CONTCAR, $S/POSCAR and $S/pw.in from $PREV/pw.out
        $PY -m drxqe qe-prepare-stage . "$PREV" "$S" || {{ echo "[$(date)] could not prepare $S"; exit 1; }}
    fi
    echo "[$(date)] starting $S"
    START=$(date +%s)
    (cd "$S" && $PW -in pw.in > pw.out 2>&1)
    END=$(date +%s)
    echo "$S $JOB_ID $NTASKS $((END-START))" >> stage_times.txt
    rm -rf "$S/tmp"   # wavefunctions are large and not needed afterwards
    if ! finished "$S"; then
        echo "[$(date)] $S did not finish normally; stopping"; exit 1
    fi
    if [ "$S" != "static" ] && ! grep -q "End final coordinates" "$S/pw.out"; then
        echo "[$(date)] WARNING: $S hit nstep before converging"
    fi
    PREV="$S"
done
if [ "$PREV" = "static" ] && [ ! -f static/CONTCAR ]; then cp static/POSCAR static/CONTCAR; fi
echo "[$(date)] all stages finished"
"""


def load_cluster(path: str | Path | None = None) -> dict:
    path = Path(path) if path else DEFAULT_CLUSTER
    with open(path) as fh:
        return yaml.safe_load(fh)


def job_script(job_name: str, stages: list, cluster: dict) -> str:
    mail = ""
    if cluster.get("mail_user"):
        mail = (f"#SBATCH --mail-user={cluster['mail_user']}\n"
                f"#SBATCH --mail-type={cluster.get('mail_type', 'END,FAIL')}")
    return _QE_TEMPLATE.format(
        job_name=job_name[:60],
        account=cluster["account"],
        partition=cluster["partition"],
        nodes=cluster["nodes"],
        ntasks_per_node=cluster["ntasks_per_node"],
        time=cluster["time"],
        mail=mail,
        setup="\n".join(cluster.get("setup_lines", [])),
        project_dir=str(PROJECT_DIR),
        mpi_command=cluster["mpi_command"],
        pw_command=cluster.get("pw_command", "pw.x"),
        pw_flags=cluster.get("pw_flags", ""),
        python=cluster.get("python", "python3"),
        stages=" ".join(stages),
    )


def write_job_script(calc_dir: Path, stages: list, cluster: dict) -> Path:
    calc_dir = Path(calc_dir)
    path = calc_dir / "job.slurm"
    path.write_text(job_script(calc_dir.name, stages, cluster))
    path.chmod(0o755)
    return path
