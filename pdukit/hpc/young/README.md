# UCL MMM Hub Young-ng

GPU runs go on **Young-ng** (`young-ng.rc.ucl.ac.uk`, Slurm, RHEL 9): six
nodes with 8 x A100 40 GB, free access, at most 48 h per GPU job, nodes
shared between jobs.  The original Young (`young.rc.ucl.ac.uk`, Grid Engine)
shows no GPU nodes.  Both see the same Scratch.

## Environment (once, on a Young-ng login node)

    module purge
    module load ucl-stack/2025-12
    module load python/3.11.9/gcc-12.3.0-avx2-ym6ns5x
    python -m venv ~/Scratch/applications/venv/pypdu-ng
    source ~/Scratch/applications/venv/pypdu-ng/bin/activate
    python -m pip install --upgrade pip
    python -m pip install "pdukit[xtc,gpu]"
    python -m pip install "torch==2.5.1+cu121" \
        --index-url https://download.pytorch.org/whl/cu121 \
        --extra-index-url https://pypi.org/simple

Put the three `module` lines and the `source` line in `~/pypdu-ng-env.sh`;
the submit script sources it (`PDU_ENV=` to use another file).  No CUDA
module is needed: the torch wheel carries its own CUDA libraries.

Update to a new release: `python -m pip install --upgrade "pdukit[xtc,gpu]==<version>"`
inside the activated venv, then `pdu --help` shows the version.

## T4L runs

    bash submit_t4l_young.sh                 # GA and L99A, replicas 1-10, preset settings
    DRY=1 bash submit_t4l_young.sh           # show the sbatch command only

See the header of `submit_t4l_young.sh` for the other settings (variants,
replicas, preset, K, repeats, extra `key=value` settings, folder tag).
Each run goes to `<variant>-R<n>-<LEN>-K<K>-Tau<tau>[-<TAG>]/`; a finished
run is skipped unless `FORCE=1`.

## Syt C2A runs

    bash submit_syt_young.sh                          # 92 replicas, preset settings
    TAG=ens10 bash submit_syt_young.sh                # preset: 10 repeats, cap, seed floor

Needs `$MDDIR/syt-upload/0cal_dynNN.1/hsynapto-protein-stride10.xtc` and
`$MDDIR/syt-upload/hsynapto-protein.pdb` (copy the `syt-upload` folder from
Isambard or the Mac first); the script checks before submitting.  Output goes
to `SYT-R<n>-K<K>-Tau<tau>[-<TAG>]/`.

## Settings live in the presets

The science settings (K, repeats, size cap, seed floor, merge rule) are in the
`final/*.ppf` presets.  The scripts pass only `device`, the feature cache and
what you set explicitly (`K=`, `REPEATS=`, `EXTRA=`); an `EXTRA` override is
printed with `!!` in the log.  The 500 ps presets reproduce the 1.0.5a10
preprint runs exactly (K 10 fixed, 10 repeats, max-size-fraction 0.25,
min-seed-fraction 0.10, overlap merge).

## Things that bit us

1. Fixed K needs `rse-mode=fixed` as well as `rse-components=K` (the script
   does both); the final presets use `rse-mode = auto`.
2. The final T4L presets read every 5th frame (`stride = 5`, 100 ps frames);
   lag and window are in those strided frames.
3. Slurm `--mem` is the total for the job (Grid Engine's `-l mem` was per core).
4. `CUDA error: an illegal memory access` in `cholesky` hit L99A and then
   GA (1.0.5a6 and earlier, torch's batched MAGMA path).  From 1.0.5a7 the
   GPU uses cuSOLVER (`gpu-linalg = cusolver`, same maths) and growth is
   checkpointed after every start in `growth_checkpoint.json`: resubmit the
   same run with `FORCE=1` and it continues where it stopped (finished
   starts, or the whole growth, are reused when the workspace, thresholds,
   starts and settings are the same).

## Thakre's criteria (P1-P3) on a finished run

`pdu admissible` needs the run's feature cache, which lives on Scratch, so
run it here (no GPU needed; numpy only, about 3.5 GB of features in memory):

    R=/home/mmm0724/Scratch/Projects/pdudynamics/results
    for v in GA L99A; do
      run=$R/$v-R10-50us-K10-Tau500ps
      feats=$(ls $R/feature_cache/feats_ATM-110_129-${v}_lag5_K10_hp250_*.npz | head -1)
      sbatch --job-name=adm_$v --nodes=1 --cpus-per-task=16 --mem=64G \
        --time=6:00:00 --output=$R/logs/%x-%j.out \
        --wrap="source ~/pypdu-ng-env.sh; pdu admissible $run --features $feats -o $run/admissibility"
    done

Add `--gres=gpu:1` if the queue only takes GPU jobs.  Writes
`admissibility_units.csv`, `admissibility_summary.csv` and
`admissibility_pair_scores.csv` into `<run>/admissibility/`.  Needs a pdukit
with `pdu admissible` (the release after 1.0.5a8, or an editable install of
a checkout at or after the commit that added it).
