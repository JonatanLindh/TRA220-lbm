#!/usr/bin/env bash
#SBATCH -A tra220
#SBATCH -p gpu
#SBATCH --gres=gpu:A40:1
#SBATCH -t 01:00:00
#SBATCH -J lbm-bench
#SBATCH -o bench-%j.out
#
# Benchmark the 2D (isentropic vortex) and 3D (Taylor-Green) samples on Vera
# for several grid sizes and all three backends (numpy, cupy, oxide).
# Every run is capped at $LIMIT seconds; runs that do not finish are recorded
# as "dnf in <LIMIT>s". After the first failure (dnf or error) of a backend, the
# larger sizes of that dimension are recorded as "skipped", since they cannot do
# better. Results go to bench-<jobid>.csv.
#
# Usage (from py/ on Vera):   sbatch bench_vera.sh
# Overrides, e.g.:            LIMIT=60 SIZES_2D="100 200" sbatch --export=ALL bench_vera.sh
set -uo pipefail

LIMIT=${LIMIT:-100}
SIZES_2D=${SIZES_2D:-"100 200 400 800 1600 3200 6400 12800"}
SIZES_3D=${SIZES_3D:-"32 64 96 128 192 256 320 384 448 512"}
ITS_2D=${ITS_2D:-500}
ITS_3D=${ITS_3D:-100}
BACKENDS=${BACKENDS:-"numpy cupy oxide"}

cd "${SLURM_SUBMIT_DIR:-$PWD}"
PY_DIR=$PWD
CSV="$PY_DIR/bench-${SLURM_JOB_ID:-local}.csv"
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
ARCH="sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)"

# --- Rust kernels -> PTX for this GPU (needs rs/vera-env.sh) -----------------
PTX="$PY_DIR/../rs/target/ptx/lbm_kernels_fixed_${ARCH}.ptx"
if [[ " $BACKENDS " == *" oxide "* && ! -f $PTX ]]; then
    (
        cd "$PY_DIR/../rs" && source vera-env.sh && ./build_ptx.sh "$ARCH" \
            && cp target/ptx/lbm_kernels_fixed.ptx "$PTX"
    ) || echo "PTX build failed; oxide runs will be recorded as errors" >&2
fi
export LBM_OXIDE_PTX=$PTX

# --- Python environment ------------------------------------------------------
module purge
module load CuPy/14.2.0-foss-2026.1-CUDA-13.3.0
export PYTHONPATH=$PY_DIR
mkdir -p res

echo "dim,backend,size,cells,iterations,status,seconds,mlups,gpu" > "$CSV"

FAILED=0  # set by run() on dnf/error; reset by the loops for each backend and dimension

run() {  # run <dim> <sample> <size> <iterations> <backend>
    local dim=$1 sample=$2 size=$3 its=$4 backend=$5 out rc
    if (( FAILED )); then
        local cells=$(( dim == 2 ? size * size : size * size * size ))
        echo "${dim}D,$backend,$size,$cells,$its,skipped,,,\"$GPU\"" | tee -a "$CSV"
        return
    fi
    out=$(LBM_BACKEND=$backend timeout "$LIMIT" python -m "samples.$sample" \
            --size "$size" --max-it "$its" --no-vtk 2>&1)
    rc=$?
    local status seconds="" mlups="" cells="" iters=$its
    if (( rc == 124 )); then
        status="dnf in ${LIMIT}s"
    elif (( rc != 0 )) || ! grep -q '^RESULT' <<<"$out"; then
        status="error"
        echo "--- $dim $backend $size failed (rc=$rc):" >&2
        tail -3 <<<"$out" >&2
    else
        status="ok"
        local line; line=$(grep '^RESULT' <<<"$out" | tail -1)
        seconds=$(sed -E 's/.*seconds=([^ ]+).*/\1/' <<<"$line")
        iters=$(sed -E 's/.*iterations=([^ ]+).*/\1/' <<<"$line")
        cells=$(sed -E 's/.*cells=([^ ]+).*/\1/' <<<"$line")
        mlups=$(python3 -c "print(f'{$cells*$iters/$seconds/1e6:.2f}')")
    fi
    [[ -z $cells ]] && cells=$(( dim == 2 ? size * size : size * size * size ))
    [[ $status != ok ]] && FAILED=1
    echo "${dim}D,$backend,$size,$cells,$iters,$status,$seconds,$mlups,\"$GPU\"" | tee -a "$CSV"
}

for backend in $BACKENDS; do
    FAILED=0
    for size in $SIZES_2D; do run 2 isentropic_vortex "$size" "$ITS_2D" "$backend"; done
    FAILED=0
    for size in $SIZES_3D; do run 3 taylor_green_vortex "$size" "$ITS_3D" "$backend"; done
done

echo "wrote $CSV"
