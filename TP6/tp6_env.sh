# TP6 - environnement commun, a charger depuis les jobs sbatch
source ~/miniforge3/etc/profile.d/conda.sh
conda activate deeplearning_tp6

export TP6_RAW=/mnt/ssd/imagenet/2012
export TP6_SHARED=/mnt/hdd/homes/jromero/tp6/imagenet10_256
export TP6_SMALL=/tmp/$USER/tp6/imagenet10_256

if [ "${TP6_NO_COPY:-0}" != "1" ] && [ ! -d "$TP6_SMALL" ]; then
    mkdir -p "$(dirname "$TP6_SMALL")"
    tmp_dir="${TP6_SMALL}.${SLURM_JOB_ID:-$$}"
    cp -r "$TP6_SHARED" "$tmp_dir"
    mv -T "$tmp_dir" "$TP6_SMALL" 2>/dev/null || rm -rf "$tmp_dir"
fi

echo "Job ${SLURM_JOB_ID:-hors-slurm} sur $(hostname) ; GPU : ${CUDA_VISIBLE_DEVICES:-aucun} ; CPU : $(nproc)"
