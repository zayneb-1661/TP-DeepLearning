# Environnement commun du TP7

source ~/miniforge3/etc/profile.d/conda.sh
conda activate deeplearning_tp6

export TP7_SHARED=${TP7_SHARED:-/mnt/hdd/homes/jromero/tp7}
export TP7_TEACHER=$TP7_SHARED/checkpoints

LOCAL=/tmp/$USER/tp7
export TP7_CIFAR=$LOCAL/cifar10
export TP7_CUB_LOCAL=$LOCAL/cub_256

mkdir -p "$LOCAL"

(
    flock 9

    if [ ! -f "$TP7_CIFAR/.ok" ]; then
        cp -r "$TP7_SHARED/cifar10" "$LOCAL/"
        touch "$TP7_CIFAR/.ok"
    fi

    if [ ! -f "$TP7_CUB_LOCAL/.ok" ]; then
        cp -r "$TP7_SHARED/cub_256" "$LOCAL/"
        touch "$TP7_CUB_LOCAL/.ok"
    fi

) 9>"$LOCAL/.lock"

export OMP_NUM_THREADS=1

mkdir -p logs checkpoints

echo "Job $SLURM_JOB_ID sur $(hostname)"
