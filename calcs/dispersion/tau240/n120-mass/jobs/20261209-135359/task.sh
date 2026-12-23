#!/bin/bash
echo "rank ${SLURM_PROCID}: nproc=$(nproc) cpus-per-task=${SLURM_CPUS_PER_TASK} rayon=${RAYON_NUM_THREADS}"
'/home/fs72870/samuel_soap/.local/bin/nu' -c 'use /gpfs/data/fs72870/samuel_soap/ironmc-ab-initio/nu/ironmc; use /gpfs/data/fs72870/samuel_soap/ironmc-ab-initio/nu/ironmc *; (ironmc dispersion point 120 --cpu)'