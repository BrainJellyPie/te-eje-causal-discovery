#!/bin/bash
# Downloads the public CausalDynamics benchmark files used in the experiments into ./data
# (Simple and Climate tiers, the official outputs, and the Coupled-tier configurations of the paper).
set -e
cd "$(dirname "$0")"; mkdir -p data && cd data
HF=https://huggingface.co/datasets/kausable/CausalDynamics/resolve/main
mkdir -p cd_simple cd_simple_out cd_climate cd_climate_out cd_coupled/out
curl -sSL $HF/inputs/simple.tar.gz   | tar -xz -C cd_simple
curl -sSL $HF/outputs/simple.tar.gz  | tar -xz -C cd_simple_out
curl -sSL $HF/inputs/climate.tar.gz  | tar -xz -C cd_climate
curl -sSL $HF/outputs/climate.tar.gz | tar -xz -C cd_climate_out
curl -sSL $HF/outputs/coupled.tar.gz | tar -xz -C cd_coupled/out
# The Coupled-tier archive is large; only the configurations used in the paper are extracted.
P=("coupled/coupling=*_noise=*_systems=5_confounder=False_standardize=True_timelag=0_activation=none/*")
for nz in 0.00 1.00; do
  P+=("coupled/coupling=*_noise=${nz}_systems=3_confounder=False_standardize=True_timelag=0_activation=none/*")
  P+=("coupled/coupling=*_noise=${nz}_systems=10_confounder=False_standardize=True_timelag=0_activation=none/*")
  P+=("coupled/coupling=*_noise=${nz}_systems=5_confounder=False_standardize=True_timelag=0_activation=mixed/*")
  P+=("coupled/coupling=*_noise=${nz}_systems=5_confounder=False_standardize=True_timelag=1_activation=none/*")
  P+=("coupled/coupling=*_noise=${nz}_systems=5_confounder=True_standardize=True_timelag=0_activation=none/*")
  P+=("coupled/coupling=*_noise=${nz}_systems=5_confounder=False_standardize=False_timelag=0_activation=none/*")
done
curl -sSL $HF/inputs/coupled.tar.gz | tar -xz -C cd_coupled --wildcards "${P[@]}"
du -sh */
