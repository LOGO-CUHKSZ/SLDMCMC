#!/bin/bash

# Define DMCMC methods
dmcmc_methods=("path_auxiliary" "dlmc" "gwg" "dmala" "blockgibbs" "randomwalk")

# Create sweeps for maxclique
echo "Creating sweeps for maxclique..."
for graph_type in "rb" "twitter"; do
    for dmcmc in "${dmcmc_methods[@]}"; do
        python sweep_configs/create_sweep.py --model "maxclique" --graph_type "$graph_type" --dmcmc_name "$dmcmc"
    done
done

# Create sweeps for maxcut with ba graphs
echo "Creating sweeps for maxcut with ba graphs..."
for cfg_str in "r-ba-4-n-1024-1100" "r-ba-4-n-512-600" "r-ba-4-n-256-300" "r-ba-4-n-128-150" "r-ba-4-n-64-75" "r-ba-4-n-32-40" "r-ba-4-n-16-20"; do
    for dmcmc in "${dmcmc_methods[@]}"; do
        python sweep_configs/create_sweep.py --model "maxcut" --graph_type "ba" --cfg_str "$cfg_str" --dmcmc_name "$dmcmc"
    done
done

# Create sweeps for maxcut with er graphs
echo "Creating sweeps for maxcut with er graphs..."
for cfg_str in "r-er-0.15-n-1024-1100" "r-er-0.15-n-512-600" "r-er-0.15-n-256-300"; do
    for dmcmc in "${dmcmc_methods[@]}"; do
        python sweep_configs/create_sweep.py --model "maxcut" --graph_type "er" --cfg_str "$cfg_str" --dmcmc_name "$dmcmc"
    done
done

# Create sweeps for maxcut with optsicom graphs
echo "Creating sweeps for maxcut with optsicom graphs..."
for dmcmc in "${dmcmc_methods[@]}"; do
    python sweep_configs/create_sweep.py --model "maxcut" --graph_type "optsicom" --cfg_str "r-b" --dmcmc_name "$dmcmc"
done

# Create sweeps for mis with er_density graphs
echo "Creating sweeps for mis with er_density graphs..."
for cfg_str in "r-0.05" "r-0.10" "r-0.20" "r-0.25"; do
    for dmcmc in "${dmcmc_methods[@]}"; do
        python sweep_configs/create_sweep.py --model "mis" --graph_type "er_density" --cfg_str "$cfg_str" --dmcmc_name "$dmcmc"
    done
done

# Create sweeps for mis with satlib graphs
echo "Creating sweeps for mis with satlib graphs..."
for dmcmc in "${dmcmc_methods[@]}"; do
    python sweep_configs/create_sweep.py --model "mis" --graph_type "satlib" --dmcmc_name "$dmcmc"
done

# Create sweeps for mis with ertest graphs
echo "Creating sweeps for mis with ertest graphs..."
for cfg_str in "r-10k" "r-800"; do
    for dmcmc in "${dmcmc_methods[@]}"; do
        python sweep_configs/create_sweep.py --model "mis" --graph_type "ertest" --cfg_str "$cfg_str" --dmcmc_name "$dmcmc"
    done
done

# Create sweeps for normcut with nets graphs
echo "Creating sweeps for normcut with nets graphs..."
for cfg_str in "r-ALEXNET" "r-INCEPTION" "r-MNIST" "r-RESNET" "r-VGG"; do
    for dmcmc in "${dmcmc_methods[@]}"; do
        python sweep_configs/create_sweep.py --model "normcut" --graph_type "nets" --cfg_str "$cfg_str" --dmcmc_name "$dmcmc"
    done
done

# Create sweeps for normcut with gap_rand graphs
echo "Creating sweeps for normcut with gap_rand graphs..."
for cfg_str in "r-INCEPTION" "r-VGG" "r-RESNET" "r-AlexNet" "r-MNIST" "r-BABELFISH" "r-NMT" "r-TRANSFORMER" "r-TTS"; do
    for dmcmc in "${dmcmc_methods[@]}"; do
        python sweep_configs/create_sweep.py --model "normcut" --graph_type "gap_rand" --cfg_str "$cfg_str" --dmcmc_name "$dmcmc"
    done
done

echo "All sweep configurations have been created!"