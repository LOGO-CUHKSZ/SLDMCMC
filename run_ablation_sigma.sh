samplers=("path_auxiliary")
sigmas=("1" "5" "10")
devices=("3" "4" "5")

for sigma_idx in "${!sigmas[@]}"; do
    sigma="${sigmas[$sigma_idx]}"
    device="${devices[$sigma_idx]}"
    sampler="${samplers[0]}" 
    (
        # MIS - er_density
        for density in "0.05" "0.10" "0.20" "0.25"; do
            python run_sl.py --model=mis --graph_type=er_density --dmcmc_name=$sampler --cfg_str=r-$density --chain_length=10000 --device=$device --sigma $sigma
        done
        
        # MIS - satlib
        python run_sl.py --model=mis --graph_type=satlib --dmcmc_name=$sampler --chain_length=10000 --device=$device --sigma $sigma
        
        # MaxClique
        python run_sl.py --model=maxclique --graph_type=rb --dmcmc_name=$sampler --chain_length=10000 --device=$device --sigma $sigma
        python run_sl.py --model=maxclique --graph_type=twitter --dmcmc_name=$sampler --chain_length=10000 --device=$device --sigma $sigma
        
        # MaxCut - er
        for size in "256" "512" "1024"; do
            case $size in
                "256") suffix="300" ;;
                "512") suffix="600" ;;
                "1024") suffix="1100" ;;
            esac
            python run_sl.py --model=maxcut --graph_type=er --dmcmc_name=$sampler --cfg_str=r-er-0.15-n-$size-$suffix --chain_length=10000 --device=$device --sigma $sigma
        done
        
        python run_sl.py --model=maxcut --graph_type=optsicom --dmcmc_name=$sampler --cfg_str=r-b --chain_length=10000 --device=$device --sigma $sigma
        
        # MaxCut - ba
        for size in "256" "512" "1024"; do
            case $size in
                "256") suffix="300" ;;
                "512") suffix="600" ;;
                "1024") suffix="1100" ;;
            esac
            python run_sl.py --model=maxcut --graph_type=ba --dmcmc_name=$sampler --cfg_str=r-ba-4-n-$size-$suffix --chain_length=10000 --device=$device --sigma $sigma
        done
    ) &  # 后台运行每个sigma的实验
done
wait