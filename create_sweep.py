#!/usr/bin/env python3
import os
import subprocess
import argparse
from typing import Optional, List

def find_sweep_files(base_path: str,
                    dmcmc_name: Optional[str] = None,
                    model: Optional[str] = None,
                    graph_type: Optional[str] = None,
                    cfg_str: Optional[str] = None,
                    chain_length: Optional[int]=None) -> List[str]:

    sweep_files = []
    
    path_components = []
    if dmcmc_name:
        path_components.append(dmcmc_name)
        if model:
            path_components.append(model)
            if graph_type:
                path_components.append(graph_type)
                if cfg_str:
                    path_components.append(cfg_str)
    
    search_path = os.path.join(base_path, *path_components) if path_components else base_path
    
    if all([dmcmc_name, model, graph_type, cfg_str]):
        sweep_file = os.path.join(search_path, f"sweep_chainlen-{chain_length}.yaml")
        if os.path.exists(sweep_file):
            sweep_files.append(sweep_file)
        return sweep_files
    
    for root, dirs, files in os.walk(search_path):
        if f"sweep_chainlen-{chain_length}.yaml" in files:
            sweep_files.append(os.path.join(root, f"sweep_chainlen-{chain_length}.yaml"))
    
    return sorted(sweep_files)

def execute_wandb_sweep(sweep_file: str) -> None:
    try:
        cmd = ["wandb", "sweep", sweep_file]
        print(f"Executing: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error executing wandb sweep for {sweep_file}: {e}")
    except Exception as e:
        print(f"Unexpected error for {sweep_file}: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Execute wandb sweep for specified configurations")
    parser.add_argument("--dmcmc_name", type=str, help="DMCMC name")
    parser.add_argument("--chain_length", type=int, help="MCMC chain length")
    parser.add_argument("--model", type=str, help="Model name")
    parser.add_argument("--graph_type", type=str, help="Graph type")
    parser.add_argument("--cfg_str", type=str, help="Configuration string")
    parser.add_argument("--base_path", type=str, default="./wandb_configs",
                        help="Base path for wandb configs (default: ./wandb_configs)")

    args = parser.parse_args()

    # 查找所有符合条件的sweep.yaml文件
    sweep_files = find_sweep_files(
        args.base_path,
        args.dmcmc_name,
        args.model,
        args.graph_type,
        args.cfg_str,
        args.chain_length
    )

    if not sweep_files:
        print("No sweep.yaml files found with the specified criteria.")
    else:
        # 显示找到的文件
        print(f"Found {len(sweep_files)} sweep.yaml files:")
        for f in sweep_files:
            print(f"  - {f}")

        # 执行wandb sweep命令
        for sweep_file in sweep_files:
            execute_wandb_sweep(sweep_file)