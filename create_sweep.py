#!/usr/bin/env python3
import os
import subprocess
import argparse
from typing import Optional, List

def find_sweep_files(base_path: str,
                    dmcmc_name: Optional[str] = None,
                    model: Optional[str] = None,
                    graph_type: Optional[str] = None,
                    cfg_str: Optional[str] = None) -> List[str]:
    """
    递归查找指定路径下的sweep.yaml文件
    
    Args:
        base_path: 基础路径
        dmcmc_name: DMCMC名称
        model: 模型名称
        graph_type: 图类型
        cfg_str: 配置字符串
    
    Returns:
        List[str]: 找到的sweep.yaml文件的完整路径列表
    """
    sweep_files = []
    
    # 构建目录路径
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
    
    # 如果指定了完整路径，直接检查sweep.yaml是否存在
    if all([dmcmc_name, model, graph_type, cfg_str]):
        sweep_file = os.path.join(search_path, "sweep.yaml")
        if os.path.exists(sweep_file):
            sweep_files.append(sweep_file)
        return sweep_files
    
    # 否则递归搜索
    for root, dirs, files in os.walk(search_path):
        if "sweep.yaml" in files:
            sweep_files.append(os.path.join(root, "sweep.yaml"))
    
    return sorted(sweep_files)

def execute_wandb_sweep(sweep_file: str) -> None:
    """
    执行wandb sweep命令
    
    Args:
        sweep_file: sweep.yaml文件的完整路径
    """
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
        args.cfg_str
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