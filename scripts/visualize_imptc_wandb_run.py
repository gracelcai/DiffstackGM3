#!/usr/bin/env python3
"""
Visualization script for IMPTC scenes using a trained model from wandb.

Usage:
    python visualize_imptc_wandb_run.py --run_id <wandb_run_id> --num_scenes 5 --seed 42 --output_dir ./viz_output
"""

import argparse
import json
import os
import pathlib
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Parse arguments FIRST before importing diffstack modules that use global argparse
parser = argparse.ArgumentParser(description="Visualize IMPTC scenes from a wandb run")
parser.add_argument("--run_id", type=str, required=True, help="Wandb run ID")
parser.add_argument("--dynamics_model", type=str, choices=["gm3", "unicycle"], default="gm3", help="Dynamics model type")
parser.add_argument("--project", type=str, default=None, help="Wandb project name (auto-generated if not specified)")
parser.add_argument("--num_scenes", type=int, default=5, help="Number of scenes to visualize")
parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
parser.add_argument("--output_dir", type=str, default="./viz_output", help="Output directory for visualizations")
parser.add_argument("--device", type=str, default="cuda:0", help="Device to use (cuda:0, cpu, etc)")
args = parser.parse_args()

# Auto-generate project name if not specified
if args.project is None:
    args.project = f"diffstack_imptc_{args.dynamics_model}"

# Add diffstack to path
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import wandb
from tqdm import tqdm

from diffstack.modules.diffstack import DiffStack
from diffstack.utils.model_registrar import ModelRegistrar
from diffstack.data.trajdata_interface import prepare_imptc_data_wrapper
from diffstack.utils import visualization as plan_vis
from diffstack.utils.utils import set_all_seeds

from trajdata import AgentBatch


def load_hyperparams(model_dir: str, run_id: str = None, project: str = "diffstack_imptc_gm3"):
    """Load hyperparameters from local model directory or wandb."""
    # First try to load from local model directory (has all merged defaults)
    config_path = os.path.join(model_dir, "config.json")
    if os.path.exists(config_path):
        print(f"Loading hyperparameters from local config: {config_path}")
        with open(config_path, 'r') as f:
            hyperparams = json.load(f)
        return hyperparams
    
    # Fallback to wandb if local config doesn't exist
    if run_id is not None:
        print(f"Loading hyperparameters from wandb run: {run_id}")
        api = wandb.Api()
        try:
            run = api.run(f"gracelcai-university-of-maryland/{project}/{run_id}")
            
            # Download the config artifact
            artifact = run.logged_artifacts()[0] if run.logged_artifacts() else None
            if artifact is not None:
                artifact_dir = artifact.download()
                artifact_config_path = os.path.join(artifact_dir, "config.json")
                if os.path.exists(artifact_config_path):
                    with open(artifact_config_path, 'r') as f:
                        hyperparams = json.load(f)
                        print(f"Loaded hyperparameters from wandb artifact: {artifact_config_path}")
                    return hyperparams
            
            # Use wandb config if artifact not available
            hyperparams = run.config
            print("Loaded hyperparameters from wandb config")
            return hyperparams
        except Exception as e:
            print(f"Warning: Could not load from wandb: {e}")
    
    raise RuntimeError("Could not load hyperparameters from either local directory or wandb")


def load_model_from_wandb(run_id: str, project: str = "diffstack_imptc_gm3"):
    """Download artifacts from a wandb run."""
    print(f"Checking wandb run: {run_id}")
    print(f"Project: {project}")
    
    # Initialize wandb in read-only mode to download artifacts
    api = wandb.Api()
    run = api.run(f"gracelcai-university-of-maryland/{project}/{run_id}")
    
    return run


def load_model(hyperparams: dict, model_dir: str, device: str = "cuda:0"):
    """Load the trained DiffStack model."""
    print(f"Loading model from: {model_dir}")
    
    model_registrar = ModelRegistrar(model_dir, device)
    
    # Find the latest checkpoint iteration
    import glob
    checkpoint_files = glob.glob(os.path.join(model_dir, "*.pt"))
    if not checkpoint_files:
        print("Warning: No checkpoint files found, attempting to load without specifying iteration")
        model_registrar.load_models(0)
    else:
        # Extract iteration numbers from filenames and get the maximum
        iter_nums = []
        for f in checkpoint_files:
            try:
                # Filenames are typically like "model_name-0.pt", "model_name-1.pt", etc.
                iter_num = int(os.path.basename(f).split('-')[-1].replace('.pt', ''))
                iter_nums.append(iter_num)
            except:
                continue
        
        if iter_nums:
            max_iter = max(iter_nums)
            print(f"Loading checkpoint from iteration {max_iter}")
            model_registrar.load_models(max_iter)
        else:
            print("Warning: Could not determine iteration numbers from checkpoint files")
            model_registrar.load_models(0)
    
    diffstack = DiffStack(model_registrar, hyperparams, log_writer=None, device=device)
    
    # Set to evaluation mode by directly setting the training flag
    # (avoid calling train()/eval() which DiffStack has overridden)
    for module in diffstack.modules():
        module.training = False
    
    return diffstack, model_registrar


def prepare_data(hyperparams: dict, rank: int = 0):
    """Prepare IMPTC dataloader."""
    print("Preparing IMPTC data...")
    
    train_dataloader, train_sampler, train_dataset, eval_dataloader, eval_sampler, eval_dataset, input_wrapper = \
        prepare_imptc_data_wrapper(rank, hyperparams, scene_centric=False)
    
    return eval_dataset, eval_dataloader, input_wrapper


def select_random_batches(dataset, num_scenes: int, seed: int = 42):
    """Select random batches from the dataset."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    indices = np.random.choice(len(dataset), min(num_scenes, len(dataset)), replace=False)
    return indices


def visualize_batch(
    batch: AgentBatch,
    diffstack_module,
    input_wrapper,
    hyperparams: dict,
    batch_idx: int,
    output_dir: str,
    scene_idx: int = 0,
):
    """Visualize a single batch with history, future, and plan."""
    
    print(f"Visualizing scene {scene_idx}, batch {batch_idx}...")
    
    with torch.no_grad():
        # Run model to get plan
        outputs = diffstack_module.validate(input_wrapper(batch))
        plan_xu = outputs['plan.plan_xu'].cpu().numpy()
        
        # Filter valid agents
        valid_agents = outputs['plan.valid'].cpu().numpy()
        num_valid = valid_agents.sum()
        
        if num_valid == 0:
            print(f"  Skipping: no valid agents to plan for")
            return
        
        # Filter batch to valid agents
        batch_filtered = batch.filter_batch(outputs['plan.valid'])
    
    # Create visualization for each valid agent
    for agent_idx in tqdm(range(min(num_valid, 3)), desc=f"  Scene {scene_idx}", leave=False):
        # Set larger font sizes and bolder lines for better visibility
        plt.rcParams.update({
            'font.size': 30,
            'axes.titlesize': 20,
            'axes.labelsize': 18,
            'xtick.labelsize': 16,
            'ytick.labelsize': 16,
            'legend.fontsize': 20,
            'lines.linewidth': 3,
            'lines.markersize': 10,
        })
        
        fig, ax = plt.subplots(figsize=(16, 16))
        
        try:
            # Get plan for this agent
            plan_x = plan_xu[:, agent_idx, :4]
            
            # Get map directory from hyperparams or batch extras
            map_dir = None
            if 'data_loc_dict' in hyperparams:
                data_loc_dict = hyperparams['data_loc_dict']
                if isinstance(data_loc_dict, str):
                    import ast
                    try:
                        data_loc_dict = ast.literal_eval(data_loc_dict)
                    except:
                        pass
                if isinstance(data_loc_dict, dict) and 'imptc' in data_loc_dict:
                    map_dir = os.path.join(data_loc_dict['imptc'], 'map_rasters')
            
            # Plot input batch (history, future, neighbors, map)
            plan_vis.plot_plan_input_batch(
                batch_filtered,
                batch_idx=agent_idx,
                ax=ax,
                legend=False,
                show=False,
                close=False,
                use_full_map=True,
                use_map=True,
                full_map_dir=map_dir,
            )
            
            # Set title to dynamics model name
            title = "DiffGM3" if args.dynamics_model == "gm3" else "Unicycle Model"
            # ax.set_title(title, fontsize=36, fontweight="bold")
            
            # Get ego agent's current position for reference
            pred_agent_history_xy = batch_filtered.agent_hist[agent_idx].cpu()
            ego_pos = pred_agent_history_xy[-1, :2].numpy()
            
            # Plot all other agents in the scene at current time
            if hasattr(batch, 'extras') and 'all_agents_in_scene' in batch.extras:
                all_agents = batch.extras['all_agents_in_scene'][0]  # First sample in batch
                
                # Find agents near the ego agent (within reasonable distance)
                for other_agent_name, agent_data in all_agents.items():
                    if agent_data is None or len(agent_data) == 0:
                        continue
                    
                    # agent_data is (timesteps, state_dim)
                    if agent_data.shape[0] > 0:
                        # Get current position (last timestep)
                        current_pos = agent_data[-1, :2]
                        
                        # Plot trajectory with bolder line
                        ax.plot(agent_data[:, 0], agent_data[:, 1], c="gray", ls=":", alpha=0.5, linewidth=2)
                        ax.scatter(current_pos[0], current_pos[1], s=100, c="gray", alpha=0.7, marker="o")
            
            # Plot plan with bolder line
            ax.plot(plan_x[..., 0], plan_x[..., 1], c="blue", ls="-", linewidth=4, label="Plan")
            
            # Plot plan candidates if available
            if 'plan.fan.candidate_xu' in outputs:
                plan_candidates_x = outputs['plan.fan.candidate_xu'][agent_idx][..., :2].cpu().numpy()
                ax.plot(plan_candidates_x[..., 0].transpose(1, 0), plan_candidates_x[..., 1].transpose(1, 0), 
                       c="lightsteelblue", ls="-", linewidth=2, label="Plan candidates")
            
            # Update legend to include all agents
            handles, labels = ax.get_legend_handles_labels()
            # Add entry for all other agents if they were plotted
            if hasattr(batch, 'extras') and 'all_agents_in_scene' in batch.extras:
                if "gray" not in [str(h.get_color()) for h in handles]:
                    from matplotlib.lines import Line2D
                    handles.append(Line2D([0], [0], color='gray', ls=':', linewidth=2, label='Other agents'))
                    labels.append('Other agents')
            
            # Remove axes for cleaner visualization
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel('')
            ax.set_ylabel('')
            
            # Save figure without legend
            output_path = os.path.join(
                output_dir, args.dynamics_model,
                f"scene_{scene_idx:03d}_{args.dynamics_model}.png"
            )
            fig.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"  Saved: {output_path}")
            
            # Save legend as separate figure
            # fig_legend, ax_legend = plt.subplots(figsize=(12, 6))
            # ax_legend.axis('off')
            # fig_legend.legend(handles=handles, labels=labels, loc="center", frameon=True, fontsize=20)
            # legend_path = os.path.join(
            #     output_dir,
            #     f"scene_{scene_idx:03d}_{args.dynamics_model}_legend.png"
            # )
            # fig_legend.savefig(legend_path, dpi=150, bbox_inches='tight')
            # print(f"  Saved legend: {legend_path}")
            # plt.close(fig_legend)
            
            plt.close(fig)
            
        except Exception as e:
            print(f"  Error visualizing agent {agent_idx}: {e}")
            import traceback
            traceback.print_exc()
            plt.close(fig)
            continue


def main():
    # Set seeds
    set_all_seeds(args.seed)
    
    # Create output directory
    pathlib.Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {args.output_dir}")
    
    # Find local model directory (most recent experiment)
    experiments_dir = pathlib.Path("./experiments")
    if experiments_dir.exists():
        # Search for model directories matching the dynamics model
        pattern = f"diffstack_imptc_{args.dynamics_model}_7-*"
        model_dirs = sorted(experiments_dir.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
        if model_dirs:
            model_dir = str(model_dirs[0])
        else:
            print(f"Error: Could not find local model directory matching pattern '{pattern}'")
            sys.exit(1)
    else:
        print("Error: Could not find experiments directory")
        sys.exit(1)
    
    print(f"Model directory: {model_dir}")
    
    # Load hyperparameters (tries local config first, then wandb)
    try:
        hyperparams = load_hyperparams(model_dir, args.run_id, args.project)
    except Exception as e:
        print(f"Error loading hyperparameters: {e}")
        sys.exit(1)
    
    # Set device in hyperparams
    hyperparams["device"] = args.device
    
    # Load model
    device = torch.device(args.device)
    diffstack, model_registrar = load_model(hyperparams, model_dir, args.device)
    
    # Prepare data
    eval_dataset, eval_dataloader, input_wrapper = prepare_data(hyperparams, rank=0)
    
    # Select random scenes
    scene_indices = select_random_batches(eval_dataset, args.num_scenes, seed=args.seed)
    print(f"Selected {len(scene_indices)} scenes with seed {args.seed}")
    
    # Visualize scenes
    for scene_idx, data_idx in enumerate(scene_indices):
        # Get single sample and manually batch it
        sample = eval_dataset[data_idx]
        
        # Use dataloader's collate function if available, otherwise use default
        if hasattr(eval_dataloader, 'collate_fn') and eval_dataloader.collate_fn is not None:
            batch = eval_dataloader.collate_fn([sample])
        else:
            # Fallback: manually create a batch
            from torch.utils.data import default_collate
            try:
                batch = default_collate([sample])
            except:
                # If that fails, just use the sample as-is
                batch = sample
        
        visualize_batch(
            batch,
            diffstack,
            input_wrapper,
            hyperparams,
            batch_idx=0,
            output_dir=args.output_dir,
            scene_idx=scene_idx,
        )
    
    print(f"\nVisualization complete! Output saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
