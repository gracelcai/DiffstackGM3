from enum import unique
import json
import os
import numpy as np
import torch
from PIL import Image

from collections import defaultdict, OrderedDict
from typing import Dict, Optional, Union, Any, Tuple

from nuscenes.map_expansion.map_api import NuScenesMap

from trajdata.data_structures.batch import AgentBatch
from trajdata.data_structures.agent import AgentType
from trajdata.data_structures.batch import AgentBatch, SceneBatch
from trajdata.maps import RasterizedMap

from diffstack.utils.utils import subsample_traj
from diffstack.utils.pred_utils import compute_ade_pt

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.animation import FuncAnimation
from matplotlib.axes import Axes


def legend_unique_labels(ax, **kwargs):
    handles, labels = ax.get_legend_handles_labels()
    labels, legend_ids = np.unique(labels, return_index=True)
    handles = [handles[i] for i in legend_ids]
    plt.legend(handles, labels, **kwargs)


def render_imptc_map(ax: Axes, map_patch: torch.Tensor, agent_pos: np.ndarray, 
                     patch_size: int = 100, resolution: float = 0.1, 
                     alpha: float = 0.3) -> None:
    """
    Render IMPTC segmentation map patch as shaded regions.
    
    Args:
        ax: Matplotlib axis to draw on
        map_patch: [C, H, W] map tensor where channels are:
                   - Channel 0: road/bikelane (green)
                   - Channel 1: lines/crosswalk (yellow)
                   - Channel 2: sidewalk (blue)
        agent_pos: [x, y] agent position in world coordinates
        patch_size: Size of map patch in pixels (default: 100)
        resolution: Meters per pixel (default: 0.1)
        alpha: Transparency for map overlay (default: 0.3)
    """
    if map_patch is None or map_patch.numel() == 0:
        return
    
    try:
        # Convert tensor to numpy if needed
        if isinstance(map_patch, torch.Tensor):
            map_data = map_patch.cpu().numpy()
        else:
            map_data = map_patch
        
        # Ensure we have the right shape
        if map_data.ndim != 3 or map_data.shape[0] < 1:
            return
        
        # Map is centered at agent, so calculate world coordinates of patch corners
        # patch_size is in pixels, resolution is meters/pixel
        half_size_m = (patch_size / 2.0) * resolution
        left = agent_pos[0] - half_size_m
        right = agent_pos[0] + half_size_m
        bottom = agent_pos[1] - half_size_m
        top = agent_pos[1] + half_size_m
        
        # Combine channels into RGB image for visualization
        # Ensure we have at least 3 channels, pad with zeros if needed
        channels = max(3, map_data.shape[0])
        map_rgb = np.zeros((map_data.shape[1], map_data.shape[2], 3), dtype=np.float32)
        
        # Channel 0 (road/bikelane) -> Green
        if map_data.shape[0] > 0:
            map_rgb[:, :, 1] = np.clip(map_data[0], 0, 1)
        # Channel 1 (lines/crosswalk) -> Red  
        if map_data.shape[0] > 1:
            map_rgb[:, :, 0] = np.clip(map_data[1], 0, 1)
        # Channel 2 (sidewalk) -> Blue
        if map_data.shape[0] > 2:
            map_rgb[:, :, 2] = np.clip(map_data[2], 0, 1)
        
        # Display map as shaded overlay
        # origin='lower' ensures y-axis matches world coordinates
        ax.imshow(map_rgb, extent=(left, right, bottom, top), origin='lower', 
                  alpha=alpha, zorder=1, interpolation='nearest')
    except Exception as e:
        print(f"Error rendering map: {e}")
        return


def render_full_imptc_map(ax: Axes, map_dir: str, alpha: float = 0.25) -> None:
    """Render the full IMPTC segmentation map from disk.

    Args:
        ax: Matplotlib axis to draw on
        map_dir: Directory containing channel_*.png and metadata.json
        alpha: Transparency for map overlay
    """
    try:
        metadata_path = os.path.join(map_dir, "metadata.json")
        if not os.path.exists(metadata_path):
            print(f"[Map Debug] metadata.json not found in {map_dir}")
            return

        with open(metadata_path, "r") as f:
            metadata = json.load(f)

        bounds = metadata.get("bounds")
        resolution = metadata.get("resolution", 0.1)
        if not bounds or len(bounds) != 4:
            print(f"[Map Debug] Invalid bounds in metadata: {bounds}")
            return

        x_min, x_max, y_min, y_max = bounds

        channels = []
        for c in range(3):
            channel_path = os.path.join(map_dir, f"channel_{c}.png")
            if not os.path.exists(channel_path):
                print(f"[Map Debug] Missing channel_{c}.png in {map_dir}")
                channels.append(None)
                continue
            img = Image.open(channel_path).convert('L')
            channel = np.array(img, dtype=np.float32) / 255.0
            channels.append(channel)

        # Pad missing channels with zeros
        valid_channels = [ch for ch in channels if ch is not None]
        max_h = max([ch.shape[0] for ch in valid_channels]) if valid_channels else 0
        max_w = max([ch.shape[1] for ch in valid_channels]) if valid_channels else 0
        map_rgb = np.zeros((max_h, max_w, 3), dtype=np.float32)

        if channels[0] is not None:
            map_rgb[: channels[0].shape[0], : channels[0].shape[1], 1] = np.clip(channels[0], 0, 1)  # Green
        if channels[1] is not None:
            map_rgb[: channels[1].shape[0], : channels[1].shape[1], 0] = np.clip(channels[1], 0, 1)  # Red
        if channels[2] is not None:
            map_rgb[: channels[2].shape[0], : channels[2].shape[1], 2] = np.clip(channels[2], 0, 1)  # Blue

        # Apply Gaussian smoothing to reduce splotchiness
        from scipy.ndimage import gaussian_filter
        for c in range(3):
            map_rgb[:, :, c] = gaussian_filter(map_rgb[:, :, c], sigma=1.5)

        # Extent uses world coordinates from metadata bounds
        # Use bilinear interpolation for smoother appearance
        ax.imshow(map_rgb, extent=(x_min, x_max, y_min, y_max), origin='lower', alpha=alpha, zorder=0, interpolation='bilinear')
        print(f"[Map Debug] Rendered full map from {map_dir} with extent ({x_min}, {x_max}, {y_min}, {y_max}) and resolution {resolution}")
    except Exception as e:
        print(f"[Map Debug] Error rendering full map: {e}")
        return


def plot_plan_input_batch(
    batch: Union[AgentBatch, SceneBatch],
    batch_idx: int,
    ax: Optional[Axes] = None,
    legend: bool = True,
    show: bool = True,
    close: bool = True,
    use_map: bool = True,
    use_full_map: bool = False,
    full_map_dir: Optional[str] = None,
) -> None:
    if ax is None:
        _, ax = plt.subplots()

    # For now we just convert SceneBatch to AgentBatch
    if isinstance(batch, SceneBatch):
        batch = batch.to_agent_batch(batch.extras["pred_agent_ind"])

    agent_name: str = batch.agent_name[batch_idx]
    agent_type: AgentType = AgentType(batch.agent_type[batch_idx].item())
    ax.set_title(f"{str(agent_type)}/{agent_name}")

    pred_agent_history_xy: torch.Tensor = batch.agent_hist[batch_idx].cpu()
    pred_agent_future_xy: torch.Tensor = batch.agent_fut[batch_idx, :, :2].cpu()
    neighbor_hist = batch.neigh_hist[batch_idx].cpu()
    neighbor_fut = batch.neigh_fut[batch_idx].cpu()
    # The index of the current time step depends on the padding direction when the history is incomplete.
    if batch.history_pad_dir == batch.history_pad_dir.AFTER:
        pred_agent_cur_ind = batch.agent_hist_len[batch_idx].cpu() - 1
        neighbor_cur_ind = batch.neigh_hist_len[batch_idx].cpu() - 1
    else:
        pred_agent_cur_ind = -1
        neighbor_cur_ind = [-1 for _ in range(neighbor_hist.shape[0])]

    robot_ind: torch.Tensor = batch.extras['robot_ind'][batch_idx].cpu()
    lane_projection_points: torch.Tensor = batch.extras['lane_projection_points'][batch_idx].cpu()
    goal: torch.Tensor = batch.extras['goal'][batch_idx].cpu()

    # Map visualization
    if use_map:
        if use_full_map and full_map_dir is None:
            extras = getattr(batch, "extras", None)
            if isinstance(extras, dict):
                full_map_dir = extras.get("map_dir") or extras.get("full_map_dir")

        if use_full_map and full_map_dir:
            render_full_imptc_map(ax, full_map_dir, alpha=0.2)
        elif getattr(batch, "maps", None) is not None:
            map_patch = batch.maps[batch_idx]
            agent_pos = pred_agent_history_xy[-1, :2].numpy()  # Current agent position
            
            # Try using transformation matrices if available (for NuScenes-like datasets)
            if hasattr(batch, 'agents_from_world_tf') and hasattr(batch, 'rasters_from_world_tf'):
                try:
                    agent_from_world_tf: torch.Tensor = batch.agents_from_world_tf[batch_idx].cpu()
                    world_from_raster_tf: torch.Tensor = torch.linalg.inv(
                        batch.rasters_from_world_tf[batch_idx].cpu()
                    )
                    agent_from_raster_tf: torch.Tensor = agent_from_world_tf @ world_from_raster_tf
                    patch_size: int = batch.maps[batch_idx].shape[-1]

                    left_extent: float = (agent_from_raster_tf @ torch.tensor([0.0, 0.0, 1.0]))[0].item()
                    right_extent: float = (agent_from_raster_tf @ torch.tensor([patch_size, 0.0, 1.0]))[0].item()
                    bottom_extent: float = (agent_from_raster_tf @ torch.tensor([0.0, patch_size, 1.0]))[1].item()
                    top_extent: float = (agent_from_raster_tf @ torch.tensor([0.0, 0.0, 1.0]))[1].item()

                    ax.imshow(
                        RasterizedMap.to_img(batch.maps[batch_idx].cpu()),
                        extent=(left_extent, right_extent, bottom_extent, top_extent),
                        alpha=0.3,
                    )
                except:
                    # Fall back to simple IMPTC-style rendering
                    render_imptc_map(ax, map_patch, agent_pos, patch_size=100, resolution=0.1, alpha=0.2)
            else:
                # Use simple IMPTC-style rendering (no transformation matrices)
                render_imptc_map(ax, map_patch, agent_pos, patch_size=100, resolution=0.1, alpha=0.2)

    # Lanes
    # if robot_ind >= 0:
    #     ax.scatter(
    #         lane_projection_points[:, 0],
    #         lane_projection_points[:, 1],
    #         s=15,
    #         c="black",
    #         label="Lane projections",
    #     )
    #     if 'lanes_near_goal' in batch.extras:
    #         lanes_near_goal = batch.extras['lanes_near_goal'][batch_idx]
    #         ax.plot([], [], c="grey", ls="--", label="Goal lanes")
    #         for lane_near_goal in lanes_near_goal:
    #             if lane_near_goal.ndim >= 2 and lane_near_goal.shape[0] > 0:
    #                 ax.plot(lane_near_goal[:, 0], lane_near_goal[:, 1], c="grey", ls="--")

    # Pred agent
    # ax.plot(pred_agent_history_xy[..., 0], pred_agent_history_xy[..., 1], c="orange", ls="--", label="Agent History")
    # ax.quiver(
    #     pred_agent_history_xy[..., 0],
    #     pred_agent_history_xy[..., 1],
    #     pred_agent_history_xy[..., -1],
    #     pred_agent_history_xy[..., -2],
    #     color="k",
    #     # scale=50,
    #     width=2e-3,
    # )
    # ax.plot(pred_agent_future_xy[..., 0], pred_agent_future_xy[..., 1], c="violet", label="Agent Future")
    # ax.scatter(pred_agent_history_xy[pred_agent_cur_ind, 0], pred_agent_history_xy[pred_agent_cur_ind, 1], s=20, c="orangered", label="Agent Current")

    # Ego + goal
    if robot_ind >= 0:
        ego_hist = neighbor_hist[robot_ind]
        ego_fut = neighbor_fut[robot_ind]
        ax.plot(ego_hist[:, 0], ego_hist[:, 1], c="olive", ls="--", label="Ego History")
        ax.plot(ego_fut[:, 0], ego_fut[:, 1], c="darkgreen", label="Ego Future")
        ax.scatter(
            ego_hist[None, neighbor_cur_ind[robot_ind], 0],
            ego_hist[None, neighbor_cur_ind[robot_ind], 1],
            s=150,
            c="red",
            label="Ego Current",
        )
        ax.scatter(goal[None, 0], goal[None, 1], s=120, c="purple", label="Goal")

    # Neighbors
    neighbors_idx = [i for i in range(batch.num_neigh[batch_idx]) if i != robot_ind]
    if len(neighbors_idx) > 0:
        ax.plot([], [], c="olive", ls="--", label="Neighbor History")
        for n in neighbors_idx:
            ax.plot(neighbor_hist[n, :, 0], neighbor_hist[n, :, 1], c="olive", ls="--")

        ax.plot([], [], c="darkgreen", label="Neighbor Future")
        for n in neighbors_idx:
            ax.plot(neighbor_fut[n, :, 0], neighbor_fut[n, :, 1], c="darkgreen")

        ax.scatter(
            torch.stack([neighbor_hist[n, neighbor_cur_ind[n], 0] for n in neighbors_idx], dim=0),
            torch.stack([neighbor_hist[n, neighbor_cur_ind[n], 1] for n in neighbors_idx], dim=0),
            s=120,
            c="black",
            label="Neighbor Current",
        )

    # Ego conditioning in prediction
    if batch.robot_fut is not None and batch.robot_fut.shape[1] > 0:
        raise NotImplementedError()

    # Formatting
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(False)
    ax.axis("equal")

    if legend:
        ax.legend(loc="best", frameon=True)

    if show:
        plt.show()

    if close:
        plt.close()

    return ax



def plot_plan_result(
    plan_x: np.ndarray,
    ax: Optional[Axes] = None,
) -> None:
    if ax is None:
        _, ax = plt.subplots()
    ax.plot(plan_x[..., 0], plan_x[..., 1], c="blue", ls="-", label="Plan")

    return ax


def plot_plan_candidates(
    plan_candidates_x: np.ndarray,
    batch_idx: int,
    ax: Optional[Axes] = None,
) -> None:
    if ax is None:
        _, ax = plt.subplots()
    ax.plot(plan_candidates_x[..., 0].transpose(1, 0), plan_candidates_x[..., 1].transpose(1, 0), c="lightsteelblue", ls="-", label="Plan candidates")

    return ax


def create_trajectory_comparison_video(
    batch: Union[AgentBatch, SceneBatch],
    plan_xu: np.ndarray,
    batch_idx: int,
    output_path: str = "trajectory_comparison.gif",
    fps: int = 10,
    figsize: Tuple[int, int] = (10, 8),
) -> None:
    """
    Create an animated video comparing ground truth and predicted trajectories.
    Uses efficient animation updates instead of redrawing entire plot each frame.
    
    Args:
        batch: AgentBatch or SceneBatch containing trajectory data
        plan_xu: Planned trajectory from DiffStack model, shape (T, 4) or (T, 6) containing [x, y, ...]
        batch_idx: Index within the batch to visualize
        output_path: Path to save the video/GIF
        fps: Frames per second for the animation
        figsize: Figure size in inches
    """
    if isinstance(batch, SceneBatch):
        batch = batch.to_agent_batch(batch.extras["pred_agent_ind"])
    
    # Extract trajectory data
    agent_name: str = batch.agent_name[batch_idx]
    agent_type: AgentType = AgentType(batch.agent_type[batch_idx].item())
    
    agent_hist = batch.agent_hist[batch_idx].cpu().numpy()
    agent_fut = batch.agent_fut[batch_idx, :, :2].cpu().numpy()
    
    # Get current agent index in history
    if batch.history_pad_dir == batch.history_pad_dir.AFTER:
        agent_cur_idx = batch.agent_hist_len[batch_idx].cpu().item() - 1
    else:
        agent_cur_idx = -1
    
    # Extract plan trajectory (x, y coordinates)
    if isinstance(plan_xu, torch.Tensor):
        plan_traj = plan_xu[:, :2].cpu().numpy()
    else:
        plan_traj = plan_xu[:, :2]
    
    # Get neighbors for context
    neighbor_hist = batch.neigh_hist[batch_idx].cpu().numpy()
    neighbor_fut = batch.neigh_fut[batch_idx].cpu().numpy()
    
    if batch.history_pad_dir == batch.history_pad_dir.AFTER:
        neighbor_cur_idx = batch.neigh_hist_len[batch_idx].cpu().numpy() - 1
    else:
        neighbor_cur_idx = np.full(neighbor_hist.shape[0], -1, dtype=int)
    
    robot_ind = batch.extras['robot_ind'][batch_idx].cpu().item() if isinstance(batch.extras['robot_ind'][batch_idx], torch.Tensor) else batch.extras['robot_ind'][batch_idx]
    
    # Determine plot extent based on all trajectories
    all_x = np.concatenate([agent_hist[:, 0], agent_fut[:, 0], plan_traj[:, 0], neighbor_hist[:, :, 0].flatten()])
    all_y = np.concatenate([agent_hist[:, 1], agent_fut[:, 1], plan_traj[:, 1], neighbor_hist[:, :, 1].flatten()])
    
    x_min, x_max = all_x.min() - 5, all_x.max() + 5
    y_min, y_max = all_y.min() - 5, all_y.max() + 5
    
    # Total time steps: history + future
    num_hist = agent_hist.shape[0]
    num_fut = agent_fut.shape[0]
    total_steps = num_hist + num_fut + num_fut  # extra future steps for predictions
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Set up static plot elements
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('X Position (m)')
    ax.set_ylabel('Y Position (m)')
    
    # Plot segmentation map if available
    full_map_dir = None
    extras = getattr(batch, "extras", None)
    if isinstance(extras, dict):
        full_map_dir = extras.get("map_dir") or extras.get("full_map_dir")

    if full_map_dir:
        try:
            render_full_imptc_map(ax, full_map_dir, alpha=0.2)
            print(f"[Map Debug] Full map rendered from {full_map_dir}")
        except Exception as e:
            print(f"[Map Debug] Error rendering full map: {e}")
    elif hasattr(batch, 'maps') and batch.maps is not None:
        try:
            map_patch = batch.maps[batch_idx]
            agent_pos = agent_hist[-1, :2]  # Current position
            print(f"[Map Debug] Map shape: {map_patch.shape}, Agent pos: {agent_pos}")
            render_imptc_map(ax, map_patch, agent_pos, patch_size=100, resolution=0.1, alpha=0.2)
            print(f"[Map Debug] Map rendered successfully")
        except Exception as e:
            print(f"[Map Debug] Error rendering map: {e}")
    else:
        print(f"[Map Debug] No maps in batch (hasattr: {hasattr(batch, 'maps')}, maps is not None: {getattr(batch, 'maps', None) is not None})")
    
    # Plot reference trajectories (static)
    ax.plot(agent_fut[:, 0], agent_fut[:, 1], 'v--', color='gray', 
           linewidth=1, alpha=0.3, label='Full GT Future (reference)', markersize=3)
    
    # Plot neighbors for context (static)
    if robot_ind >= 0:
        ego_hist = neighbor_hist[int(robot_ind)]
        ego_fut = neighbor_fut[int(robot_ind)]
        ax.plot(ego_hist[:, 0], ego_hist[:, 1], 'o--', color='olive', 
               linewidth=1.5, label='Ego History', alpha=0.7)
        ax.plot(ego_fut[:, 0], ego_fut[:, 1], 's--', color='darkgreen', 
               linewidth=1.5, label='Ego GT Future', alpha=0.7)
    
    neighbor_indices = [i for i in range(neighbor_hist.shape[0]) if i != robot_ind and i >= 0]
    if len(neighbor_indices) > 0:
        for n_idx in neighbor_indices[:3]:  # Limit to 3 neighbors for clarity
            n_idx = int(n_idx)
            ax.plot(neighbor_hist[n_idx, :, 0], neighbor_hist[n_idx, :, 1], 
                   'o--', color='olive', linewidth=1, alpha=0.4)
            ax.plot(neighbor_fut[n_idx, :, 0], neighbor_fut[n_idx, :, 1], 
                   's--', color='darkgreen', linewidth=1, alpha=0.4)
    
    # Initialize dynamic line objects for efficient updates
    hist_line, = ax.plot([], [], 'o-', color='orange', linewidth=2, label='History', markersize=4)
    gt_fut_line, = ax.plot([], [], 's-', color='violet', linewidth=2, label='GT Future', markersize=4)
    pred_line, = ax.plot([], [], '^-', color='blue', linewidth=2.5, label='Predicted Trajectory', 
                         markersize=5, alpha=0.8)
    
    # Initialize scatter plots for current positions
    hist_scatter = ax.scatter([], [], color='orangered', s=150, marker='o', label='Current (agent)',
                             zorder=5, edgecolors='black', linewidth=2)
    gt_fut_scatter = ax.scatter([], [], color='violet', s=100, marker='s', zorder=4)
    pred_scatter = ax.scatter([], [], color='blue', s=100, marker='^', zorder=4, 
                             edgecolors='darkblue', linewidth=1)
    
    title_text = ax.text(0.5, 0.98, '', transform=ax.transAxes, ha='center', va='top',
                        fontsize=11, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax.legend(loc='best', fontsize=9, framealpha=0.9)
    
    def init():
        """Initialize animation frame"""
        hist_line.set_data([], [])
        gt_fut_line.set_data([], [])
        pred_line.set_data([], [])
        hist_scatter.set_offsets(np.empty((0, 2)))
        gt_fut_scatter.set_offsets(np.empty((0, 2)))
        pred_scatter.set_offsets(np.empty((0, 2)))
        title_text.set_text('')
        return hist_line, gt_fut_line, pred_line, hist_scatter, gt_fut_scatter, pred_scatter, title_text
    
    def animate(frame):
        """Update animation frame"""
        # Show history up to current time
        current_hist_idx = min(frame, num_hist - 1)
        
        # Update historical trajectory
        hist_line.set_data(agent_hist[:current_hist_idx+1, 0], agent_hist[:current_hist_idx+1, 1])
        hist_scatter.set_offsets(agent_hist[[current_hist_idx]])
        
        # Update future trajectories when past history
        if frame >= num_hist:
            future_idx = min(frame - num_hist, num_fut - 1)
            
            # Ground truth future
            combined_gt = np.vstack([agent_hist[[current_hist_idx]], agent_fut[:future_idx+1]])
            gt_fut_line.set_data(combined_gt[:, 0], combined_gt[:, 1])
            gt_fut_scatter.set_offsets(agent_fut[[future_idx]])
            
            # Predicted trajectory
            combined_pred = np.vstack([agent_hist[[current_hist_idx]], plan_traj[:future_idx+1]])
            pred_line.set_data(combined_pred[:, 0], combined_pred[:, 1])
            pred_scatter.set_offsets(plan_traj[[future_idx]])
        else:
            gt_fut_line.set_data([], [])
            pred_line.set_data([], [])
            gt_fut_scatter.set_offsets(np.empty((0, 2)))
            pred_scatter.set_offsets(np.empty((0, 2)))
        
        # Update title
        title_text.set_text(f"{str(agent_type)}/{agent_name} - Frame {frame}/{total_steps}")
        
        return hist_line, gt_fut_line, pred_line, hist_scatter, gt_fut_scatter, pred_scatter, title_text
    
    # Create animation with efficient blit updates
    anim = FuncAnimation(fig, animate, init_func=init, frames=total_steps, 
                        interval=1000//fps, blit=True, repeat=True)
    
    # Save animation
    try:
        from matplotlib.animation import PillowWriter
        writer = PillowWriter(fps=fps)
        anim.save(output_path, writer=writer)
        print(f"Video saved to {output_path}")
    except Exception as e:
        print(f"Error saving with PillowWriter: {e}")
        try:
            anim.save(output_path, writer='imagemagick', fps=fps)
            print(f"Video saved to {output_path} using imagemagick")
        except Exception as e2:
            print(f"Error saving video: {e2}")
    
    plt.close(fig)


def plot_map(dataroot: Optional[str], map_name: Optional[str], map_patch: Tuple[float, float, float, float], nusc_map: Optional[NuScenesMap], figsize=(24, 24)) -> Tuple[Figure, plt.Axes]:
    if nusc_map is None:
        assert dataroot is not None and map_name is not None, "Must provide map_obj or path to map file."
        nusc_map = NuScenesMap(dataroot, map_name)
    bitmap = None #BitMap(dataroot, map_name, 'basemap')

    return nusc_map.render_map_patch(map_patch, 
                                     ['drivable_area',
                                      'road_segment',
                                      # 'road_block',
                                      'lane',
                                      'ped_crossing',
                                      'walkway',
                                      'stop_line',
                                      'carpark_area',
                                      'road_divider',
                                      'lane_divider'], 
                                     alpha=0.05,
                                     render_egoposes_range=False, 
                                     bitmap=bitmap,
                                     figsize=figsize,
                                     render_legend=False,
                                     )


def visualize_plan_batch(nusc_maps, scenes, x_t, y_t, plan_data, plot_data, titles, plot_styles, num_plots, planner, ph, planh):

    allowed_plot_styles = ["anim_iters", "compare_futures", "fan_with_pred", "compare_fan_vs_mpc"]
    if not all([x in allowed_plot_styles for x in plot_styles]):
        raise ValueError(f"Not all requested plot styles are known.\n  Requested: {plot_styles}.\n  Known: {allowed_plot_styles}")

    plot_margin_m = 60
    plan_color = 'coral'
    ego_gt_color = 'royalblue'
    gt_color = 'black'
    pred_color = 'orange'
    pred_gt_color = 'black'
    plan_gt_color = 'red'
    plan_nof_color = 'purple'
    plan_nopred_color = 'grey'
    plan_tree_color = 'brown'
    ego_gthcost_color = 'green'
    mpc_plan_color = 'green'

    plan_metrics, plan_iters = plot_data['plan']
    nopred_plan_metrics, nopred_plan_iters = plot_data['nopred_plan']
    # nof_plan_metrics, nof_plan_iters = plot_data['nof_plan']
    gt_plan_metrics, gt_plan_iters = plot_data['gt_plan']

    output = defaultdict(list)
    plotted_inds = []

    def index_plan_iters(plan_iters, batch_i):
        skip_list = ['x', 'u', 'cost', 'all_gt_neighbors', 'gt_neighbors', 'cost_components', 'hcost_components']
        res = {}
        for k, v in plan_iters.items():
            if k in skip_list:
                continue
            if v is None:
                res[k] = None
            elif isinstance(v, list) or isinstance(v, tuple):
                res[k] = v[batch_i].cpu().numpy()
            elif v.ndim == 1:
                res[k] = v[batch_i].cpu().numpy()
            else:
                res[k] = v[:, batch_i].cpu().numpy()
        return res

    def apply_offset(xy, offset_x):
        if offset_x is not None:
            while offset_x.ndim < xy.ndim:
                offset_x = offset_x[None]
            xy = xy[..., :2] + offset_x[..., :2]
        return xy

    def plot_traj(ax, xy, offset_x, label=None, c=None, plot_dot=True, linewidth=1.5, **kwargs):
        xy = apply_offset(xy, offset_x)
        if plot_dot:
            ax.scatter(xy[[0], ..., 0], xy[[0], ..., 1], c=c, s=80.0)
        ax_plots = ax.plot(xy[..., 0], xy[..., 1], label=label, c=c, linewidth=linewidth, **kwargs)
        return ax_plots
    
    def plot_preds(ax, xy, offset_x, probs=None, label=None, c=None, linewidth=0.75, alphas=None, **kwargs):
        xy = apply_offset(xy, offset_x)
        if probs is None:
            ax_plots = ax.plot(xy[..., 0], xy[..., 1], label=label, c=c, linewidth=linewidth, **kwargs)
        else:
            # Normalize probs to 0.2...1
            if alphas is None:
                alphas = probs / probs.max() * 0.6 + 0.4
            # Unfortunately there is no support for multiple alpha values so we need to loop
            ax_plots = []
            for i in range(xy.shape[1]):
                ax_plots.extend(ax.plot(xy[:, i, 0], xy[:, i, 1], label=label, c=c, linewidth=linewidth, alpha=alphas[i], **kwargs))
        return ax_plots
        
    def plot_lane(ax, lanes, offset_x, label="lane", c='black', marker='x', s=4, **kwargs):
        lanes = apply_offset(lanes, offset_x)
        ax.scatter(lanes[..., 0], lanes[..., 1], label=label, c=c, marker=marker, s=s, linewidths=1, **kwargs)

    plan_batch_filter = plan_iters['plan_batch_filter']
    pred_mus_batch = plot_data['y_dists'].mus[0, plan_batch_filter].cpu().numpy()  # (b, t, N, 2)
    pred_probs_batch = torch.exp(plot_data['y_dists'].log_pis[0, plan_batch_filter, 0]).cpu().numpy()  # (b, N)
    gt_pred_xy_batch = y_t[plan_batch_filter].cpu().numpy()
    gt_pred_target_xy_batch = plot_data['y_for_pred'][plan_batch_filter].cpu().numpy()  # differs from g
    x_t_batch = x_t[plan_batch_filter, -1:, :2].cpu().numpy()
    pred_ade_unbiased = compute_ade_pt(plot_data['predictions'], y_t)[plan_batch_filter]
    pred_ade_biased = compute_ade_pt(plot_data['predictions'], plot_data['y_for_pred'])[plan_batch_filter]
    cost_components_batch = plan_iters['cost_components'].mean(0).cpu().numpy()
    hcost_components_batch = plan_iters['hcost_components'].mean(0).cpu().numpy()

    assert len(gt_plan_metrics['hcost']) == len(plan_metrics['hcost'])
    assert len(pred_ade_unbiased) == len(plan_metrics['hcost'])
    assert cost_components_batch.shape[0] == gt_pred_xy_batch.shape[0]
    assert hcost_components_batch.shape[0] == gt_pred_xy_batch.shape[0]

    # Choose evenly spaced examples across the filtered batch to visualize
    total_examples = gt_pred_xy_batch.shape[0]
    if num_plots and num_plots > 0:
        num_examples = min(num_plots, total_examples)
        selected_indices = np.unique(np.linspace(0, total_examples - 1, num=num_examples, dtype=int))
    else:
        selected_indices = np.arange(total_examples)

    for batch_i in selected_indices:

        scene = scenes[batch_i]
        offset_x = np.array([scene.x_min, scene.y_min, 0., 0.])
        plan_iters_i = index_plan_iters(plan_iters, batch_i)
        gt_neighbors_xy = plan_iters['gt_neighbors'][:, :, batch_i].cpu().numpy()

        gt_pred_xy = gt_pred_xy_batch[batch_i]
        gt_pred_target_xy = gt_pred_target_xy_batch[batch_i]
        pred_mus = pred_mus_batch[batch_i]
        lanes_xy = plan_iters_i['lanes']
        lane_points_xy = plan_iters_i['lane_points']
        gt_neighbors_xy = gt_neighbors_xy[np.logical_not(np.isnan(gt_neighbors_xy[:, 0, 0]))]

        pred_t_xy = x_t_batch[batch_i]
        gt_pred_xy = np.concatenate([pred_t_xy, gt_pred_xy], axis=0)
        pred_mus = np.concatenate([pred_t_xy[:, None].repeat(pred_mus.shape[1], axis=1), pred_mus], axis=0)

        if planner in ['mpc', 'fan_mpc']:
            last_plan_x = plan_iters['x'][-1][:, batch_i].cpu().numpy() 
            last_nopred_plan_x = nopred_plan_iters['x'][-1][:, batch_i].cpu().numpy()
            # last_nof_plan_x = nof_plan_iters['x'][-1][:, batch_i].cpu().numpy()
            last_gt_plan_x = gt_plan_iters['x'][-1][:, batch_i].cpu().numpy()
            plan_gt_xy = plan_iters_i['x_gt'][:, :2]
            plan_gt_xy = np.concatenate([last_plan_x[:1, :2], plan_gt_xy], axis=0)  # append t0
            plan_cost_i = plan_iters['cost'][-1][batch_i].cpu().numpy()/plan_gt_xy.shape[0]
                    # # skip boring examples
                    # if len(plan_iters_i['gt_neighbors']) < 1:
                    #     continue
                    # is_interesting = False
                    # if (nof_plan_metrics['hcost'][batch_i] < gt_plan_metrics['hcost'][batch_i] - 0.01) and gt_plan_converged[batch_i]:
                    #     is_interesting = True
                    # if nopred_plan_metrics['hcost'][batch_i] > gt_plan_metrics['hcost'][batch_i] + 0.1:
                    #     is_interesting = True
                    # if not is_interesting:
                    #     continue

                    # add present

            # Filter
            # TODO
            plotted_inds.append(batch_i)

            label = (
                        f"{titles[batch_i]} \n" +
                        f"#{batch_i} n={len(gt_neighbors_xy)} conv={str(plan_iters_i['converged'])} " + 
                        f"pred_ade={pred_ade_biased[batch_i]:.3f} {pred_ade_unbiased[batch_i]:.3f} plan_mse={plan_metrics['mse'][batch_i]:.3f} plan_mcost={plan_cost_i:.3f} plan_hcost={plan_metrics['hcost'][batch_i]:.3f} \n" + 
                        # f"nof_plan_hcost={nof_plan_metrics['hcost'][batch_i]:.3f} nopred_plan_hcost={nopred_plan_metrics['hcost'][batch_i]:.3f}  gtplan_hcost={gt_plan_metrics['hcost'][batch_i]:.3f} \n" + 
                        f"nopred_plan_hcost={nopred_plan_metrics['hcost'][batch_i]:.3f}  gtplan_hcost={gt_plan_metrics['hcost'][batch_i]:.3f} \n" + 
                        f"nopred_regret_now={nopred_plan_metrics['hcost'][batch_i]-gt_plan_metrics['hcost'][batch_i]:.4f} " + 
                        f"nopred_regret_cache={plan_data['nopred_plan_hcost'][batch_i]-plan_data['gt_plan_hcost'][batch_i]:.4f}")
            print (label)

            # # Debug cost change
            # print (f"gt plan internal cost: {torch.stack([c[batch_i].cpu() for c in gt_plan_iters['cost']])}")
            # print (f"nof plan internal cost: {torch.stack([c[batch_i].cpu() for c in nof_plan_iters['cost']])}")
            # print (f"nopred plan internal cost: {torch.stack([c[batch_i].cpu() for c in nopred_plan_iters['cost']])}")
            # print (f"pred plan internal cost: {torch.stack([c[batch_i].cpu() for c in plan_iters['cost']])}")

            # Animate planning process
            if "anim_iters" in plot_styles:
                ref_agent_x = last_plan_x + offset_x[None]
                def anim_background():
                    fig, ax = plot_map(dataroot=None, map_name=None, nusc_map=nusc_maps[plan_data['map_name'][batch_i]],
                                            # map_name=env_helper.get_map_name_from_sample_token(), 
                                            map_patch=(ref_agent_x[:, 0].min() - plot_margin_m, 
                                                        ref_agent_x[:, 1].min() - plot_margin_m, 
                                                        ref_agent_x[:, 0].max() + plot_margin_m, 
                                                        ref_agent_x[:, 1].max() + plot_margin_m))
                    plot_lane(ax, lanes_xy, offset_x, c="pink")
                    if lane_points_xy is not None:
                        plot_lane(ax, lane_points_xy, offset_x, c="black")
                    plot_preds(ax, pred_mus[:, :, :2], offset_x, label='pred', c=pred_color, probs=pred_probs_batch[batch_i])
                    plot_traj(ax, gt_pred_xy[:, :2], offset_x, label='pred gt', c=pred_gt_color, plot_dot=True)
                    # In the case of prediction target offset, this will be different. 
                    plot_traj(ax, gt_pred_target_xy[:, :2], offset_x, label='pred gt', c=pred_gt_color, plot_dot=False)                        
                    plt.suptitle(label, fontsize=10)
                    return fig, ax

                def animate_plan_iters(fig, ax, plan_iters, *args, **kwargs):
                    xy = plan_iters['x'][0][:, batch_i].cpu().numpy()
                    ax_plot, = plot_traj(ax, xy, offset_x, *args, **kwargs)
                    ax_text = plt.text(0.05, 0.05, "Iter 0", transform=ax.transAxes)
                    def init():
                        return ax_plot,
                    def animate(i):
                        i = min(i, len(plan_iters['x'])-1)
                        xy = plan_iters['x'][i][:, batch_i].cpu().numpy()
                        xy = apply_offset(xy, offset_x)
                        ax_plot.set_data(xy[..., 0], xy[..., 1])
                        ax_text.set_text(f"Iter {i}; cost={plan_iters['cost'][i][batch_i].cpu().numpy():.3f}")
                        return ax_plot,
                    anim = FuncAnimation(fig, animate, init_func=init,
                                                frames=len(plan_iters['x'])+2, interval=60, blit=False)
                    plt.show()
                    plt.pause(1.0)
                    print("anim done")
                    return anim      
                                        
                # fig, ax = anim_background()
                # anim1 = animate_plan_iters(fig, ax, nopred_plan_iters, label='nopred plan', c=plan_nopred_color)
                # output['anim_iters_nopred'].append(anim1)

                # fig, ax = anim_background()
                # anim2 = animate_plan_iters(fig, ax, gt_plan_iters, label='gt plan', c=plan_gt_color)
                # output['anim_iters_gt'].append(anim2)

                fig, ax = anim_background()
                anim2 = animate_plan_iters(fig, ax, plan_iters, label='mpc plan', c=mpc_plan_color)
                output['anim_iters_mpc'].append(anim2)

                # anim1.save(save_plot_paths[batch_i] + '-nopred_plan.gif',writer='imagemagick', fps=2) 
                # anim2.save(save_plot_paths[batch_i] + '-gt_plan.gif',writer='imagemagick', fps=2) 
                # plt.show()
                # plt.pause(1.0)
                        
            # Plot compare plans
            if "compare_futures" in plot_styles:
                ref_agent_x = last_plan_x + offset_x[None]
                fig, ax = plot_map(dataroot=None, map_name=None, nusc_map=nusc_maps[plan_data['map_name'][batch_i]],
                                        map_patch=(ref_agent_x[:, 0].min() - plot_margin_m, 
                                                    ref_agent_x[:, 1].min() - plot_margin_m, 
                                                    ref_agent_x[:, 0].max() + plot_margin_m, 
                                                    ref_agent_x[:, 1].max() + plot_margin_m))

                plot_lane(ax, lanes_xy, offset_x, c="pink")
                if lane_points_xy is not None:
                    plot_lane(ax, lane_points_xy, offset_x, c="black")

                plot_preds(ax, pred_mus[:, :, :2], offset_x, label='pred', c=pred_color, probs=pred_probs_batch[batch_i])
                plot_traj(ax, gt_pred_xy[:, :2], offset_x, label='pred gt', c=pred_gt_color, plot_dot=True)
                # In the case of prediction target offset, this will be different. 
                plot_traj(ax, gt_pred_target_xy[:, :2], offset_x, label='pred gt', c=pred_gt_color, plot_dot=False)                        
                plot_traj(ax, gt_neighbors_xy.transpose((1, 0, 2)), offset_x, label='gt', c=gt_color)
                # plot_traj(ax, last_nof_plan_x[:, :2], offset_x, label='nofuture plan', c=plan_nof_color, plot_dot=False)
                plot_traj(ax, plan_gt_xy, offset_x, label='ego gt', c=ego_gt_color, plot_dot=True, linewidth=2.0)
                plot_traj(ax, last_gt_plan_x[:, :2], offset_x, label='gt plan', c=plan_gt_color, plot_dot=False)
                plot_traj(ax, last_nopred_plan_x[:, :2], offset_x, label='nopred plan', c=plan_nopred_color, plot_dot=False)
                plot_traj(ax, last_plan_x[:, :2], offset_x, label='mpc plan', c=mpc_plan_color, plot_dot=False)
                        
                # ax.scatter(ref_agent_x[[0], 0], ref_agent_x[[0], 1], label='Ego', c=ego_color)
                # ax.plot(ref_agent_x[:, 0], ref_agent_x[:, 1], label='Ego Motion Plan', c=ego_color)

                plt.suptitle(label, fontsize=10)

                legend_unique_labels(plt.gca())

                output['compare_futures'].append(fig)
                # plt.savefig(save_plot_paths[batch_i] + '-plan.png')
                # plt.show()

        if planner in ['fan', 'fan_mpc']:
            # Plot fan planner
            traj_xy = plan_iters_i['traj_xu'][..., :2]  # N, T+1, 6
            traj_costs = plan_iters_i['traj_cost']
            plan_i = traj_costs.argmin()
            fan_plan_xy = traj_xy[plan_i]
            label_goaldist_xy = traj_xy[plan_iters_i['label_goaldist']]
            label_hcost_xy = traj_xy[plan_iters_i['label_hcost']]
            plan_gt_xy = plan_iters_i['x_gt'][:, :2]                
            plan_gt_xy = np.concatenate([fan_plan_xy[:1, :2], plan_gt_xy], axis=0)  # append t0

            # Filter
            # if not plan_iters_i['converged']:
            #     continue
            plotted_inds.append(batch_i)

            # TODO mse and hcost are wrong for fan_mpc
            label = (
                f"{titles[batch_i]} \n" + 
                f"#{batch_i} n={len(gt_neighbors_xy)} conv={str(plan_iters_i['converged'])} " + 
                f"pred_ade={pred_ade_biased[batch_i]:.3f} {pred_ade_unbiased[batch_i]:.3f} plan_mse={plan_metrics['mse'][batch_i]:.3f} plan_cost={traj_costs[plan_i]:.3f} plan_hcost={plan_metrics['hcost'][batch_i]:.3f} \n" + 
                f"#candid={traj_xy.shape[0]} label_goaldist={plan_iters_i['label_goaldist']} label_hcost={plan_iters_i['label_hcost']} lowest_cost={plan_i} plan_loss={plan_iters_i['plan_loss']:.3f} \n" + 
                f"cost " + " ".join([f"{c:.2f}" for c in cost_components_batch[batch_i]]) + "\n" + 
                f"hcost " + " ".join([f"{c:.2f}" for c in hcost_components_batch[batch_i]])
                )
            print (label)

            if "fan_with_pred" in plot_styles:
                ref_agent_x = plan_gt_xy + offset_x[None, :2]
                fig, ax = plot_map(dataroot=None, map_name=None, nusc_map=nusc_maps[plan_data['map_name'][batch_i]],
                                        map_patch=np.array((ref_agent_x[:, 0].min() - plot_margin_m, 
                                                    ref_agent_x[:, 1].min() - plot_margin_m, 
                                                    ref_agent_x[:, 0].max() + plot_margin_m, 
                                                    ref_agent_x[:, 1].max() + plot_margin_m)))

                plot_lane(ax, lanes_xy, offset_x, c="pink")
                if lane_points_xy is not None:
                    plot_lane(ax, lane_points_xy, offset_x, c="black")

                plot_preds(ax, pred_mus[:, :, :2], offset_x, label='pred', c=pred_color, probs=pred_probs_batch[batch_i])
                plot_traj(ax, gt_pred_xy[:, :2], offset_x, label='pred gt', c=pred_gt_color, plot_dot=True)
                # In the case of prediction target offset, this will be different. 
                plot_traj(ax, gt_pred_target_xy[:, :2], offset_x, label='pred gt', c=pred_gt_color, plot_dot=False)

                plot_traj(ax, gt_neighbors_xy.transpose((1, 0, 2)), offset_x, label='gt', c=gt_color)

                plot_traj(ax, plan_gt_xy, offset_x, label='ego gt', c=ego_gt_color, plot_dot=True)

                # Plot candidate targets only
                plot_lane(ax, traj_xy.transpose((1, 0, 2)), offset_x, label='trajectory fan', c=plan_tree_color)
                # Plot candidate trajectories
                # plot_traj(ax, traj_xy.transpose((1, 0, 2)), offset_x, label='tree', c=plan_tree_color)
                # plot_traj(ax, gt_plan_x[:, :2], offset_x, label='gt plan', c=plan_color, plot_dot=False)
                plot_traj(ax, label_goaldist_xy, offset_x, label='label goaldist', c=ego_gt_color, plot_dot=False)
                plot_traj(ax, label_hcost_xy, offset_x, label='label hcost', c=ego_gthcost_color, plot_dot=False)
                plot_traj(ax, fan_plan_xy, offset_x, label='ego plan', c=plan_color, plot_dot=False)

                        
                        # ax.scatter(ref_agent_x[[0], 0], ref_agent_x[[0], 1], label='Ego', c=ego_color)
                        # ax.plot(ref_agent_x[:, 0], ref_agent_x[:, 1], label='Ego Motion Plan', c=ego_color)

                plt.suptitle(label, fontsize=10)

                legend_unique_labels(plt.gca(), loc='lower left')

                output['fan_with_pred'].append(fig)
                # plt.show()

        if "compare_fan_vs_mpc" in plot_styles:
            # Plot fan_mpc planner
            assert planner == 'fan_mpc'

            traj_xy = plan_iters_i['traj_xu'][..., :2]  # N, T+1, 6
            traj_costs = plan_iters_i['traj_cost']
            plan_i = traj_costs.argmin()
            fan_plan_xy = traj_xy[plan_i]
            label_goaldist_xy = traj_xy[plan_iters_i['label_goaldist']]
            label_hcost_xy = traj_xy[plan_iters_i['label_hcost']]
            plan_gt_xy = plan_iters_i['x_gt'][:, :2]
            plan_gt_xy = np.concatenate([fan_plan_xy[:1, :2], plan_gt_xy], axis=0)  # append t0
            fan_mse = np.square(subsample_traj(fan_plan_xy, ph, planh)[1:] - plan_gt_xy[1:, :2]).sum(axis=-1).mean()
            mpc_plan_cost = plan_iters['cost'][-1][batch_i].cpu().numpy() / plan_gt_xy.shape[0] # from sum over time to mean over time

            # Filter
            # if not plan_iters_i['converged']:
            #     continue
            plotted_inds.append(batch_i)

            label = (
                f"{titles[batch_i]} \n" + 
                f"#{batch_i} n={len(gt_neighbors_xy)} conv={str(plan_iters_i['fan_converged'])} {str(plan_iters_i['mpc_converged'])} " + 
                f"#candid={traj_xy.shape[0]} label_goaldist={plan_iters_i['label_goaldist']} label_hcost={plan_iters_i['label_hcost']} lowest_cost={plan_i} plan_loss={plan_iters_i['plan_loss']:.3f} \n" + 
                f"fan_mse={fan_mse:.3f} fan_mcost={traj_costs[plan_i]/plan_gt_xy.shape[0]:.3f} fan_hcost={plan_iters_i['traj_hcost'][plan_i]/plan_gt_xy.shape[0]:.3f} \n" + 
                f"mpc_mse={plan_metrics['mse'][batch_i]:.3f} mpc_mcost={mpc_plan_cost:.3f} mpc_hcost={plan_metrics['hcost'][batch_i]:.3f} \n" +
                f"fan cost " + " ".join([f"{c:.2f}" for c in plan_iters['fan_cost_components'][:, batch_i].mean(0).cpu().numpy()]) + "\n" + 
                f"mpc cost " + " ".join([f"{c:.2f}" for c in cost_components_batch[batch_i]])
                )
            print (label)

            dist = plot_data['y_dists'] 
            # TODO requires batch=1
            # original_batch_i = torch.arange(dist.mus.shape[1], device=dist.mus.device)[plan_batch_filter][batch_i]
            dist.mus = dist.mus.detach().clone()
            dist.mus[..., 0] += offset_x[0]
            dist.mus[..., 1] += offset_x[1]
            ml_k = np.argmax(pred_probs_batch[batch_i])
            pred_ml = pred_mus[:, ml_k]

            for rep_i in range(4):
                ref_agent_x = fan_plan_xy + offset_x[None, :2]
                fig, ax = plot_map(dataroot=None, map_name=None, nusc_map=nusc_maps[plan_data['map_name'][batch_i]],
                                        map_patch=np.array((ref_agent_x[:, 0].min() - plot_margin_m/2, 
                                                    ref_agent_x[:, 1].min() - plot_margin_m/2,
                                                    ref_agent_x[:, 0].max() + plot_margin_m/2,
                                                    ref_agent_x[:, 1].max() + plot_margin_m/2)),
                                        # figsize=(8,8),
                                        figsize=(24,24),
                                        )

                dist.log_pis = plot_data['y_dists'].log_pis.detach().clone()
                if rep_i == 0:
                    probs = pred_probs_batch[batch_i]
                    alphas = probs / probs.max() # *  0.6 + 0.4 
                    plot_preds(ax, pred_mus[:, :, :2], offset_x, label='predictions', c='orange', probs=pred_probs_batch[batch_i], alphas=alphas, linewidth=2.0)
                    
                    # visualize_distribution2(plt.gca(), dist, pi_threshold=0.05, color=pred_color, pi_alpha=0.1, topn=1)
                elif rep_i == 1:
                    probs = pred_probs_batch[batch_i]
                    alphas = probs / probs.max() *  0.8 + 0.2
                    plot_preds(ax, pred_mus[:, :, :2], offset_x, label='predictions', c='orange', probs=pred_probs_batch[batch_i], alphas=alphas, linewidth=2.0)
                                            # visualize_distribution2(plt.gca(), dist, pi_threshold=0.05, color=pred_color, pi_alpha=0.1, topn=3)
                elif rep_i == 2:
                    probs = pred_probs_batch[batch_i]
                    alphas = probs / probs.max() *  0.9 + 0.1
                    plot_preds(ax, pred_mus[:, :, :2], offset_x, label='predictions', c='orange', probs=pred_probs_batch[batch_i], alphas=alphas, linewidth=2.0)
                                            # visualize_distribution2(plt.gca(), dist, pi_threshold=0.05, color=pred_color, pi_alpha=0.1)
                else:
                    probs = pred_probs_batch[batch_i]
                    alphas = probs / probs.max() *  0.95 + 0.05
                    plot_preds(ax, pred_mus[:, :, :2], offset_x, label='predictions', c='orange', probs=pred_probs_batch[batch_i], alphas=alphas, linewidth=2.0)
                                            # visualize_distribution2(plt.gca(), dist, pi_threshold=0.05, color=pred_color, pi_alpha=0.1)

                    # visualize_distribution2(plt.gca(), dist, pi_threshold=0.05, color=pred_color, pi_alpha=0.1)

                # plot_preds(ax, pred_mus[:, :, :2], offset_x, label='predictions', c='orange', probs=pred_probs_batch[batch_i], linewidth=2.0)
                plot_traj(ax, gt_pred_xy[:, :2], offset_x, label='gt_future', c=gt_color, linewidth=2.5, plot_dot=True)
                plot_traj(ax, gt_neighbors_xy.transpose((1, 0, 2)), offset_x, label='gt_future', linewidth=2.5, c=gt_color)
                plot_traj(ax, plan_gt_xy, offset_x, label='gt_future', c=gt_color, linewidth=2.5, plot_dot=True)

                # plot_traj(ax, fan_plan_xy, offset_x, label='fan plan', c=plan_color, linewidth=2.0, plot_dot=False)
                plot_traj(ax, last_plan_x[:, :2], offset_x, label='ego_plan', c='red', linewidth=2.5, plot_dot=False)
                # TODO use plot_lane to add markers (at subsampled timesteps) to indicate velocity



                plot_traj(ax, pred_ml[:, :2], offset_x, label='dist_prediction', linewidth=2.5, c=pred_color, plot_dot=False)  # only to make it appear in legend
                plot_traj(ax, pred_ml[:, :2], offset_x, label='ml_prediction', linewidth=2.5, c='yellow', plot_dot=False)


                # Hide grid lines
                ax.grid(False)
                # Hide axes ticks
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_aspect('equal')
                
                if rep_i == 0:
                    handles, labels = plt.gca().get_legend_handles_labels()
                    labels, legend_ids = np.unique(labels, return_index=True)
                    # handles = [handles[i] for i in legend_ids]
                    oredered_handles = []
                    oredered_labels =  ['gt_future', 'ego_plan', 'ml_prediction', 'dist_prediction',  'drivable_area', 'lane',
                                'lane_divider', 'walkway', 'ped_crossing', 'stop_line', 'road_divider', 'road_segment',  'carpark_area',
                                ]
                    for lb in oredered_labels:
                        finds = np.where(labels==lb)[0]
                        if len(finds) < 1:
                            continue
                        i = finds[0]
                        oredered_handles.append(handles[legend_ids[i]])
                    plt.legend(oredered_handles, oredered_labels, loc='lower left', framealpha=1.)
                    output['compare_fan_vs_mpc_label'].append(fig)
                elif rep_i == 1:
                    output['compare_fan_vs_mpc'].append(fig)
                else:
                    output['compare_fan_vs_mpc'+str(rep_i)].append(fig)


        if "OLD_compare_fan_vs_mpc" in plot_styles:
            # Plot fan_mpc planner
            assert planner == 'fan_mpc'

            traj_xy = plan_iters_i['traj_xu'][..., :2]  # N, T+1, 6
            traj_costs = plan_iters_i['traj_cost']
            plan_i = traj_costs.argmin()
            fan_plan_xy = traj_xy[plan_i]
            label_goaldist_xy = traj_xy[plan_iters_i['label_goaldist']]
            label_hcost_xy = traj_xy[plan_iters_i['label_hcost']]
            plan_gt_xy = plan_iters_i['x_gt'][:, :2]
            plan_gt_xy = np.concatenate([fan_plan_xy[:1, :2], plan_gt_xy], axis=0)  # append t0
            fan_mse = np.square(subsample_traj(fan_plan_xy, ph, planh)[1:] - plan_gt_xy[1:, :2]).sum(axis=-1).mean()
            mpc_plan_cost = plan_iters['cost'][-1][batch_i].cpu().numpy() / plan_gt_xy.shape[0] # from sum over time to mean over time

            # Filter
            # if not plan_iters_i['converged']:
            #     continue
            plotted_inds.append(batch_i)

            label = (
                f"{titles[batch_i]} \n" + 
                f"#{batch_i} n={len(gt_neighbors_xy)} conv={str(plan_iters_i['fan_converged'])} {str(plan_iters_i['mpc_converged'])} " + 
                f"#candid={traj_xy.shape[0]} label_goaldist={plan_iters_i['label_goaldist']} label_hcost={plan_iters_i['label_hcost']} lowest_cost={plan_i} plan_loss={plan_iters_i['plan_loss']:.3f} \n" + 
                f"fan_mse={fan_mse:.3f} fan_mcost={traj_costs[plan_i]/plan_gt_xy.shape[0]:.3f} fan_hcost={plan_iters_i['traj_hcost'][plan_i]/plan_gt_xy.shape[0]:.3f} \n" + 
                f"mpc_mse={plan_metrics['mse'][batch_i]:.3f} mpc_mcost={mpc_plan_cost:.3f} mpc_hcost={plan_metrics['hcost'][batch_i]:.3f} \n" +
                f"fan cost " + " ".join([f"{c:.2f}" for c in plan_iters['fan_cost_components'][:, batch_i].mean(0).cpu().numpy()]) + "\n" + 
                f"mpc cost " + " ".join([f"{c:.2f}" for c in cost_components_batch[batch_i]])
                )
            print (label)

            ref_agent_x = fan_plan_xy + offset_x[None, :2]
            fig, ax = plot_map(dataroot=None, map_name=None, nusc_map=nusc_maps[plan_data['map_name'][batch_i]],
                                    map_patch=np.array((ref_agent_x[:, 0].min() - plot_margin_m/2, 
                                                ref_agent_x[:, 1].min() - plot_margin_m/2,
                                                ref_agent_x[:, 0].max() + plot_margin_m/2,
                                                ref_agent_x[:, 1].max() + plot_margin_m/2)))

            plot_lane(ax, lanes_xy, offset_x, c="pink")
            if lane_points_xy is not None:
                plot_lane(ax, lane_points_xy, offset_x, c="black")

            plot_preds(ax, pred_mus[:, :, :2], offset_x, label='pred', c=pred_color, probs=pred_probs_batch[batch_i])
            plot_traj(ax, gt_pred_xy[:, :2], offset_x, label='pred gt', c=pred_gt_color, plot_dot=True)
            # In the case of prediction target offset, this will be different. 
            plot_traj(ax, gt_pred_target_xy[:, :2], offset_x, label='pred gt', c=pred_gt_color, plot_dot=False)

            plot_traj(ax, gt_neighbors_xy.transpose((1, 0, 2)), offset_x, label='gt', c=gt_color)

            plot_traj(ax, plan_gt_xy, offset_x, label='ego gt', c=ego_gt_color, linewidth=2.0, plot_dot=True)

            plot_traj(ax, fan_plan_xy, offset_x, label='fan plan', c=plan_color, linewidth=2.0, plot_dot=False)
            plot_traj(ax, last_plan_x[:, :2], offset_x, label='mpc plan', c=mpc_plan_color, linewidth=1.5, plot_dot=False)
            # TODO use plot_lane to add markers (at subsampled timesteps) to indicate velocity

            plt.suptitle(label, fontsize=10)

            legend_unique_labels(plt.gca(), loc='lower left')

            output['compare_fan_vs_mpc'].append(fig)

    # Remove duplicates
    plotted_inds = list(OrderedDict.fromkeys(plotted_inds))
    return output, plotted_inds


def visualize_closed_loop(sim_hist, scenario_metrics, scene, nusc_maps, animate=True):
    """
    all_sim_hist[t][node_type] --> [N][state_dim]
    """
    plot_margin_m = 30
    ego_log_color = 'royalblue'
    ego_sim_color = 'blue'
    gt_color = 'black'
    pred_color = 'orange'
    pred_gt_color = 'yellow'
    plan_color = 'red'

    output = defaultdict(list)

    def apply_offset(xy, offset_x):
        if offset_x is not None and xy is not None:
            while offset_x.ndim < xy.ndim:
                offset_x = offset_x[None]
            xy = xy[..., :2] + offset_x[..., :2]
        return xy

    def plot_traj(ax, xy, offset_x, label=None, c=None, plot_dot=True, dot_last=False, linewidth=1.5, **kwargs):
        xy = apply_offset(xy, offset_x)
        if plot_dot:
            dot_ind = -1 if dot_last else 0
            ax_scatter = ax.scatter(xy[[dot_ind], ..., 0], xy[[dot_ind], ..., 1], c=c, s=80.0)
        else:
            ax_scatter = None
        ax_plots = ax.plot(xy[..., 0], xy[..., 1], label=label, c=c, linewidth=linewidth, **kwargs)
        return ax_plots, ax_scatter
    
    def plot_preds(ax, xy, offset_x, probs=None, label=None, c=None, linewidth=0.75, alphas=None, **kwargs):
        xy = apply_offset(xy, offset_x)
        if probs is None:
            ax_plots = ax.plot(xy[..., 0], xy[..., 1], label=label, c=c, linewidth=linewidth, **kwargs)
        else:
            # Normalize probs to 0.2...1
            if alphas is None:
                alphas = probs / probs.max() * 0.6 + 0.4
            # Unfortunately there is no support for multiple alpha values so we need to loop
            ax_plots = []
            for i in range(xy.shape[1]):
                ax_plots.extend(ax.plot(xy[:, i, 0], xy[:, i, 1], label=label, c=c, linewidth=linewidth, alpha=alphas[i], **kwargs))
        return ax_plots
        
    def plot_lane(ax, lanes, offset_x, label="lane", c='black', marker='x', s=4, **kwargs):
        lanes = apply_offset(lanes, offset_x)
        return ax.scatter(lanes[..., 0], lanes[..., 1], label=label, c=c, marker=marker, s=s, linewidths=1, **kwargs)

    offset_x = np.array([scene.x_min, scene.y_min, 0., 0.])
    nusc_map = nusc_maps[scene.map_name]

    # label = (
    #             f"{titles[batch_i]} \n" +
    #             f"#{batch_i} n={len(gt_neighbors_xy)} conv={str(plan_iters_i['converged'])} " + 
    #             f"pred_ade={pred_ade_biased[batch_i]:.3f} {pred_ade_unbiased[batch_i]:.3f} plan_mse={plan_metrics['mse'][batch_i]:.3f} plan_mcost={plan_cost_i:.3f} plan_hcost={plan_metrics['hcost'][batch_i]:.3f} \n" + 
    #             # f"nof_plan_hcost={nof_plan_metrics['hcost'][batch_i]:.3f} nopred_plan_hcost={nopred_plan_metrics['hcost'][batch_i]:.3f}  gtplan_hcost={gt_plan_metrics['hcost'][batch_i]:.3f} \n" + 
    #             f"nopred_plan_hcost={nopred_plan_metrics['hcost'][batch_i]:.3f}  gtplan_hcost={gt_plan_metrics['hcost'][batch_i]:.3f} \n" + 
    #             f"nopred_regret_now={nopred_plan_metrics['hcost'][batch_i]-gt_plan_metrics['hcost'][batch_i]:.4f} " + 
    #             f"nopred_regret_cache={plan_data['nopred_plan_hcost'][batch_i]-plan_data['gt_plan_hcost'][batch_i]:.4f}")
    # print (label)
    label = f"Closed-loop"


    def subsample_history(sim_hist, i, offset_x):
        plan_xu = np.concatenate([np.concatenate(sim_hist['plan_x'][:i+1], axis=0), np.concatenate(sim_hist['plan_u'][:i+1], axis=0)], axis=-1)  # T+1, b
        gt_ego = plan_xu[..., :2]
        log_ego = np.stack(sim_hist['logged_x'][:i+1], axis=0)[..., :2]

        plan_all_gt_neighbors = np.concatenate(sim_hist['plan_all_gt_neighbors_batch'][i:i+1], axis=1)  # N, 1 -- only last step, otherwise need to deal with nans and association
        goal_batch = sim_hist['logged_x'][-1][..., :2]
        lanes = np.concatenate(sim_hist['lanes'][i], axis=0)   # T+1,
        # TODO support plotting predictions. For now return empty prediction structure.
        empty_mus_batch = np.zeros((0, plan_all_gt_neighbors.shape[1], 1, 1, 2), dtype=np.float32)
        empty_logp_batch = np.zeros((0, 1, 1), dtype=np.float32)
        lane_points = None

        # Separate predicted agent and gt neighbors
        neighbor_invalid = np.isnan(plan_all_gt_neighbors).any(axis=2).any(axis=1)
        plan_all_gt_neighbors = plan_all_gt_neighbors[neighbor_invalid == False]
        gt_neighbors = plan_all_gt_neighbors[:-1]
        gt_pred = plan_all_gt_neighbors[-1:]

        return (
            None, apply_offset(gt_ego, offset_x), apply_offset(log_ego, offset_x),
            apply_offset(gt_neighbors, offset_x), apply_offset(gt_pred, offset_x), 
            apply_offset(empty_mus_batch, offset_x), apply_offset(empty_logp_batch, offset_x), apply_offset(goal_batch, offset_x), 
            apply_offset(lanes, offset_x), apply_offset(lane_points, offset_x))

    # Concatenate all planned trajectory into a dummy collection of reference points
    ref_agent_x = []
    for plan_x in sim_hist['plan_x']:
        ref_agent_x.append(plan_x[:, :4])
    ref_agent_x = np.concatenate(ref_agent_x, axis=0) + offset_x[None]

    def anim_background():
        fig, ax = plot_map(dataroot=None, map_name=None, nusc_map=nusc_map,
                                # map_name=env_helper.get_map_name_from_sample_token(), 
                                map_patch=(ref_agent_x[:, 0].min() - plot_margin_m, 
                                            ref_agent_x[:, 1].min() - plot_margin_m, 
                                            ref_agent_x[:, 0].max() + plot_margin_m, 
                                            ref_agent_x[:, 1].max() + plot_margin_m), figsize=(6, 6))                      
        plt.suptitle(label, fontsize=10)
        ax.set_aspect('equal')
        return fig, ax

    def plot_sim_state(fig, ax, plan_xu, gt_ego, log_ego, gt_neighbors, gt_pred,  mus, logp, goal, lanes, lane_points):
        ax_lane = plot_lane(ax, lanes, None, c="pink")
        ax_gt_agent_traj, ax_gt_agent_dots = plot_traj(ax, gt_neighbors.transpose((1, 0, 2)), None, dot_last=True, label='gt', c=gt_color)
        ax_gt_pred_traj, ax_gt_pred_dots = plot_traj(ax, gt_pred.transpose((1, 0, 2)), None, dot_last=True, label='gt pred', c=pred_gt_color)
        # plot_preds(ax, pred_mus[:, :, :2], offset_x, label='pred', c=pred_color, probs=pred_probs_batch[batch_i])
        ax_ego_traj, ax_ego_dots = plot_traj(ax, gt_ego, None, dot_last=True, label='ego sim', c=ego_sim_color)
        ax_ego_log_traj, ax_ego_log_dots = plot_traj(ax, log_ego, None, plot_dot=False, dot_last=True, label='ego sim', c=ego_log_color)
        ax_text = plt.text(0.05, 0.05, "Step 0", transform=ax.transAxes)
        return ax_lane, ax_gt_agent_traj, ax_gt_agent_dots, ax_gt_pred_traj, ax_gt_pred_dots, ax_ego_traj, ax_ego_dots, ax_ego_log_traj, ax_ego_log_dots, ax_text

    def animate_plan_iters(fig, ax, sim_hist):

        plan_xu, gt_ego, gt_neighbors, gt_pred,  mus, logp, goal, lanes, lane_points = subsample_history(sim_hist, 0, offset_x)            
        ax_lane, ax_gt_agent_traj, ax_gt_agent_dots, ax_gt_pred_traj, ax_gt_pred_dots, ax_ego_traj, ax_ego_dots, ax_ego_log_traj, ax_ego_log_dots, ax_text = plot_sim_state(fig, ax, plan_xu, gt_ego, log_ego, gt_neighbors, gt_pred,  mus, logp, goal, lanes, lane_points)
        def init():
            return ax_lane, ax_gt_agent_traj, ax_gt_agent_dots, ax_gt_pred_traj, ax_gt_pred_dots, ax_ego_traj, ax_ego_dots, ax_ego_log_traj, ax_ego_log_dots, ax_text
        def animate(i):
            i = min(i, len(sim_hist['plan_x'])-1)
            plan_xu, gt_ego, gt_neighbors, gt_pred,  mus, logp, goal, lanes, lane_points = subsample_history(sim_hist, i, offset_x)            

            ax_lane.set_offsets(lanes[-1])
            ax_gt_agent_traj, ax_gt_agent_dots = plot_traj(ax, gt_neighbors.transpose((1, 0, 2)), None, label='gt', c=gt_color)
            ax_gt_pred_traj, ax_gt_pred_dots = plot_traj(ax, gt_pred.transpose((1, 0, 2)), None, label='gt pred', c=gt_color)
            ax_ego_traj, ax_ego_dots = plot_traj(ax, gt_ego, None, label='ego', c=gt_color)                                
            # ax_gt_agent_traj.set_data(gt_neighbors.transpose((1, 0, 2))[..., 0], gt_neighbors.transpose(1, 0, 2)[..., 1])
            # ax_gt_agent_dots.set_offsets(gt_neighbors.transpose((1, 0, 2))[-1])
            # ax_gt_pred_traj.set_data(gt_pred.transpose((1, 0, 2))[..., 0], gt_neighbors.transpose(1, 0, 2)[..., 1])
            # ax_gt_pred_dots.set_offsets(gt_pred.transpose((1, 0, 2))[-1])
            # ax_ego_traj.set_data(gt_ego[..., 0], gt_ego[..., 1])
            # ax_ego_dots.set_offsets(gt_ego[-1])

            ax_text.set_text(f"Step {i}")
            return ax_lane, ax_gt_agent_traj, ax_gt_agent_dots, ax_gt_pred_traj, ax_gt_pred_dots, ax_ego_traj, ax_ego_dots, ax_ego_log_traj, ax_ego_log_dots, ax_text

        anim = FuncAnimation(fig, animate, init_func=init,
                                frames=len(sim_hist['plan_x'])+2, interval=60, blit=False)
        plt.show()
        plt.pause(1.0)
        print("anim done")
        return anim      


    
    for i in range(len(sim_hist['plan_x'])):
        fig, ax = anim_background()
        plan_xu, gt_ego,  log_ego, gt_neighbors, gt_pred,  mus, logp, goal, lanes, lane_points = subsample_history(sim_hist, i, offset_x)            
        plot_sim_state(fig, ax, plan_xu, gt_ego, log_ego, gt_neighbors, gt_pred,  mus, logp, goal, lanes, lane_points)
    plt.show()

    # Animate planning process
    if animate:

        # fig, ax = anim_background()
        # anim1 = animate_plan_iters(fig, ax, nopred_plan_iters, label='nopred plan', c=plan_nopred_color)
        # output['anim_iters_nopred'].append(anim1)

        # fig, ax = anim_background()
        # anim2 = animate_plan_iters(fig, ax, gt_plan_iters, label='gt plan', c=plan_gt_color)
        # output['anim_iters_gt'].append(anim2)

        fig, ax = anim_background()
        anim2 = animate_plan_iters(fig, ax, sim_hist)
        output['anim_closed_loop'].append(anim2)
        anim2.save('./cache/closed-loop' + '.gif',writer='imagemagick', fps=2) 

        # anim2.save(save_plot_paths[batch_i] + '-gt_plan.gif',writer='imagemagick', fps=2) 
        # plt.show()
        # plt.pause(1.0)
 
    return output
