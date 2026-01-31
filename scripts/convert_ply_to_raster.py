#!/usr/bin/env python3
"""
Convert PLY segmentation maps to rasterized images for DiffStack.

Takes a PLY file with 3D point cloud and segmentation labels, projects it to 2D,
and creates multi-channel raster maps suitable for the DiffStack map encoder.
"""

import numpy as np
import argparse
from pathlib import Path
try:
    from plyfile import PlyData
except ImportError:
    print("Install plyfile: pip install plyfile")
    exit(1)

from PIL import Image
import json


def load_ply(ply_path):
    """Load PLY file and extract points with segmentation labels."""
    ply_data = PlyData.read(ply_path)
    vertices = ply_data['vertex']
    
    print(f"Available fields: {vertices.data.dtype.names}")
    
    # Extract coordinates
    x = np.array(vertices['x'])
    y = np.array(vertices['y'])
    z = np.array(vertices['z']) if 'z' in vertices else np.zeros_like(x)
    
    # Extract RGB colors for segmentation
    has_rgb = all(field in vertices.data.dtype.names for field in ['red', 'green', 'blue'])
    
    if has_rgb:
        r = np.array(vertices['red'])
        g = np.array(vertices['green'])
        b = np.array(vertices['blue'])
        print(f"Found RGB segmentation data")
        
        # Map RGB colors to label IDs according to IMPTC specification
        rgb_to_label = {
            (128, 64, 128): 0,    # road
            (244, 35, 232): 1,    # sidewalk
            (81, 0, 81): 2,       # ground
            (150, 100, 100): 3,   # curb
            (157, 234, 50): 4,    # road line
            (229, 165, 10): 5,    # crosswalk
            (98, 160, 234): 6,    # bikelane
            (128, 128, 128): 7,   # unknown
        }
        
        # Convert RGB to labels
        seg_label = np.full(len(x), 7, dtype=int)  # Default to unknown
        for rgb_tuple, label_id in rgb_to_label.items():
            mask = (r == rgb_tuple[0]) & (g == rgb_tuple[1]) & (b == rgb_tuple[2])
            seg_label[mask] = label_id
        
        unique_labels = np.unique(seg_label)
        print(f"Mapped RGB to labels. Found labels: {unique_labels}")
    else:
        # Try to find direct label field
        seg_label = None
        for field_name in ['label', 'class', 'semantic', 'segmentation', 'scalar']:
            if field_name in vertices.data.dtype.names:
                seg_label = np.array(vertices[field_name])
                print(f"Found segmentation field: {field_name}")
                break
        
        if seg_label is None:
            print("Warning: No segmentation labels found. Using all zeros.")
            seg_label = np.zeros_like(x, dtype=int)
    
    return x, y, z, seg_label


def rasterize_segmentation(x, y, seg_labels, resolution=0.1, map_channels=3):
    """
    Convert point cloud to multi-channel raster map.
    
    Args:
        x, y: Point coordinates (meters)
        seg_labels: Segmentation class per point
        resolution: Meters per pixel
        map_channels: Number of output channels (e.g., 3 for drivable/lane/walkway)
    
    Returns:
        raster: [H, W, C] numpy array
        bounds: (x_min, x_max, y_min, y_max) in meters
    """
    # Determine bounds
    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()
    
    # Create grid
    grid_width = int((x_max - x_min) / resolution) + 1
    grid_height = int((y_max - y_min) / resolution) + 1
    
    # Initialize multi-channel raster
    raster = np.zeros((grid_height, grid_width, map_channels), dtype=np.float32)
    
    # Map segmentation labels to channels
    # Based on IMPTC ground plane specification:
    # 0: road, 1: sidewalk, 2: ground, 3: curb, 4: road line, 5: crosswalk, 6: bikelane, 7: unknown
    label_to_channel = {
        0: 0,             # road -> drivable area (channel 0)
        6: 0,             # bikelane -> also drivable area (channel 0)
        4: 1,             # road line -> lane markings (channel 1)
        5: 1,             # crosswalk -> lane markings (channel 1)
        1: 2,             # sidewalk -> walkway (channel 2)
        2: None,          # ground -> ignore
        3: None,          # curb -> ignore
        7: None,          # unknown -> ignore
    }
    
    # Rasterize points
    for px, py, label in zip(x, y, seg_labels):
        # Convert to grid indices
        i = int((py - y_min) / resolution)
        j = int((px - x_min) / resolution)
        
        # Bounds check
        if 0 <= i < grid_height and 0 <= j < grid_width:
            channel = label_to_channel.get(int(label))
            if channel is not None and channel < map_channels:
                raster[i, j, channel] = 1.0
    
    return raster, (x_min, x_max, y_min, y_max)


def save_raster_map(raster, output_path, bounds=None):
    """Save raster as PNG images (one per channel) and metadata."""
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save each channel as separate image
    for c in range(raster.shape[2]):
        channel_img = (raster[:, :, c] * 255).astype(np.uint8)
        img = Image.fromarray(channel_img, mode='L')
        img.save(output_path / f"channel_{c}.png")
        print(f"Saved channel {c} to {output_path / f'channel_{c}.png'}")
    
    # Save combined RGB visualization (if 3 channels)
    if raster.shape[2] == 3:
        rgb_img = (raster * 255).astype(np.uint8)
        img = Image.fromarray(rgb_img)
        img.save(output_path / "combined_rgb.png")
        print(f"Saved RGB visualization to {output_path / 'combined_rgb.png'}")
    
    # Save metadata
    metadata = {
        "shape": list(raster.shape),
        "bounds": [float(b) for b in bounds] if bounds else None,
        "channels": {
            0: "drivable_area (road + bikelane)",
            1: "lane_markings (road lines + crosswalk)",
            2: "walkway (sidewalk)"
        },
        "imptc_label_mapping": {
            0: "road",
            1: "sidewalk", 
            2: "ground",
            3: "curb",
            4: "road line",
            5: "crosswalk",
            6: "bikelane",
            7: "unknown"
        }
    }
    with open(output_path / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata to {output_path / 'metadata.json'}")


def main():
    parser = argparse.ArgumentParser(description="Convert PLY segmentation to raster maps")
    parser.add_argument("ply_file", help="Input PLY file with segmentation")
    parser.add_argument("--output", "-o", default="./map_rasters", help="Output directory")
    parser.add_argument("--resolution", "-r", type=float, default=0.1, 
                       help="Meters per pixel (default: 0.1)")
    parser.add_argument("--channels", "-c", type=int, default=3,
                       help="Number of output channels (default: 3)")
    
    args = parser.parse_args()
    
    print(f"Loading PLY: {args.ply_file}")
    x, y, z, seg_labels = load_ply(args.ply_file)
    print(f"Loaded {len(x)} points")
    print(f"Unique labels: {np.unique(seg_labels)}")
    
    print(f"Rasterizing at {args.resolution}m resolution...")
    raster, bounds = rasterize_segmentation(x, y, seg_labels, args.resolution, args.channels)
    print(f"Created raster: {raster.shape}")
    print(f"Bounds: x=[{bounds[0]:.2f}, {bounds[1]:.2f}], y=[{bounds[2]:.2f}, {bounds[3]:.2f}]")
    
    print(f"Saving to {args.output}")
    save_raster_map(raster, args.output, bounds)
    print("Done!")


if __name__ == "__main__":
    main()
