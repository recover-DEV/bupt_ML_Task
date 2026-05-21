from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_point_cloud(file_path: Path) -> np.ndarray:
	"""Load a point cloud file and return XYZ coordinates."""
	data = np.loadtxt(file_path, delimiter=",", dtype=np.float32)
	if data.ndim == 1:
		data = data.reshape(1, -1)

	if data.shape[1] < 3:
		raise ValueError(f"Expected at least 3 columns, got {data.shape[1]} in {file_path}")

	return data[:, :3]


def set_axes_equal(ax: plt.Axes, xyz: np.ndarray) -> None:
	"""Set equal scaling for a 3D axis."""
	mins = xyz.min(axis=0)
	maxs = xyz.max(axis=0)
	centers = (mins + maxs) / 2.0
	ranges = maxs - mins
	max_range = float(np.max(ranges))
	half_range = max_range / 2.0

	ax.set_xlim(centers[0] - half_range, centers[0] + half_range)
	ax.set_ylim(centers[1] - half_range, centers[1] + half_range)
	ax.set_zlim(centers[2] - half_range, centers[2] + half_range)

	try:
		ax.set_box_aspect((1, 1, 1))
	except AttributeError:
		pass


def visualize_point_cloud(file_path: Path, point_size: float = 8.0, step: int = 1) -> None:
	data = load_point_cloud(file_path)
	points = data

	if step > 1:
		points = points[::step]

	fig = plt.figure(figsize=(10, 8))
	ax = fig.add_subplot(111, projection="3d")

	ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=point_size, c=points[:, 2], cmap="viridis", depthshade=True)

	ax.set_title(f"Point Cloud Viewer - {file_path.name}")
	ax.set_xlabel("X")
	ax.set_ylabel("Y")
	ax.set_zlabel("Z")

	set_axes_equal(ax, points)
	plt.tight_layout()
	plt.show()


def build_arg_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="View point cloud files with XYZ coordinates.")
	parser.add_argument("file", nargs="?", default=None, help="Path to a point cloud txt file")
	parser.add_argument("--point-size", type=float, default=8.0, help="Size of point markers")
	parser.add_argument("--step", type=int, default=1, help="Plot every N-th point to reduce clutter")
	return parser


def main() -> None:
	parser = build_arg_parser()
	args = parser.parse_args()

	if args.file is None:
		default_file = Path(__file__).resolve().parent / "modelnet40_train_data" / "modelnet40_normal_resampled" / "airplane" / "airplane_0002.txt"
		file_path = default_file
	else:
		file_path = Path(args.file)

	if not file_path.exists():
		raise FileNotFoundError(f"File not found: {file_path}")

	visualize_point_cloud(
		file_path=file_path,
		point_size=args.point_size,
		step=max(1, args.step),
	)


if __name__ == "__main__":
	main()
