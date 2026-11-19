"""DriveWild3R: feed-forward 3D Gaussian Splatting for multi-traversal driving scenes."""
from .io import Views, load_image_set, load_views
from .pipeline import DriveWild3R, Scene

__version__ = "0.1.0"
__all__ = ["DriveWild3R", "Scene", "Views", "load_views", "load_image_set"]
