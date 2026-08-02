from easydict import EasyDict
import yaml
import os

def load_config(config_path="config/config.yaml"):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return EasyDict(config)

def get_device(config=None):
    """
    Get training device.
    Priority: config.device setting -> auto-detect GPU -> CPU fallback.

    Args:
        config: Optional config object. If config.device is set to 'cuda' or
                'cpu' that value is used directly. 'auto' (default) lets
                PyTorch pick the best available device.

    Returns:
        torch.device: 'cuda' if GPU is available (or forced), else 'cpu'.
    """
    import torch

    device_setting = "auto"
    if config is not None and hasattr(config, "device"):
        device_setting = str(config.device).lower()

    if device_setting == "cpu":
        device = torch.device("cpu")
    elif device_setting == "cuda":
        if not torch.cuda.is_available():
            print("WARNING: device='cuda' requested but no GPU found. Falling back to CPU.")
            device = torch.device("cpu")
        else:
            device = torch.device("cuda")
    else:  # auto
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Log device info once
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        print(f"[Device] Using GPU: {gpu_name}")
    else:
        print("[Device] No GPU found. Using CPU.")

    return device