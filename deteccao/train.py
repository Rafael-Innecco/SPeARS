import os
import argparse
import yaml
from ultralytics import YOLO

# needed for RX6600 training
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=None, help="path to training config file")
    args = ap.parse_args()
    cfg_path = args.cfg
 
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)   

    arch = cfg.pop('model')
    cfg.setdefault('name', os.path.splitext(os.path.basename(cfg_path))[0])
    cfg['project'] = os.path.abspath('runs')

    model = YOLO(arch)
    model.train(**cfg)


if __name__ == "__main__":
    main()
