from ultralytics import YOLO
import argparse
import os

ROOT = os.path.abspath(".")


def resolve_path(path):
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def fem_config_path(config_path):
    path = resolve_path(config_path)
    base, ext = os.path.splitext(path)
    if base.lower().endswith('-fem'):
        return path
    fem_path = f"{base}-FEM{ext}"
    if not os.path.exists(fem_path):
        raise FileNotFoundError(f"FEM model config not found: {fem_path}")
    return fem_path


def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='prepare_data/competition25_all.yaml', help='dataset.yaml path')
    parser.add_argument('--config', type=str, default='ultralytics/cfg/models/mamba-yolo/Mamba-YOLO-T.yaml', help='model path(s)')
    parser.add_argument('--batch_size', type=int, default=512, help='batch size')
    parser.add_argument('--imgsz', '--img', '--img-size', type=int, default=640, help='inference size (pixels)')
    parser.add_argument('--task', default='train', help='train, val, test')
    parser.add_argument('--device', default='0,1,2,3,4,5,6,7', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--workers', type=int, default=128, help='max dataloader workers (per RANK in DDP mode)')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--optimizer', default='SGD', help='SGD, Adam, AdamW')
    parser.add_argument('--amp', action='store_true', help='open amp')
    parser.add_argument('--fem', action='store_true', help='use FEM-enhanced model config when available')
    parser.add_argument('--project', default='./output_dir/competition25', help='save to project/name')
    parser.add_argument('--name', default='mambayolo', help='save to project/name')
    parser.add_argument('--half', action='store_true', help='use FP16 half-precision inference')
    parser.add_argument('--dnn', action='store_true', help='use OpenCV DNN for ONNX inference')
    parser.add_argument('--conf', type=float, default=None, help='object confidence threshold for val/test')
    parser.add_argument('--iou', type=float, default=None, help='NMS IoU threshold for val/test')
    parser.add_argument('--ship_conf', type=float, default=None, help='ship confidence threshold for val/test')
    parser.add_argument('--ship_iou', type=float, default=None, help='ship NMS IoU threshold for val/test')
    parser.add_argument('--aircraft_conf', type=float, default=None, help='aircraft confidence threshold for val/test')
    parser.add_argument('--aircraft_iou', type=float, default=None, help='aircraft NMS IoU threshold for val/test')
    parser.add_argument('--vehicle_conf', type=float, default=None, help='vehicle confidence threshold for val/test')
    parser.add_argument('--vehicle_iou', type=float, default=None, help='vehicle NMS IoU threshold for val/test')
    parser.add_argument('--max_det', type=int, default=None, help='maximum detections per image for val/test')
    opt = parser.parse_args()
    return opt


if __name__ == '__main__':
    opt = parse_opt()
    task = opt.task
    args = {
        "data": resolve_path(opt.data),
        "epochs": opt.epochs,
        "workers": opt.workers,
        "batch": opt.batch_size,
        "imgsz": opt.imgsz,
        "optimizer": opt.optimizer,
        "device": opt.device,
        "amp": opt.amp,
        "project": resolve_path(opt.project),
        "name": opt.name,
        "half": opt.half,
        "dnn": opt.dnn,
    }
    for key, value in {
        "conf": opt.conf,
        "iou": opt.iou,
        "ship_conf": opt.ship_conf,
        "ship_iou": opt.ship_iou,
        "aircraft_conf": opt.aircraft_conf,
        "aircraft_iou": opt.aircraft_iou,
        "vehicle_conf": opt.vehicle_conf,
        "vehicle_iou": opt.vehicle_iou,
        "max_det": opt.max_det,
    }.items():
        if value is not None:
            args[key] = value

    model_conf = fem_config_path(opt.config) if opt.fem else resolve_path(opt.config)

    if task == "train":
        YOLO(model_conf).train(**args)
    elif task == "val":
        YOLO(model_conf).val(**args, split="val")
    elif task == "test":
        YOLO(model_conf).val(**args, split="test")
    else:
        raise ValueError(f"Unsupported task '{task}'. Expected one of: train, val, test")
