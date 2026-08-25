# Ultralytics YOLO 🚀, AGPL-3.0 license

import json
import os
from pathlib import Path

import numpy as np
import torch

from ultralytics.data import build_dataloader, build_yolo_dataset, converter
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils import LOGGER, ops
from ultralytics.utils.checks import check_requirements
from ultralytics.utils.metrics import ConfusionMatrix, DetMetrics, box_iou
from ultralytics.utils.plotting import output_to_target, plot_images


RACE_GROUPS = {
    "ship": range(0, 4),
    "aircraft": range(4, 24),
    "vehicle": range(24, 25),
}
RACE_VEHICLE_CLASS = 24
RACE_VEHICLE_IOU = 0.35
RACE_DEFAULT_IOU = 0.50


def init_race_stats(nc):
    """Create accumulators for competition Recall/FDR metrics."""
    return {
        "tp": np.zeros(nc, dtype=np.int64),
        "fp": np.zeros(nc, dtype=np.int64),
        "fn": np.zeros(nc, dtype=np.int64),
        "gt": np.zeros(nc, dtype=np.int64),
        "fp_wrong_class": np.zeros(nc, dtype=np.int64),
        "fp_duplicate": np.zeros(nc, dtype=np.int64),
        "fp_background_or_iou": np.zeros(nc, dtype=np.int64),
        "confusion": np.zeros((nc, nc), dtype=np.int64),
    }


def race_summary(tp, fp, fn):
    gt = tp + fn
    recall = tp / gt if gt else 0.0
    fdr = fp / (tp + fp) if tp + fp else 0.0
    return gt, recall, fdr


def add_race_stats(total, update):
    """Accumulate per-image competition statistics in-place."""
    for k, v in update.items():
        total[k] += v


def race_match_stats(
    detections,
    labels,
    nc,
    vehicle_cls=RACE_VEHICLE_CLASS,
    vehicle_iou=RACE_VEHICLE_IOU,
    default_iou=RACE_DEFAULT_IOU,
):
    """Count competition TP/FP/FN with confidence-ordered, class-exact, one-to-one matching.

    Detections are [x1, y1, x2, y2, conf, class]; labels are [class, x1, y1, x2, y2].
    Class 24 (FSC vehicle) uses IoU 0.35; ship and aircraft classes use IoU 0.50.
    """
    stats = init_race_stats(nc)
    nl, nd = labels.shape[0], detections.shape[0]

    for cls in labels[:, 0].int().tolist() if nl else []:
        stats["gt"][cls] += 1

    if nl == 0:
        for cls in detections[:, 5].int().tolist() if nd else []:
            stats["fp"][cls] += 1
            stats["fp_background_or_iou"][cls] += 1
        return stats
    if nd == 0:
        for cls in labels[:, 0].int().tolist():
            stats["fn"][cls] += 1
        return stats

    order = detections[:, 4].argsort(descending=True)
    ious = box_iou(labels[:, 1:], detections[:, :4])
    matched = torch.zeros(nl, dtype=torch.bool, device=labels.device)
    thresholds = torch.where(
        labels[:, 0] == vehicle_cls,
        torch.tensor(vehicle_iou, device=labels.device),
        torch.tensor(default_iou, device=labels.device),
    )

    for di in order.tolist():
        det_cls = int(detections[di, 5].item())
        same_cls = labels[:, 0] == det_cls
        candidates = torch.where(same_cls & ~matched & (ious[:, di] >= thresholds))[0]
        if candidates.numel():
            best = candidates[ious[candidates, di].argmax()]
            matched[best] = True
            stats["tp"][det_cls] += 1
            continue

        stats["fp"][det_cls] += 1
        wrong_cls = torch.where((labels[:, 0] != det_cls) & ~matched & (ious[:, di] >= thresholds))[0]
        if wrong_cls.numel():
            best = wrong_cls[ious[wrong_cls, di].argmax()]
            true_cls = int(labels[best, 0].item())
            stats["fp_wrong_class"][det_cls] += 1
            stats["confusion"][true_cls, det_cls] += 1
        elif torch.any(same_cls & matched & (ious[:, di] >= thresholds)):
            stats["fp_duplicate"][det_cls] += 1
        else:
            stats["fp_background_or_iou"][det_cls] += 1

    for cls in labels[~matched, 0].int().tolist():
        stats["fn"][cls] += 1
    return stats


class DetectionValidator(BaseValidator):
    """
    A class extending the BaseValidator class for validation based on a detection model.

    Example:
        ```python
        from ultralytics.models.yolo.detect import DetectionValidator

        args = dict(model='yolov8n.pt', data='coco8.yaml')
        validator = DetectionValidator(args=args)
        validator()
        ```
    """

    def __init__(self, dataloader=None, save_dir=None, pbar=None, args=None, _callbacks=None):
        """Initialize detection model with necessary variables and settings."""
        super().__init__(dataloader, save_dir, pbar, args, _callbacks)
        self.nt_per_class = None
        self.nt_per_image = None
        self.is_coco = False
        self.is_lvis = False
        self.class_map = None
        self.args.task = "detect"
        self.metrics = DetMetrics(save_dir=self.save_dir, on_plot=self.on_plot)
        self.iouv = torch.linspace(0.5, 0.95, 10)  # IoU vector for mAP@0.5:0.95
        self.niou = self.iouv.numel()
        self.lb = []  # for autolabelling

    def preprocess(self, batch):
        """Preprocesses batch of images for YOLO training."""
        batch["img"] = batch["img"].to(self.device, non_blocking=True)
        batch["img"] = (batch["img"].half() if self.args.half else batch["img"].float()) / 255
        for k in ["batch_idx", "cls", "bboxes"]:
            batch[k] = batch[k].to(self.device)

        if self.args.save_hybrid:
            height, width = batch["img"].shape[2:]
            nb = len(batch["img"])
            bboxes = batch["bboxes"] * torch.tensor((width, height, width, height), device=self.device)
            self.lb = (
                [
                    torch.cat([batch["cls"][batch["batch_idx"] == i], bboxes[batch["batch_idx"] == i]], dim=-1)
                    for i in range(nb)
                ]
                if self.args.save_hybrid
                else []
            )  # for autolabelling

        return batch

    def init_metrics(self, model):
        """Initialize evaluation metrics for YOLO."""
        val = self.data.get(self.args.split, "")  # validation path
        self.is_coco = isinstance(val, str) and "coco" in val and val.endswith(f"{os.sep}val2017.txt")  # is COCO
        self.is_lvis = isinstance(val, str) and "lvis" in val and not self.is_coco  # is LVIS
        self.class_map = converter.coco80_to_coco91_class() if self.is_coco else list(range(len(model.names)))
        self.args.save_json |= (self.is_coco or self.is_lvis) and not self.training  # run on final val if training COCO
        self.names = model.names
        self.nc = len(model.names)
        self.metrics.names = self.names
        self.metrics.plot = self.args.plots
        self.confusion_matrix = ConfusionMatrix(nc=self.nc, conf=self.args.conf)
        self.seen = 0
        self.jdict = []
        self.stats = dict(tp=[], conf=[], pred_cls=[], target_cls=[], target_img=[])
        self.race_stats = init_race_stats(self.nc)

    def get_desc(self):
        """Return a formatted string summarizing class metrics of YOLO model."""
        return ("%22s" + "%11s" * 6) % ("Class", "Images", "Instances", "Box(P", "R", "mAP50", "mAP50-95)")

    def postprocess(self, preds):
        """Apply Non-maximum suppression to prediction outputs."""
        kwargs = {}
        group_thresholds = {
            "ship": (self.args.ship_conf, self.args.ship_iou),
            "aircraft": (self.args.aircraft_conf, self.args.aircraft_iou),
            "vehicle": (self.args.vehicle_conf, self.args.vehicle_iou),
        }
        if any(v is not None for pair in group_thresholds.values() for v in pair) and not self.args.single_cls:
            class_conf = torch.full((self.nc,), self.args.conf, device=self.device)
            class_iou = torch.full((self.nc,), self.args.iou, device=self.device)
            for group, (conf_thres, iou_thres) in group_thresholds.items():
                cls_ids = [c for c in RACE_GROUPS[group] if c < self.nc]
                if conf_thres is not None and cls_ids:
                    class_conf[cls_ids] = conf_thres
                if iou_thres is not None and cls_ids:
                    class_iou[cls_ids] = iou_thres
            kwargs = {
                "conf_thres": float(class_conf.min().item()),
                "class_conf_thres": class_conf,
                "class_iou_thres": class_iou,
            }
        return ops.non_max_suppression(
            preds,
            kwargs.pop("conf_thres", self.args.conf),
            self.args.iou,
            labels=self.lb,
            multi_label=True,
            agnostic=self.args.single_cls,
            max_det=self.args.max_det,
            **kwargs,
        )

    def _prepare_batch(self, si, batch):
        """Prepares a batch of images and annotations for validation."""
        idx = batch["batch_idx"] == si
        cls = batch["cls"][idx].squeeze(-1)
        bbox = batch["bboxes"][idx]
        ori_shape = batch["ori_shape"][si]
        imgsz = batch["img"].shape[2:]
        ratio_pad = batch["ratio_pad"][si]
        if len(cls):
            bbox = ops.xywh2xyxy(bbox) * torch.tensor(imgsz, device=self.device)[[1, 0, 1, 0]]  # target boxes
            ops.scale_boxes(imgsz, bbox, ori_shape, ratio_pad=ratio_pad)  # native-space labels
        return {"cls": cls, "bbox": bbox, "ori_shape": ori_shape, "imgsz": imgsz, "ratio_pad": ratio_pad}

    def _prepare_pred(self, pred, pbatch):
        """Prepares a batch of images and annotations for validation."""
        predn = pred.clone()
        ops.scale_boxes(
            pbatch["imgsz"], predn[:, :4], pbatch["ori_shape"], ratio_pad=pbatch["ratio_pad"]
        )  # native-space pred
        return predn

    def update_metrics(self, preds, batch):
        """Metrics."""
        for si, pred in enumerate(preds):
            self.seen += 1
            npr = len(pred)
            stat = dict(
                conf=torch.zeros(0, device=self.device),
                pred_cls=torch.zeros(0, device=self.device),
                tp=torch.zeros(npr, self.niou, dtype=torch.bool, device=self.device),
            )
            pbatch = self._prepare_batch(si, batch)
            cls, bbox = pbatch.pop("cls"), pbatch.pop("bbox")
            nl = len(cls)
            labelsn = torch.cat((cls.view(-1, 1), bbox), 1) if nl else torch.zeros((0, 5), device=self.device)
            stat["target_cls"] = cls
            stat["target_img"] = cls.unique()
            if npr == 0:
                if not self.training and self.args.split in {"val", "test"}:
                    add_race_stats(self.race_stats, race_match_stats(pred, labelsn, self.nc))
                if nl:
                    for k in self.stats.keys():
                        self.stats[k].append(stat[k])
                    if self.args.plots:
                        self.confusion_matrix.process_batch(detections=None, gt_bboxes=bbox, gt_cls=cls)
                continue

            # Predictions
            if self.args.single_cls:
                pred[:, 5] = 0
            predn = self._prepare_pred(pred, pbatch)
            stat["conf"] = predn[:, 4]
            stat["pred_cls"] = predn[:, 5]

            # Evaluate
            if not self.training and self.args.split in {"val", "test"}:
                add_race_stats(self.race_stats, race_match_stats(predn, labelsn, self.nc))
            if nl:
                stat["tp"] = self._process_batch(predn, bbox, cls)
                if self.args.plots:
                    self.confusion_matrix.process_batch(predn, bbox, cls)
            for k in self.stats.keys():
                self.stats[k].append(stat[k])

            # Save
            if self.args.save_json:
                self.pred_to_json(predn, batch["im_file"][si])
            if self.args.save_txt:
                file = self.save_dir / "labels" / f'{Path(batch["im_file"][si]).stem}.txt'
                self.save_one_txt(predn, self.args.save_conf, pbatch["ori_shape"], file)

    def finalize_metrics(self, *args, **kwargs):
        """Set final values for metrics speed and confusion matrix."""
        self.metrics.speed = self.speed
        self.metrics.confusion_matrix = self.confusion_matrix

    def get_stats(self):
        """Returns metrics statistics and results dictionary."""
        stats = {k: torch.cat(v, 0).cpu().numpy() for k, v in self.stats.items()}  # to numpy
        self.nt_per_class = np.bincount(stats["target_cls"].astype(int), minlength=self.nc)
        self.nt_per_image = np.bincount(stats["target_img"].astype(int), minlength=self.nc)
        stats.pop("target_img", None)
        if len(stats) and stats["tp"].any():
            self.metrics.process(**stats)
        return self.metrics.results_dict

    def print_results(self):
        """Prints training/validation set metrics per class."""
        pf = "%22s" + "%11i" * 2 + "%11.3g" * len(self.metrics.keys)  # print format
        LOGGER.info(pf % ("all", self.seen, self.nt_per_class.sum(), *self.metrics.mean_results()))
        if self.nt_per_class.sum() == 0:
            LOGGER.warning(f"WARNING ⚠️ no labels found in {self.args.task} set, can not compute metrics without labels")

        if not self.training and self.args.split in {"val", "test"}:
            self.print_race_results()

        # Print extended results per class
        if self.args.verbose and self.nc > 1 and len(self.metrics.ap_class_index):
            box = self.metrics.box
            pf_ext = "%22s" + "%11.3g" * 7
            LOGGER.info(
                ("%22s" + "%11s" * 7)
                % ("Class", "P", "R", "f1", "mAP@0.5", "mAP@0.75", "mAP@.90", "mAP@.5:.95")
            )
            LOGGER.info(
                pf_ext
                % (
                    "all",
                    box.mp,
                    box.mr,
                    box.f1.mean(),
                    box.map50,
                    box.map75,
                    box.all_ap[:, 8].mean(),
                    box.map,
                )
            )
            for i, c in enumerate(self.metrics.ap_class_index):
                LOGGER.info(
                    pf_ext
                    % (
                        self.names[c],
                        box.p[i],
                        box.r[i],
                        box.f1[i],
                        box.all_ap[i, 0],
                        box.all_ap[i, 5],
                        box.all_ap[i, 8],
                        box.all_ap[i].mean(),
                    )
                )

        if self.args.plots:
            for normalize in True, False:
                self.confusion_matrix.plot(
                    save_dir=self.save_dir, names=self.names.values(), normalize=normalize, on_plot=self.on_plot
                )


    def print_race_results(self):
        """Print and save competition Recall/FDR metrics."""
        stats = self.race_stats
        race_tp, race_fp, race_fn = (int(stats[k].sum()) for k in ("tp", "fp", "fn"))
        race_gt, race_recall, race_fdr = race_summary(race_tp, race_fp, race_fn)
        infer_ms = float(self.speed.get("inference", 0.0))
        post_ms = float(self.speed.get("postprocess", 0.0))
        competition_ms = infer_ms + post_ms
        race_metrics = {
            "tp": race_tp,
            "fp": race_fp,
            "fn": race_fn,
            "gt": int(race_gt),
            "recall": race_recall,
            "fdr": race_fdr,
            "inference_ms_per_image": infer_ms,
            "postprocess_ms_per_image": post_ms,
            "competition_inference_ms_per_image": competition_ms,
            "vehicle_iou": RACE_VEHICLE_IOU,
            "default_iou": RACE_DEFAULT_IOU,
            "vehicle_class": RACE_VEHICLE_CLASS,
        }
        LOGGER.info(
            f"Race metrics: Recall={race_recall:.6f}, FDR={race_fdr:.6f}, "
            f"TP={race_tp}, FP={race_fp}, FN={race_fn}, GT={race_gt}, "
            f"Forward={infer_ms:.3f}ms/img, Decode/NMS={post_ms:.3f}ms/img, "
            f"Competition inference={competition_ms:.3f}ms/img"
        )

        group_rows = []
        LOGGER.info("Race metrics by group:")
        LOGGER.info(("%12s" + "%10s" * 7) % ("Group", "TP", "FP", "FN", "GT", "Recall", "FDR", "Pred"))
        for group, cls_ids in RACE_GROUPS.items():
            cls_ids = [c for c in cls_ids if c < self.nc]
            tp_g = int(stats["tp"][cls_ids].sum()) if cls_ids else 0
            fp_g = int(stats["fp"][cls_ids].sum()) if cls_ids else 0
            fn_g = int(stats["fn"][cls_ids].sum()) if cls_ids else 0
            gt_g, recall_g, fdr_g = race_summary(tp_g, fp_g, fn_g)
            pred_g = tp_g + fp_g
            row = (group, tp_g, fp_g, fn_g, int(gt_g), recall_g, fdr_g, pred_g)
            group_rows.append(row)
            LOGGER.info(("%12s" + "%10i" * 4 + "%10.4f" * 2 + "%10i") % row)

        class_rows = []
        LOGGER.info("Race metrics by class:")
        LOGGER.info(
            ("%4s %20s" + "%8s" * 10)
            % ("ID", "Class", "TP", "FP", "FN", "GT", "Recall", "FDR", "Wrong", "Dup", "Bg/IoU", "Pred")
        )
        for c in range(self.nc):
            tp_c, fp_c, fn_c = (int(stats[k][c]) for k in ("tp", "fp", "fn"))
            gt_c, recall_c, fdr_c = race_summary(tp_c, fp_c, fn_c)
            wrong_c = int(stats["fp_wrong_class"][c])
            dup_c = int(stats["fp_duplicate"][c])
            bg_iou_c = int(stats["fp_background_or_iou"][c])
            pred_c = tp_c + fp_c
            class_name = self.names.get(c, str(c)) if isinstance(self.names, dict) else self.names[c]
            row = (c, class_name, tp_c, fp_c, fn_c, int(gt_c), recall_c, fdr_c, wrong_c, dup_c, bg_iou_c, pred_c)
            class_rows.append(row)
            LOGGER.info(("%4i %20s" + "%8i" * 4 + "%8.4f" * 2 + "%8i" * 4) % row)

        with open(self.save_dir / "race_metrics.json", "w", encoding="utf-8") as f:
            json.dump(race_metrics, f, indent=2)
        with open(self.save_dir / "race_metrics.csv", "w", encoding="utf-8") as f:
            f.write(
                "tp,fp,fn,gt,recall,fdr,inference_ms_per_image,postprocess_ms_per_image,"
                "competition_inference_ms_per_image,vehicle_iou,default_iou,vehicle_class\n"
            )
            f.write(
                f"{race_tp},{race_fp},{race_fn},{race_gt},{race_recall:.10f},{race_fdr:.10f},"
                f"{infer_ms:.10f},{post_ms:.10f},{competition_ms:.10f},"
                f"{RACE_VEHICLE_IOU},{RACE_DEFAULT_IOU},{RACE_VEHICLE_CLASS}\n"
            )
        with open(self.save_dir / "race_metrics_by_group.csv", "w", encoding="utf-8") as f:
            f.write("group,tp,fp,fn,gt,recall,fdr,pred\n")
            for row in group_rows:
                f.write("%s,%i,%i,%i,%i,%.10f,%.10f,%i\n" % row)
        with open(self.save_dir / "race_metrics_by_class.csv", "w", encoding="utf-8") as f:
            f.write("class_id,class_name,tp,fp,fn,gt,recall,fdr,fp_wrong_class,fp_duplicate,fp_background_or_iou,pred\n")
            for row in class_rows:
                f.write("%i,%s,%i,%i,%i,%i,%.10f,%.10f,%i,%i,%i,%i\n" % row)
        with open(self.save_dir / "race_confusion_matrix.csv", "w", encoding="utf-8") as f:
            f.write("true_class_id,true_class_name,pred_class_id,pred_class_name,count\n")
            confusion = stats["confusion"]
            for true_c, pred_c in zip(*np.nonzero(confusion)):
                true_name = self.names.get(int(true_c), str(true_c)) if isinstance(self.names, dict) else self.names[int(true_c)]
                pred_name = self.names.get(int(pred_c), str(pred_c)) if isinstance(self.names, dict) else self.names[int(pred_c)]
                f.write(f"{true_c},{true_name},{pred_c},{pred_name},{int(confusion[true_c, pred_c])}\n")

    def _process_batch(self, detections, gt_bboxes, gt_cls):
        """
        Return correct prediction matrix.

        Args:
            detections (torch.Tensor): Tensor of shape [N, 6] representing detections.
                Each detection is of the format: x1, y1, x2, y2, conf, class.
            labels (torch.Tensor): Tensor of shape [M, 5] representing labels.
                Each label is of the format: class, x1, y1, x2, y2.

        Returns:
            (torch.Tensor): Correct prediction matrix of shape [N, 10] for 10 IoU levels.
        """
        iou = box_iou(gt_bboxes, detections[:, :4])
        return self.match_predictions(detections[:, 5], gt_cls, iou)

    def build_dataset(self, img_path, mode="val", batch=None):
        """
        Build YOLO Dataset.

        Args:
            img_path (str): Path to the folder containing images.
            mode (str): `train` mode or `val` mode, users are able to customize different augmentations for each mode.
            batch (int, optional): Size of batches, this is for `rect`. Defaults to None.
        """
        return build_yolo_dataset(self.args, img_path, batch, self.data, mode=mode, stride=self.stride)

    def get_dataloader(self, dataset_path, batch_size):
        """Construct and return dataloader."""
        dataset = self.build_dataset(dataset_path, batch=batch_size, mode="val")
        return build_dataloader(dataset, batch_size, self.args.workers, shuffle=False, rank=-1)  # return dataloader

    def plot_val_samples(self, batch, ni):
        """Plot validation image samples."""
        plot_images(
            batch["img"],
            batch["batch_idx"],
            batch["cls"].squeeze(-1),
            batch["bboxes"],
            paths=batch["im_file"],
            fname=self.save_dir / f"val_batch{ni}_labels.jpg",
            names=self.names,
            on_plot=self.on_plot,
        )

    def plot_predictions(self, batch, preds, ni):
        """Plots predicted bounding boxes on input images and saves the result."""
        plot_images(
            batch["img"],
            *output_to_target(preds, max_det=self.args.max_det),
            paths=batch["im_file"],
            fname=self.save_dir / f"val_batch{ni}_pred.jpg",
            names=self.names,
            on_plot=self.on_plot,
        )  # pred

    def save_one_txt(self, predn, save_conf, shape, file):
        """Save YOLO detections to a txt file in normalized coordinates in a specific format."""
        gn = torch.tensor(shape)[[1, 0, 1, 0]]  # normalization gain whwh
        for *xyxy, conf, cls in predn.tolist():
            xywh = (ops.xyxy2xywh(torch.tensor(xyxy).view(1, 4)) / gn).view(-1).tolist()  # normalized xywh
            line = (cls, *xywh, conf) if save_conf else (cls, *xywh)  # label format
            with open(file, "a") as f:
                f.write(("%g " * len(line)).rstrip() % line + "\n")

    def pred_to_json(self, predn, filename):
        """Serialize YOLO predictions to COCO json format."""
        stem = Path(filename).stem
        image_id = int(stem) if stem.isnumeric() else stem
        box = ops.xyxy2xywh(predn[:, :4])  # xywh
        box[:, :2] -= box[:, 2:] / 2  # xy center to top-left corner
        for p, b in zip(predn.tolist(), box.tolist()):
            self.jdict.append(
                {
                    "image_id": image_id,
                    "category_id": self.class_map[int(p[5])]
                    + (1 if self.is_lvis else 0),  # index starts from 1 if it's lvis
                    "bbox": [round(x, 3) for x in b],
                    "score": round(p[4], 5),
                }
            )

    def eval_json(self, stats):
        """Evaluates YOLO output in JSON format and returns performance statistics."""
        if self.args.save_json and (self.is_coco or self.is_lvis) and len(self.jdict):
            pred_json = self.save_dir / "predictions.json"  # predictions
            anno_json = (
                self.data["path"]
                / "annotations"
                / ("instances_val2017.json" if self.is_coco else f"lvis_v1_{self.args.split}.json")
            )  # annotations
            pkg = "pycocotools" if self.is_coco else "lvis"
            LOGGER.info(f"\nEvaluating {pkg} mAP using {pred_json} and {anno_json}...")
            try:  # https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocoEvalDemo.ipynb
                for x in pred_json, anno_json:
                    assert x.is_file(), f"{x} file not found"
                check_requirements("pycocotools>=2.0.6" if self.is_coco else "lvis>=0.5.3")
                if self.is_coco:
                    from pycocotools.coco import COCO  # noqa
                    from pycocotools.cocoeval import COCOeval  # noqa

                    anno = COCO(str(anno_json))  # init annotations api
                    pred = anno.loadRes(str(pred_json))  # init predictions api (must pass string, not Path)
                    val = COCOeval(anno, pred, "bbox")
                else:
                    from lvis import LVIS, LVISEval

                    anno = LVIS(str(anno_json))  # init annotations api
                    pred = anno._load_json(str(pred_json))  # init predictions api (must pass string, not Path)
                    val = LVISEval(anno, pred, "bbox")
                val.params.imgIds = [int(Path(x).stem) for x in self.dataloader.dataset.im_files]  # images to eval
                val.evaluate()
                val.accumulate()
                val.summarize()
                if self.is_lvis:
                    val.print_results()  # explicitly call print_results
                # update mAP50-95 and mAP50
                stats[self.metrics.keys[-1]], stats[self.metrics.keys[-2]] = (
                    val.stats[:2] if self.is_coco else [val.results["AP50"], val.results["AP"]]
                )
            except Exception as e:
                LOGGER.warning(f"{pkg} unable to run: {e}")
        return stats
