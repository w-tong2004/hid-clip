import argparse
import logging
import os
from glob import glob

import cv2
import numpy as np
import pandas as pd
import torch

import dataset.constants as constants


def ensure_external_datasets():
    base = "/home/wt/clip_ad_repros/datasets"
    constants.DATA_PATH.update(
        {
            "MPDD": f"{base}/MPDD",
            "DTD": f"{base}/DTD-Synthetic",
            "DAGM": f"{base}/DAGM_anomaly_detection",
            "SDD": f"{base}/SDD_anomaly_detection",
        }
    )
    constants.CLASS_NAMES.update(
        {
            "DTD": [
                "Blotchy_099",
                "Fibrous_183",
                "Marbled_078",
                "Matted_069",
                "Mesh_114",
                "Perforated_037",
                "Stratified_154",
                "Woven_001",
                "Woven_068",
                "Woven_104",
                "Woven_125",
                "Woven_127",
            ],
            "DAGM": [
                "Class1",
                "Class2",
                "Class3",
                "Class4",
                "Class5",
                "Class6",
                "Class7",
                "Class8",
                "Class9",
                "Class10",
            ],
            "SDD": ["SDD"],
        }
    )
    constants.DOMAINS.update({"DTD": "Industrial", "DAGM": "Industrial", "SDD": "Industrial"})
    constants.REAL_NAMES.update(
        {
            "DTD": {
                "Blotchy_099": "blotchy texture",
                "Fibrous_183": "fibrous texture",
                "Marbled_078": "marbled texture",
                "Matted_069": "matted texture",
                "Mesh_114": "mesh texture",
                "Perforated_037": "perforated texture",
                "Stratified_154": "stratified texture",
                "Woven_001": "woven texture",
                "Woven_068": "woven texture",
                "Woven_104": "woven texture",
                "Woven_125": "woven texture",
                "Woven_127": "woven texture",
            },
            "DAGM": {
                "Class1": "industrial texture",
                "Class2": "industrial texture",
                "Class3": "industrial texture",
                "Class4": "industrial texture",
                "Class5": "industrial texture",
                "Class6": "industrial texture",
                "Class7": "industrial texture",
                "Class8": "industrial texture",
                "Class9": "industrial texture",
                "Class10": "industrial texture",
            },
            "SDD": {"SDD": "electrical commutator"},
        }
    )


ensure_external_datasets()

from dataset import DOMAINS, get_dataset  # noqa: E402
from dataset.constants import CLASS_NAMES  # noqa: E402
from forward_utils import get_adapted_text_embedding, metrics_eval, visualize  # noqa: E402
from model.adapter import AdaptedCLIP  # noqa: E402
from model.clip import create_model  # noqa: E402
from model.gib_adapter import upgrade_aa_adapter_to_gib  # noqa: E402
from model.tokenizer import tokenize  # noqa: E402
from test import _load_adapter_ckpt, get_predictions  # noqa: E402
from test_ira_patch import build_calibrated_anchors  # noqa: E402
from utils import setup_seed  # noqa: E402


def normalize_scores(scores):
    scores = scores.astype(np.float32, copy=False)
    mn = float(np.min(scores))
    mx = float(np.max(scores))
    if mx == 1.0:
        return scores
    denom = mx - mn
    if denom <= 1e-12:
        return np.zeros_like(scores, dtype=np.float32)
    return (scores - mn) / denom


def compute_pro_auc(masks, scores, max_fpr=0.3, num_thresholds=200):
    masks = np.asarray(masks)
    if masks.ndim == 4:
        masks = masks[:, 0]
    masks = masks.astype(bool)
    scores = normalize_scores(np.asarray(scores))

    normal_pixels = np.logical_not(masks).sum()
    anomalous_pixels = masks.sum()
    if normal_pixels == 0 or anomalous_pixels == 0:
        return np.nan

    components = []
    total_regions = 0
    for mask in masks:
        n_labels, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        if n_labels <= 1:
            components.append((labels, np.empty((0,), dtype=np.float64)))
            continue
        areas = np.bincount(labels.reshape(-1), minlength=n_labels)[1:].astype(np.float64)
        components.append((labels, areas))
        total_regions += len(areas)
    if total_regions == 0:
        return np.nan

    thresholds = np.linspace(float(scores.max()) + 1e-6, float(scores.min()) - 1e-6, num_thresholds)
    fprs = []
    pros = []
    inv_masks = np.logical_not(masks)
    for threshold in thresholds:
        preds = scores >= threshold
        fprs.append(float(np.logical_and(preds, inv_masks).sum()) / float(normal_pixels))

        overlap_sum = 0.0
        for pred, (labels, areas) in zip(preds, components):
            if len(areas) == 0:
                continue
            overlap = np.bincount(labels[np.logical_and(pred, labels > 0)], minlength=len(areas) + 1)[1:]
            overlap_sum += float(np.sum(overlap / areas))
        pros.append(overlap_sum / float(total_regions))

    fprs = np.asarray(fprs, dtype=np.float64)
    pros = np.asarray(pros, dtype=np.float64)
    order = np.argsort(fprs)
    fprs = fprs[order]
    pros = pros[order]

    uniq_fprs = []
    uniq_pros = []
    for fpr in np.unique(fprs):
        uniq_fprs.append(fpr)
        uniq_pros.append(float(np.max(pros[fprs == fpr])))
    fprs = np.asarray(uniq_fprs, dtype=np.float64)
    pros = np.asarray(uniq_pros, dtype=np.float64)

    if fprs[0] > 0:
        fprs = np.insert(fprs, 0, 0.0)
        pros = np.insert(pros, 0, pros[0])
    if fprs[-1] < max_fpr:
        fprs = np.append(fprs, max_fpr)
        pros = np.append(pros, pros[-1])
    else:
        pro_at_max = float(np.interp(max_fpr, fprs, pros))
        keep = fprs <= max_fpr
        fprs = np.append(fprs[keep], max_fpr)
        pros = np.append(pros[keep], pro_at_max)

    return float(np.trapz(pros, fprs) / max_fpr)


def build_model(args, device):
    clip_model = create_model(
        model_name=args.model_name,
        img_size=args.img_size,
        device=device,
        pretrained="openai",
        require_pretrained=True,
    )
    clip_model.eval()
    model = AdaptedCLIP(
        clip_model=clip_model,
        text_adapt_weight=args.text_adapt_weight,
        image_adapt_weight=args.image_adapt_weight,
        text_adapt_until=args.text_adapt_until,
        image_adapt_until=args.image_adapt_until,
        levels=args.levels,
        relu=args.relu,
        hdta_mode=args.hdta_mode,
        hdta_tau=args.hdta_tau,
        use_cpr=not args.no_cpr,
    ).to(device)
    model.eval()
    if args.use_gib:
        upgrade_aa_adapter_to_gib(
            model,
            original_adapter_class_name=args.aa_adapter_cls_name,
            d_hidden_inv=args.gib_rank,
            lam=args.gib_lam,
        )
    return clip_model, model


def maybe_build_dpam(args, device):
    if args.dpam_alpha <= 0:
        return None
    clip_surgery = create_model(
        model_name=args.model_name,
        img_size=args.img_size,
        device=device,
        pretrained="openai",
        require_pretrained=True,
    )
    clip_surgery.eval()
    clip_surgery.visual.DAPM_replace(DPAM_layer=args.surgery_until_layer)
    return clip_surgery


def load_text_adapter(model, ckpt_dir):
    text_files = sorted(glob(os.path.join(ckpt_dir, "text_adapter.pth")))
    if not text_files:
        return False, None
    checkpoint = torch.load(text_files[0], map_location="cpu")
    _load_adapter_ckpt(model.text_adapter, checkpoint["text_adapter"])
    return True, checkpoint.get("train_class_names", None)


def load_image_adapter(model, image_ckpt):
    checkpoint = torch.load(image_ckpt, map_location="cpu")
    _load_adapter_ckpt(model.image_adapter, checkpoint["image_adapter"])
    if "det_scale_logits" in checkpoint and hasattr(model, "det_scale_logits"):
        model.det_scale_logits.data.copy_(checkpoint["det_scale_logits"].to(model.det_scale_logits.device))
    if "hdta_query" in checkpoint and hasattr(model, "hdta_query"):
        model.hdta_query.data.copy_(checkpoint["hdta_query"].to(model.hdta_query.device))
    if "hdta_mlp" in checkpoint and hasattr(model, "hdta_mlp"):
        model.hdta_mlp.load_state_dict(checkpoint["hdta_mlp"], strict=False)
    return checkpoint.get("epoch", os.path.splitext(os.path.basename(image_ckpt))[0])


def evaluate(args):
    args.levels = [int(x) for x in args.levels.split(",")] if isinstance(args.levels, str) else args.levels
    setup_seed(args.seed)
    os.makedirs(args.save_path, exist_ok=True)

    logging.basicConfig(
        filename=os.path.join(args.save_path, "evaluate_with_pro.log"),
        encoding="utf-8",
        level=logging.INFO,
        force=True,
    )
    logger = logging.getLogger("evaluate_with_pro")
    logger.info("args: %s", vars(args))

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    kwargs = {"num_workers": args.num_workers, "pin_memory": True} if use_cuda else {}

    clip_model, model = build_model(args, device)
    clip_surgery = maybe_build_dpam(args, device)
    adapt_text, train_class_names = load_text_adapter(model, args.ckpt_dir)

    image_ckpt = args.image_ckpt
    if image_ckpt is None:
        image_files = sorted(glob(os.path.join(args.ckpt_dir, "image_adapter_*.pth")))
        if not image_files:
            raise FileNotFoundError(f"No image_adapter_*.pth found in {args.ckpt_dir}")
        image_ckpt = image_files[-1]
    epoch = load_image_adapter(model, image_ckpt)
    logger.info("loaded image checkpoint %s epoch=%s", image_ckpt, epoch)

    image_datasets = get_dataset(args.dataset, args.img_size, None, args.shot, "test", logger=logger)
    with torch.no_grad():
        if adapt_text:
            orig_text_embeddings = get_adapted_text_embedding(model, args.dataset, device)
        else:
            orig_text_embeddings = get_adapted_text_embedding(clip_model, args.dataset, device)

    if args.use_ira:
        if train_class_names is None:
            raise RuntimeError("train_class_names not found in checkpoint")
        with torch.no_grad():
            anchors = build_calibrated_anchors(
                model=model,
                tokenizer=tokenize,
                class_names=CLASS_NAMES[args.dataset],
                all_classes=train_class_names,
                device=device,
                K=args.ira_K,
                beta=args.esc_beta,
                r=args.esc_r,
            )
        text_embeddings = {
            cn: torch.stack([anchors["normal"][i], anchors["abn_main"][i]], dim=1)
            for i, cn in enumerate(CLASS_NAMES[args.dataset])
        }
        pixel_text_embeddings = orig_text_embeddings
    else:
        text_embeddings = orig_text_embeddings
        pixel_text_embeddings = None

    rows = []
    for class_name, image_dataset in image_datasets.items():
        dataloader = torch.utils.data.DataLoader(
            image_dataset, batch_size=args.batch_size, shuffle=False, **kwargs
        )
        with torch.no_grad():
            class_text_embeddings = text_embeddings[class_name]
            class_pixel_embeddings = (
                pixel_text_embeddings[class_name] if pixel_text_embeddings is not None else None
            )
            masks, labels, preds, preds_image, file_names = get_predictions(
                model=model,
                class_text_embeddings=class_text_embeddings,
                test_loader=dataloader,
                device=device,
                img_size=args.img_size,
                dataset=args.dataset,
                class_text_embeddings_pixel=class_pixel_embeddings,
                clip_surgery=clip_surgery,
                dpam_alpha=args.dpam_alpha,
            )
        if args.visualize:
            visualize(masks, preds, file_names, args.save_path, args.dataset, class_name=class_name)
        result = metrics_eval(masks, labels, preds, preds_image, class_name, domain=DOMAINS[args.dataset])
        result["pixel PRO"] = round(compute_pro_auc(masks, preds, args.pro_max_fpr, args.pro_thresholds), 4) * 100
        result["dataset"] = args.dataset
        result["epoch"] = epoch
        rows.append(result)
        print(
            f"{args.dataset}/{class_name}: "
            f"I-AUROC={result['image AUC']:.2f} I-AP={result['image AP']:.2f} "
            f"P-AUROC={result['pixel AUC']:.2f} PRO={result['pixel PRO']:.2f}",
            flush=True,
        )

    df = pd.DataFrame(rows)
    metric_cols = ["pixel AUC", "pixel AP", "pixel PRO", "image AUC", "image AP"]
    avg = {"dataset": args.dataset, "class name": "Average", "epoch": epoch}
    for col in metric_cols:
        avg[col] = float(df[col].astype(float).mean())
    df = pd.concat([df, pd.DataFrame([avg])], ignore_index=True)
    df.to_csv(os.path.join(args.save_path, "per_class_metrics.csv"), index=False)
    pd.DataFrame([avg]).to_csv(os.path.join(args.save_path, "summary_metrics.csv"), index=False)
    logger.info("final results:\n%s", df.to_string(index=False, justify="center"))
    print("AVERAGE:", pd.DataFrame([avg]).to_string(index=False), flush=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="ViT-L-14-336")
    parser.add_argument("--img_size", type=int, default=518)
    parser.add_argument("--relu", action="store_true")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--shot", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=333)
    parser.add_argument("--save_path", type=str, required=True)
    parser.add_argument("--ckpt_dir", type=str, required=True)
    parser.add_argument("--image_ckpt", type=str, default=None)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--text_norm_weight", type=float, default=0.1)
    parser.add_argument("--text_adapt_weight", type=float, default=0.1)
    parser.add_argument("--image_adapt_weight", type=float, default=0.1)
    parser.add_argument("--text_adapt_until", type=int, default=3)
    parser.add_argument("--image_adapt_until", type=int, default=6)
    parser.add_argument("--use_ira", action="store_true")
    parser.add_argument("--use_gib", action="store_true")
    parser.add_argument("--ira_K", type=int, default=3)
    parser.add_argument("--esc_beta", type=float, default=5.0)
    parser.add_argument("--esc_r", type=int, default=2)
    parser.add_argument("--aa_adapter_cls_name", type=str, default="SimpleAdapter")
    parser.add_argument("--gib_rank", type=int, default=8)
    parser.add_argument("--gib_lam", type=float, default=0.5)
    parser.add_argument("--dpam_alpha", type=float, default=0.4)
    parser.add_argument("--surgery_until_layer", type=int, default=20)
    parser.add_argument("--hdta_mode", type=str, default="soft", choices=["soft", "deepest", "uniform", "fixed", "attention", "mlp"])
    parser.add_argument("--hdta_tau", type=float, default=3.0)
    parser.add_argument("--no_cpr", action="store_true")
    parser.add_argument("--levels", type=str, default="6,12,18,24")
    parser.add_argument("--pro_max_fpr", type=float, default=0.3)
    parser.add_argument("--pro_thresholds", type=int, default=200)
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
