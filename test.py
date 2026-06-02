import os
import argparse
import numpy as np
from tqdm import tqdm
import logging
from glob import glob
from pandas import DataFrame, Series
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


from utils import setup_seed, cos_sim
from model.adapter import AdaptedCLIP
from model.clip import create_model
from dataset import get_dataset, DOMAINS
from forward_utils import (
    get_adapted_text_embedding,
    calculate_similarity_map,
    metrics_eval,
    visualize,
)
import warnings

warnings.filterwarnings("ignore")

from model.gib_adapter import upgrade_aa_adapter_to_gib
from test_ira_patch    import build_calibrated_anchors
from model.tokenizer   import tokenize
from dataset.constants import CLASS_NAMES
from pixel_refine      import aggregate_multiscale, refine_pixel_predictions


def _load_adapter_ckpt(module, old_sd, strict=True):
    """Load adapter state_dict with old SimpleAdapter → GIBAdapter key remapping."""
    model_keys = set(module.state_dict().keys())
    has_old_keys = any('.fc.0.weight' in k for k in old_sd.keys())
    has_new_keys = any('.fc_main.weight' in k for k in old_sd.keys())
    if has_old_keys and not has_new_keys:
        remapped = {}
        for key, value in old_sd.items():
            new_key = key
            candidate = key.replace('.fc.0.weight', '.fc_main.weight')
            if '.fc.0.weight' in key and candidate in model_keys:
                new_key = candidate
            remapped[new_key] = value
        module.load_state_dict(remapped, strict=False)
        return False
    else:
        module.load_state_dict(old_sd, strict=strict)
        return True

cpu_num = 4

os.environ["OMP_NUM_THREADS"] = str(cpu_num)
os.environ["OPENBLAS_NUM_THREADS"] = str(cpu_num)
os.environ["MKL_NUM_THREADS"] = str(cpu_num)
os.environ["VECLIB_MAXIMUM_THREADS"] = str(cpu_num)
os.environ["NUMEXPR_NUM_THREADS"] = str(cpu_num)
torch.set_num_threads(cpu_num)
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def get_support_features(model, support_loader, device):
    all_features = []
    for input_data in support_loader:  # bs always=1. training for an epoch first, Then use this updated model for memory bank construction.
        image = input_data[0].to(device)
        patch_tokens = model(image)
        patch_tokens = [t.reshape(-1, 768) for t in patch_tokens]
        all_features.append(patch_tokens)
    support_features = [
        torch.cat([all_features[j][i] for j in range(len(all_features))], dim=0)
        for i in range(len(all_features[0]))
    ]
    return support_features


def get_predictions(
    model: nn.Module,
    class_text_embeddings: torch.Tensor,
    test_loader: DataLoader,
    device: str,
    img_size: int,
    dataset: str = "MVTec",
    class_text_embeddings_pixel: torch.Tensor = None,
    clip_surgery: nn.Module = None,
    dpam_alpha: float = 0.4,
):
    if class_text_embeddings_pixel is None:
        class_text_embeddings_pixel = class_text_embeddings
    masks = []
    labels = []
    preds = []
    preds_image = []
    file_names = []
    for input_data in tqdm(test_loader):
        image = input_data["image"].to(device)
        mask = input_data["mask"].cpu().numpy()
        label = input_data["label"].cpu().numpy()
        file_name = input_data["file_name"]
        class_name = input_data["class_name"]
        assert len(set(class_name)) == 1, "mixed class not supported"
        masks.append(mask)
        labels.append(label)
        file_names.extend(file_name)
        # adapted features
        patch_features, det_feature = model(image)
        # image-level
        pred = det_feature @ class_text_embeddings
        pred = (pred[:, 1] + 1) / 2
        preds_image.append(pred.cpu().numpy())
        # pixel-level: adapted scores
        adapted_scores = []
        for f in patch_features:
            s = 100.0 * torch.matmul(f, class_text_embeddings_pixel)
            adapted_scores.append(s)
        adapted_pixel = aggregate_multiscale(
            adapted_scores, img_size, domain=DOMAINS[dataset]
        )
        # pixel-level: blend with DPAM complementary scores
        if clip_surgery is not None:
            _, dpam_raw = clip_surgery.encode_image(image, model.levels)
            vis = clip_surgery.visual
            dpam_patch = [vis._global_pool(t)[1] for t in dpam_raw]
            dpam_patch = [vis.ln_post(t) for t in dpam_patch]
            dpam_patch = [t @ vis.proj for t in dpam_patch]
            dpam_patch = [F.normalize(t, dim=-1) for t in dpam_patch]
            dpam_scores = []
            for f in dpam_patch:
                s = 100.0 * torch.matmul(f, class_text_embeddings_pixel)
                dpam_scores.append(s)
            dpam_pixel = aggregate_multiscale(
                dpam_scores, img_size, domain=DOMAINS[dataset]
            )
            patch_preds = (1 - dpam_alpha) * adapted_pixel + dpam_alpha * dpam_pixel
        else:
            patch_preds = adapted_pixel
        preds.append(patch_preds)
    masks = np.concatenate(masks, axis=0)
    labels = np.concatenate(labels, axis=0)
    preds = np.concatenate(preds, axis=0)
    preds_image = np.concatenate(preds_image, axis=0)
    preds = refine_pixel_predictions(preds)
    return masks, labels, preds, preds_image, file_names


def main():
    parser = argparse.ArgumentParser(description="Training")
    # model
    parser.add_argument(
        "--model_name",
        type=str,
        default="ViT-L-14-336",
        help="ViT-B-16-plus-240, ViT-L-14-336",
    )
    parser.add_argument("--img_size", type=int, default=518)
    parser.add_argument("--relu", action="store_true")
    # testing
    parser.add_argument("--dataset", type=str, default="MVTec")
    parser.add_argument("--shot", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=32)
    # exp
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--save_path", type=str, default="ckpt/baseline")
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--text_norm_weight", type=float, default=0.1)
    parser.add_argument("--text_adapt_weight", type=float, default=0.1)
    parser.add_argument("--image_adapt_weight", type=float, default=0.1)
    parser.add_argument("--text_adapt_until", type=int, default=3)
    parser.add_argument("--image_adapt_until", type=int, default=6)
    parser.add_argument('--use_ira',   action='store_true')
    parser.add_argument('--use_gib',   action='store_true')
    parser.add_argument('--ira_K',     type=int,   default=3)
    parser.add_argument('--esc_beta',  type=float, default=5.0)
    parser.add_argument('--esc_r',     type=int,   default=2)
    parser.add_argument('--aa_adapter_cls_name', type=str, default='SimpleAdapter')
    parser.add_argument('--gib_rank',  type=int,   default=8)
    parser.add_argument('--gib_lam',   type=float, default=0.5)
    parser.add_argument('--dpam_alpha', type=float, default=0.4,
                        help='blend weight for DPAM complementary scoring (0=off)')
    parser.add_argument('--surgery_until_layer', type=int, default=20)
    parser.add_argument('--hdta_mode', type=str, default='soft',
                        choices=['soft', 'deepest', 'uniform', 'fixed', 'attention', 'mlp'])
    parser.add_argument('--hdta_tau', type=float, default=3.0)
    parser.add_argument('--no_cpr', action='store_true')
    parser.add_argument('--levels', type=str, default='6,12,18,24')

    args = parser.parse_args()
    args.levels = [int(x) for x in args.levels.split(',')]
    # ========================================================
    setup_seed(args.seed)
    # check save_path and setting logger
    os.makedirs(args.save_path, exist_ok=True)
    logger = logging.getLogger(__name__)
    logging.basicConfig(
        filename=os.path.join(args.save_path, "test.log"),
        encoding="utf-8",
        level=logging.INFO,
    )
    logger.info("args: %s", vars(args))
    # set device
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    # ========================================================
    # load model
    # set up model for testing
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
    # --- IRA: upgrade Adapter structure BEFORE loading weights ---
    if args.use_gib:
        upgrade_aa_adapter_to_gib(
            model,
            original_adapter_class_name=args.aa_adapter_cls_name,
            d_hidden_inv=args.gib_rank,
            lam=args.gib_lam,
        )
    # DPAM complementary scoring model
    if args.dpam_alpha > 0:
        clip_surgery = create_model(
            model_name=args.model_name,
            img_size=args.img_size,
            device=device,
            pretrained="openai",
            require_pretrained=True,
        )
        clip_surgery.eval()
        clip_surgery.visual.DAPM_replace(DPAM_layer=args.surgery_until_layer)
    else:
        clip_surgery = None
    # load checkpoints if exists
    text_file = glob(args.save_path + "/text_adapter.pth")
    assert len(text_file) >= 0, "text adapter checkpoint not found"
    train_class_names = None
    if len(text_file) > 0:
        checkpoint = torch.load(text_file[0])
        _load_adapter_ckpt(model.text_adapter, checkpoint["text_adapter"])
        adapt_text = True
        train_class_names = checkpoint.get('train_class_names', None)
    else:
        adapt_text = False

    files = sorted(glob(args.save_path + "/image_adapter_*.pth"))
    assert len(files) > 0, "image adapter checkpoint not found"
    for file in files:
        checkpoint = torch.load(file)
        _load_adapter_ckpt(model.image_adapter, checkpoint["image_adapter"])
        if "det_scale_logits" in checkpoint and hasattr(model, 'det_scale_logits'):
            model.det_scale_logits.data.copy_(checkpoint["det_scale_logits"])
        if "hdta_query" in checkpoint and hasattr(model, 'hdta_query'):
            model.hdta_query.data.copy_(checkpoint["hdta_query"].to(model.hdta_query.device))
        if "hdta_mlp" in checkpoint and hasattr(model, 'hdta_mlp'):
            model.hdta_mlp.load_state_dict(checkpoint["hdta_mlp"], strict=False)
        test_epoch = checkpoint["epoch"]
        logger.info("-----------------------------------------------")
        logger.info("load model from epoch %d", test_epoch)
        logger.info("-----------------------------------------------")
        # ========================================================
        # load dataset
        kwargs = {"num_workers": 4, "pin_memory": True} if use_cuda else {}
        image_datasets = get_dataset(
            args.dataset,
            args.img_size,
            None,
            args.shot,
            "test",
            logger=logger,
        )
        # --- IRA: use ESC-calibrated anchors for image-level, original for pixel-level ---
        with torch.no_grad():
            if adapt_text:
                orig_text_embeddings = get_adapted_text_embedding(
                    model, args.dataset, device
                )
            else:
                orig_text_embeddings = get_adapted_text_embedding(
                    clip_model, args.dataset, device
                )
        if args.use_ira:
            if train_class_names is None:
                raise RuntimeError(
                    "train_class_names not found in checkpoint. "
                    "Retrain with the patched train.py to save it."
                )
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
            ira_text_embeddings = {}
            test_class_list = CLASS_NAMES[args.dataset]
            for i, cn in enumerate(test_class_list):
                ira_text_embeddings[cn] = torch.stack(
                    [anchors['normal'][i], anchors['abn_main'][i]], dim=1
                )
            text_embeddings = ira_text_embeddings
            pixel_text_embeddings = orig_text_embeddings
        else:
            text_embeddings = orig_text_embeddings
            pixel_text_embeddings = None
        # ========================================================
        df = DataFrame(
            columns=[
                "class name",
                "pixel AUC",
                "pixel AP",
                "image AUC",
                "image AP",
            ]
        )
        for class_name, image_dataset in image_datasets.items():
            image_dataloader = torch.utils.data.DataLoader(
                image_dataset, batch_size=args.batch_size, shuffle=False, **kwargs
            )

            # ========================================================
            # testing
            with torch.no_grad():
                class_text_embeddings = text_embeddings[class_name]
                class_pixel_embeddings = pixel_text_embeddings[class_name] if pixel_text_embeddings is not None else None
                masks, labels, preds, preds_image, file_names = get_predictions(
                    model=model,
                    class_text_embeddings=class_text_embeddings,
                    test_loader=image_dataloader,
                    device=device,
                    img_size=args.img_size,
                    dataset=args.dataset,
                    class_text_embeddings_pixel=class_pixel_embeddings,
                    clip_surgery=clip_surgery,
                    dpam_alpha=args.dpam_alpha,
                )
            # ========================================================
            if args.visualize:
                visualize(
                    masks,
                    preds,
                    file_names,
                    args.save_path,
                    args.dataset,
                    class_name=class_name,
                )
            class_result_dict = metrics_eval(
                masks,
                labels,
                preds,
                preds_image,
                class_name,
                domain=DOMAINS[args.dataset],
            )
            df.loc[len(df)] = Series(class_result_dict)
        numeric_cols = ["pixel AUC", "pixel AP", "image AUC", "image AP"]
        avg_row = {"class name": "Average"}
        for col in numeric_cols:
            avg_row[col] = df[col].astype(float).mean()
        df.loc[len(df)] = Series(avg_row)
        logger.info("final results:\n%s", df.to_string(index=False, justify="center"))


if __name__ == "__main__":
    main()
