import os
import argparse
import numpy as np
from tqdm import tqdm
import logging
from glob import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import MultiStepLR
import ipdb
from utils import setup_seed
from model.adapter import AdaptedCLIP
from model.clip import create_model
from dataset import get_dataset
from forward_utils import (
    get_adapted_text_embedding,
    get_adapted_single_class_text_embedding,
    calculate_similarity_map,
    calculate_seg_loss,
)
import warnings

warnings.filterwarnings("ignore")

from model.ira_head    import IRAHead
from model.gib_adapter import upgrade_aa_adapter_to_gib
from train_ira_patch   import compute_ira_loss
from model.tokenizer   import tokenize
from dataset.constants import CLASS_NAMES
from model.pixel_refine_net import build_multiscale_sim_input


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


def train_text_adapter(
    adapted_model: nn.Module,
    clip_surgery: nn.Module,
    text_norm_weight: float,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    # scheduler: torch.optim.lr_scheduler,
    device: str,
    start_epoch: int,
    save_path: str,
    text_epoch: int,
    dataset_name: str,
    img_size: int,
    logger: logging.Logger,
    args=None,
):
    for epoch in range(start_epoch, text_epoch):
        logger.info(f"training text epoch {epoch}:")

        loss_list = []
        for input_data in tqdm(train_loader):
            image = input_data["image"].to(device)
            mask = input_data["mask"].to(device)
            class_names = input_data["class_name"]

            # forward text
            epoch_text_feature_dict = {}
            for class_name in list(set(class_names)):
                text_embedding = get_adapted_single_class_text_embedding(
                    adapted_model, dataset_name, class_name, device
                )
                epoch_text_feature_dict[class_name] = text_embedding
            epoch_text_feature = torch.stack(
                [epoch_text_feature_dict[class_name] for class_name in class_names],
                dim=0,
            )  # bs,768,2
            # forward image
            with torch.no_grad():
                _, patch_features = clip_surgery.encode_image(image, [6, 12, 18, 24])
                cls_token, _ = adapted_model.clipmodel.encode_image(image, [])
                cls_token = cls_token / cls_token.norm(dim=-1, keepdim=True)
                patch_features = [
                    clip_surgery.visual.ln_post(t[:, 1:, :]) for t in patch_features
                ]
                patch_features = [t @ clip_surgery.visual.proj for t in patch_features]
                patch_features = [
                    t / t.norm(dim=-1, keepdim=True) for t in patch_features
                ]
                patch_features = [t + cls_token.unsqueeze(1) for t in patch_features]
            # calculate similarity and get prediction
            for f in patch_features:
                # bs,patch_num,768
                patch_preds = calculate_similarity_map(f, epoch_text_feature, img_size)
                loss = calculate_seg_loss(patch_preds, mask)
                orthogonal_loss = (
                    (epoch_text_feature[:, :, 0] * epoch_text_feature[:, :, 1])
                    .sum(1)
                    .mean()
                ) ** 2
                loss += orthogonal_loss * text_norm_weight
            # --- IRA: add Invariance-Consistency Regularization loss to Stage-1 ---
            if args is not None and args.use_ira:
                ira_loss, _ = compute_ira_loss(
                    model=adapted_model,
                    tokenizer=tokenize,
                    class_names=CLASS_NAMES[dataset_name],
                    all_classes=CLASS_NAMES[dataset_name],
                    device=device,
                    K=args.ira_K,
                    tau_inv=args.ira_tau_inv,
                    tau_ortho=args.ira_tau_ort,
                )
                loss = loss + args.ira_weight * ira_loss
            # backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_list.append(loss.item())
            # scheduler.step()
        logger.info(f"loss: {np.mean(loss_list)}")
        # save checkpoint
        ckp_path = os.path.join(save_path, "text_adapter.pth")
        torch.save(
            {
                "epoch": epoch + 1,
                "text_adapter": adapted_model.text_adapter.state_dict(),
                "text_optimizer": optimizer.state_dict(),
                "train_class_names": CLASS_NAMES[dataset_name],
                "args": vars(args) if args is not None else {},
            },
            ckp_path,
        )
    return adapted_model


def train_image_adapter(
    model: nn.Module,
    text_embeddings: torch.Tensor,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler,
    device: str,
    start_epoch: int,
    save_path: str,
    image_epoch: int,
    img_size: int,
    logger: logging.Logger,
    args=None,
):
    for epoch in range(start_epoch, image_epoch):
        logger.info(f"training image epoch {epoch}:")
        loss_list = []
        for input_data in tqdm(train_loader):
            image = input_data["image"].to(device)
            mask = input_data["mask"].to(device)
            label = input_data["label"].to(device)
            B, C, H, W = image.shape
            # forward text
            class_names = input_data["class_name"]
            epoch_text_feature = torch.stack(
                [text_embeddings[class_name] for class_name in class_names], dim=0
            )

            # forward image
            patch_features, det_feature = model(image)
            # calculate similarity and get prediction
            loss = 0.0
            det_feature = det_feature.unsqueeze(1)
            cls_preds = torch.matmul(det_feature, epoch_text_feature)[:, 0]
            loss += F.cross_entropy(cls_preds, label)
            for f in patch_features:
                # text-image alignment
                patch_preds = calculate_similarity_map(f, epoch_text_feature, img_size)
                loss += calculate_seg_loss(patch_preds, mask)
            # PRN: pixel refinement on multi-scale similarity maps
            if hasattr(model, 'pixel_refine'):
                per_sample_sims = []
                for b_idx in range(B):
                    b_feats = [f[b_idx:b_idx+1] for f in patch_features]
                    b_text = epoch_text_feature[b_idx]
                    sim_input = build_multiscale_sim_input(b_feats, b_text)
                    per_sample_sims.append(sim_input)
                sim_batch = torch.cat(per_sample_sims, dim=0)
                refined = model.pixel_refine(sim_batch)
                refined_up = F.interpolate(refined, size=img_size, mode='bilinear', align_corners=True)
                refined_score = torch.sigmoid(refined_up)
                prn_preds = torch.cat([1 - refined_score, refined_score], dim=1)
                loss += calculate_seg_loss(prn_preds, mask)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_list.append(loss.item())
            scheduler.step()
        logger.info(f"loss: {np.mean(loss_list)}")
        # save checkpoint
        model_dict = {
            "epoch": epoch + 1,
            "image_adapter": model.image_adapter.state_dict(),
            "image_optimizer": optimizer.state_dict(),
            "train_class_names": CLASS_NAMES[args.dataset] if args is not None else None,
            "args": vars(args) if args is not None else {},
        }
        if hasattr(model, 'pixel_refine'):
            model_dict["pixel_refine"] = model.pixel_refine.state_dict()
        if hasattr(model, 'det_scale_logits'):
            model_dict["det_scale_logits"] = model.det_scale_logits.data
        if hasattr(model, 'hdta_query'):
            model_dict["hdta_query"] = model.hdta_query.data.detach().cpu()
        if hasattr(model, 'hdta_mlp'):
            model_dict["hdta_mlp"] = model.hdta_mlp.state_dict()
        torch.save(model_dict, os.path.join(save_path, "image_adapter.pth"))
        if (epoch + 1) % 1 == 0:
            ckp_path = os.path.join(save_path, f"image_adapter_{epoch + 1}.pth")
            torch.save(
                model_dict,
                ckp_path,
            )
    return model


def main():
    parser = argparse.ArgumentParser(description="Training")
    # model
    parser.add_argument(
        "--model_name",
        type=str,
        default="ViT-L-14-336",
        help="clip model to use (default: ViT-L-14-336)",
    )
    parser.add_argument("--img_size", type=int, default=518)
    parser.add_argument("--surgery_until_layer", type=int, default=20)
    parser.add_argument("--relu", action="store_true", help="use relu after projection")
    # training
    parser.add_argument("--dataset", type=str, default="VisA")
    parser.add_argument(
        "--training_mode",
        type=str,
        default="few_shot",
        choices=["few_shot", "full_shot"],
    )
    parser.add_argument("--shot", type=int, default=32, help="number of shots (0 means full shot)")
    parser.add_argument("--text_batch_size", type=int, default=16)
    parser.add_argument("--image_batch_size", type=int, default=2)
    parser.add_argument("--text_epoch", type=int, default=5, help="epochs for stage1")
    parser.add_argument("--image_epoch", type=int, default=20, help="epochs for stage2")
    parser.add_argument("--text_lr", type=float, default=0.00001, help="learning rate for stage1")
    parser.add_argument("--image_lr", type=float, default=0.0005, help="learning rate for stage2")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="AdamW weight decay")
    parser.add_argument(
        "--criterion", type=str, default=["dice_loss", "focal_loss"], nargs="+"
    )
    # exp
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--save_path", type=str, default="ckpt/baseline")
    # hyper-parameters
    parser.add_argument("--text_norm_weight", type=float, default=0.1)
    parser.add_argument("--text_adapt_weight", type=float, default=0.1)
    parser.add_argument("--image_adapt_weight", type=float, default=0.1)
    parser.add_argument("--text_adapt_until", type=int, default=3)
    parser.add_argument("--image_adapt_until", type=int, default=6)
    parser.add_argument('--use_ira',      action='store_true', help='enable IRA extension')
    parser.add_argument('--use_gib',      action='store_true', help='upgrade Adapter to GIB')
    parser.add_argument('--ira_K',        type=int,   default=3)
    parser.add_argument('--ira_tau_inv',  type=float, default=1.0)
    parser.add_argument('--ira_tau_ort',  type=float, default=0.1)
    parser.add_argument('--ira_weight',   type=float, default=0.5)
    parser.add_argument('--gib_rank',     type=int,   default=8)
    parser.add_argument('--gib_lam',      type=float, default=0.5)
    parser.add_argument('--aa_adapter_cls_name', type=str, default='SimpleAdapter')
    parser.add_argument('--hdta_mode', type=str, default='soft',
                        choices=['soft', 'deepest', 'uniform', 'fixed', 'attention', 'mlp'],
                        help='HDTA fusion strategy')
    parser.add_argument('--hdta_tau', type=float, default=3.0,
                        help='HDTA init temperature (larger=more biased to deepest)')
    parser.add_argument('--no_cpr', action='store_true',
                        help='disable CPR (PRN training auxiliary)')
    parser.add_argument('--levels', type=str, default='6,12,18,24',
                        help='comma-separated layer indices for multi-scale features')

    args = parser.parse_args()
    args.levels = [int(x) for x in args.levels.split(',')]
    # ========================================================
    setup_seed(args.seed)
    # check save_path and setting logger
    os.makedirs(args.save_path, exist_ok=True)
    logger = logging.getLogger(__name__)
    logging.basicConfig(
        filename=os.path.join(args.save_path, "train.log"),
        encoding="utf-8",
        level=logging.INFO,
    )
    logger.info("args: %s", vars(args))
    # set device
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    # ========================================================
    # load model
    # setup image feature extractor after surgery
    clip_surgery = create_model(
        model_name=args.model_name,
        img_size=args.img_size,
        device=device,
        pretrained="openai",
        require_pretrained=True,
    )
    clip_surgery.eval()
    clip_surgery.visual.DAPM_replace(DPAM_layer=args.surgery_until_layer)
    # set up model for training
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
    # --- IRA: upgrade Residual Adapter to GIB-Adapter (no-op if --use_gib is False) ---
    if args.use_gib:
        upgrade_aa_adapter_to_gib(
            model,
            original_adapter_class_name=args.aa_adapter_cls_name,
            d_hidden_inv=args.gib_rank,
            lam=args.gib_lam,
        )
    # set optimizer
    text_optimizer = torch.optim.Adam(
        model.text_adapter.parameters(),
        lr=args.text_lr,
        betas=(0.5, 0.999),
    )
    image_params = list(model.image_adapter.parameters()) + [model.det_scale_logits]
    if hasattr(model, 'pixel_refine'):
        image_params += list(model.pixel_refine.parameters())
    if hasattr(model, 'hdta_query'):
        image_params += [model.hdta_query]
    if hasattr(model, 'hdta_mlp'):
        image_params += list(model.hdta_mlp.parameters())
    image_optimizer = torch.optim.Adam(
        image_params,
        lr=args.image_lr,
        betas=(0.5, 0.999),
    )
    # text_scheduler = MultiStepLR(text_optimizer, milestones=[400], gamma=0.1)
    image_scheduler = MultiStepLR(image_optimizer, milestones=[16000, 32000], gamma=0.5)
    # ========================================================
    # load checkpoints if exists
    text_file = glob(args.save_path + "/text_adapter.pth")
    if len(text_file) > 0:
        checkpoint = torch.load(text_file[0])
        exact = _load_adapter_ckpt(model.text_adapter, checkpoint["text_adapter"])
        if exact:
            text_optimizer.load_state_dict(checkpoint["text_optimizer"])
            text_start_epoch = checkpoint["epoch"]
            adapt_text = not (text_start_epoch == (args.text_epoch - 1))
        else:
            print("[GIB] old-format text checkpoint remapped; starting text adapter from epoch 0")
            text_start_epoch = 0
            adapt_text = True
    elif args.text_epoch == 0:
        adapt_text = False
    else:
        text_start_epoch = 0
        adapt_text = True  # check if text adapter is loaded
    file = glob(args.save_path + "/image_adapter.pth")
    if len(file) > 0:
        checkpoint = torch.load(file[0])
        exact = _load_adapter_ckpt(model.image_adapter, checkpoint["image_adapter"])
        if exact:
            image_start_epoch = checkpoint["epoch"]
            image_optimizer.load_state_dict(checkpoint["image_optimizer"])
        else:
            print("[GIB] old-format image checkpoint remapped; starting image adapter from epoch 0")
            image_start_epoch = 0
        if "det_scale_logits" in checkpoint and hasattr(model, 'det_scale_logits'):
            model.det_scale_logits.data.copy_(checkpoint["det_scale_logits"])
        if "hdta_query" in checkpoint and hasattr(model, 'hdta_query'):
            model.hdta_query.data.copy_(checkpoint["hdta_query"].to(model.hdta_query.device))
        if "hdta_mlp" in checkpoint and hasattr(model, 'hdta_mlp'):
            model.hdta_mlp.load_state_dict(checkpoint["hdta_mlp"], strict=False)
    else:
        image_start_epoch = 0
    # ========================================================
    # load dataset
    if args.training_mode == "full_shot":
        args.shot = -1
    kwargs = {"num_workers": 4, "pin_memory": True} if use_cuda else {}
    logger.info("loading dataset ...")
    text_dataset, image_dataset = get_dataset(
        args.dataset,
        args.img_size,
        args.training_mode,
        args.shot,
        "train",
        logger,
    )
    text_dataloader = torch.utils.data.DataLoader(
        text_dataset, batch_size=args.text_batch_size, shuffle=True, **kwargs
    )
    logger.info("loading image adaptation dataset ...")
    image_dataloader = torch.utils.data.DataLoader(
        image_dataset, batch_size=args.image_batch_size, shuffle=True, **kwargs
    )
    # ========================================================
    # training
    if adapt_text:
        model = train_text_adapter(
            adapted_model=model,
            clip_surgery=clip_surgery,
            text_norm_weight=args.text_norm_weight,
            train_loader=text_dataloader,
            optimizer=text_optimizer,
            # scheduler=text_scheduler,
            device=device,
            start_epoch=text_start_epoch,
            dataset_name=args.dataset,
            save_path=args.save_path,
            text_epoch=args.text_epoch,
            img_size=args.img_size,
            logger=logger,
            args=args,
        )
    del text_dataloader, text_dataset, clip_surgery, text_optimizer
    torch.cuda.empty_cache()
    with torch.no_grad():
        if args.text_epoch == 0:
            text_embeddings = get_adapted_text_embedding(
                clip_model, args.dataset, device
            )
        else:
            text_embeddings = get_adapted_text_embedding(model, args.dataset, device)
    model = train_image_adapter(
        model=model,
        text_embeddings=text_embeddings,
        image_epoch=args.image_epoch,
        train_loader=image_dataloader,
        optimizer=image_optimizer,
        scheduler=image_scheduler,
        device=device,
        start_epoch=image_start_epoch,
        save_path=args.save_path,
        img_size=args.img_size,
        logger=logger,
        args=args,
    )


if __name__ == "__main__":
    main()
