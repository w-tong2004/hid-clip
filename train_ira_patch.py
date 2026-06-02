"""
train_ira_patch.py
==================
对 HiD-CLIP 原 train.py 的最小侵入性补丁 (与 GIB-Adapter 联动版)

==== 在原 train.py 里做的修改 (共 4 处, 每处 1-5 行) ====

[1] 顶部 import:
    from model.ira_head    import IRAHead
    from model.gib_adapter import upgrade_aa_adapter_to_gib
    from train_ira_patch   import compute_ira_loss

[2] argparse 追加:
    parser.add_argument('--use_ira',      action='store_true')
    parser.add_argument('--use_gib',      action='store_true',
                        help='upgrade HiD-CLIP Adapter to GIB-Adapter')
    parser.add_argument('--ira_K',        type=int,   default=3)
    parser.add_argument('--ira_tau_inv',  type=float, default=1.0)
    parser.add_argument('--ira_tau_ort',  type=float, default=0.1)
    parser.add_argument('--ira_weight',   type=float, default=0.5)
    parser.add_argument('--gib_rank',     type=int,   default=8)
    parser.add_argument('--gib_lam',      type=float, default=0.5)
    parser.add_argument('--aa_adapter_cls_name', type=str,
                        default='ResidualAdapter',
                        help='exact class name of Adapter in HiD-CLIP code')

[3] 模型构造完成后, 升级 Adapter:
    if args.use_gib:
        upgrade_aa_adapter_to_gib(
            model,
            original_adapter_class_name=args.aa_adapter_cls_name,
            d_hidden_inv=args.gib_rank, lam=args.gib_lam,
        )

[4] Stage-1 训练循环, 在原 loss 汇总处加入:
    if args.use_ira:
        ira_loss, ira_log = compute_ira_loss(
            model=model, tokenizer=tokenizer,
            class_names=train_class_names, all_classes=train_class_names,
            device=device, K=args.ira_K,
            tau_inv=args.ira_tau_inv, tau_ortho=args.ira_tau_ort,
        )
        total_loss = total_loss + args.ira_weight * ira_loss

==== 完整训练命令示例 ====

# 完整版 (GIB + IRA)
python train.py --shot 0 --save_path ./runs/full \
    --use_ira --use_gib \
    --ira_K 3 --ira_weight 0.5 \
    --gib_rank 8 --gib_lam 0.5

# 消融 A: 只加 IRA loss, 不改 Adapter
python train.py --shot 0 --save_path ./runs/ira_only --use_ira

# 消融 B: 只改 Adapter 结构, 不加 IRA loss (看结构本身是否涨点)
python train.py --shot 0 --save_path ./runs/gib_only --use_gib

# 消融 C: 纯 baseline
python train.py --shot 0 --save_path ./runs/baseline
"""
import torch
import torch.nn.functional as F
from typing import List, Optional, Callable

from model.ira_head import IRAHead


def build_ira_head(
    tokenizer: Callable,
    text_encode_fn: Callable,
    K: int = 3,
    feat_dim: int = 768,
    tau_inv: float = 1.0,
    tau_ortho: float = 0.1,
) -> IRAHead:
    return IRAHead(
        tokenizer=tokenizer,
        text_encode_fn=text_encode_fn,
        K=K,
        feat_dim=feat_dim,
        tau_inv=tau_inv,
        tau_ortho=tau_ortho,
    )


def compute_ira_loss(
    model,
    tokenizer: Callable,
    class_names: List[str],
    all_classes: List[str],
    device,
    K: int = 3,
    tau_inv: float = 1.0,
    tau_ortho: float = 0.1,
    text_encode_fn: Optional[Callable] = None,
):
    """
    构造三组 anchors, 计算 invariance loss, 梯度通过 text encoder (+ GIB 不变支路)
    自动回传.

    返回:
        total_loss (scalar tensor), log_dict
    """
    if text_encode_fn is None:
        assert hasattr(model, "encode_text_with_adapter") or hasattr(model, "encode_text"), \
            "pass text_encode_fn explicitly if HiD-CLIP uses a different API"
        text_encode_fn = getattr(
            model, "encode_text_with_adapter",
            getattr(model, "encode_text", None),
        )

    head = IRAHead(
        tokenizer=tokenizer,
        text_encode_fn=text_encode_fn,
        K=K,
        tau_inv=tau_inv,
        tau_ortho=tau_ortho,
    )

    anchors = head.build_anchors(class_names, all_classes, device=device)
    loss, log = IRAHead.invariance_loss(
        abn_main = anchors["abn_main"],
        abn_cf   = anchors["abn_cf"],
        nor      = anchors["normal"],
        tau_inv  = tau_inv,
        tau_ortho= tau_ortho,
    )
    return loss, log


def get_ira_param_groups(model, lr_main: float, lr_inv: float):
    """
    (可选) 给主支路和不变支路设置不同学习率.
    用法:
        groups = get_ira_param_groups(model, lr_main=1e-4, lr_inv=3e-4)
        optimizer = torch.optim.AdamW(groups)

    需要 HiD-CLIP 的 Adapter 已被 upgrade_aa_adapter_to_gib 升级.
    """
    from model.gib_adapter import GIBAdapter

    main_params, inv_params, others = [], [], []
    seen_ids = set()

    for m in model.modules():
        if isinstance(m, GIBAdapter):
            for p in m.main_params():
                if id(p) not in seen_ids:
                    main_params.append(p); seen_ids.add(id(p))
            for p in m.inv_params():
                if id(p) not in seen_ids:
                    inv_params.append(p); seen_ids.add(id(p))

    for p in model.parameters():
        if p.requires_grad and id(p) not in seen_ids:
            others.append(p); seen_ids.add(id(p))

    groups = [
        {"params": main_params, "lr": lr_main, "name": "gib_main"},
        {"params": inv_params,  "lr": lr_inv,  "name": "gib_inv"},
        {"params": others,      "lr": lr_main, "name": "others"},
    ]
    groups = [g for g in groups if len(g["params"]) > 0]
    return groups


if __name__ == "__main__":
    import ast
    ast.parse(open(__file__).read())
    print("train_ira_patch.py AST OK")