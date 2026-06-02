"""
test_ira_patch.py  (ESC-enabled version)
========================================
对 HiD-CLIP 原 test.py 的最小侵入性补丁.

核心变化:
  - 原 DAR (一阶投影) 升级为 ESC (Energy-based Subspace Calibration)
  - ESC = EAC(能量加权中心) + OPSD(子空间投影)
  - 保持 β=0, r=1 时退化到原 DAR 行为 (mean cosine ~0.99)

==== 在 HiD-CLIP 原 test.py 里做的修改 ====

[1] 顶部 import:
    from model.ira_head          import IRAHead
    from model.gib_adapter       import upgrade_aa_adapter_to_gib
    from model.esc_calibration   import ESCCalibrator
    from test_ira_patch          import build_calibrated_anchors

[2] argparse 追加:
    parser.add_argument('--use_ira',   action='store_true')
    parser.add_argument('--use_gib',   action='store_true')
    parser.add_argument('--ira_K',     type=int,   default=3)
    parser.add_argument('--esc_beta',  type=float, default=5.0,
                        help='energy sharpness for EAC')
    parser.add_argument('--esc_r',     type=int,   default=2,
                        help='subspace rank for OPSD; r=1 mimics original DAR')

[3] 模型加载后 (如果训练用了 GIB):
    if args.use_gib:
        upgrade_aa_adapter_to_gib(model, ...)
        # 然后再 load_state_dict

[4] 构造 text anchors 后, 打分前:
    if args.use_ira:
        anchors = build_calibrated_anchors(
            model=model, tokenizer=tokenizer,
            class_names=test_class_names,
            all_classes=train_class_names,
            device=device,
            K=args.ira_K,
            beta=args.esc_beta,
            r=args.esc_r,
        )
        # 使用 anchors['normal'] 与 anchors['abn_main'] (已 ESC-debiased) 打分
"""
import torch
import torch.nn.functional as F
from typing import List, Callable, Optional

from model.ira_head        import IRAHead
from model.esc_calibration import ESCCalibrator


@torch.no_grad()
def build_calibrated_anchors(
    model,
    tokenizer: Callable,
    class_names: List[str],
    all_classes: List[str],
    device,
    K: int = 3,
    beta: float = 5.0,
    r: int = 2,
    text_encode_fn: Optional[Callable] = None,
):
    """
    构造经过 ESC 校准的测试时 anchors.

    返回 dict:
        normal    : [C, D]   normal anchors (已 L2-normalized)
        abn_main  : [C, D]   ESC-calibrated abnormal anchors (用于打分)
        abn_raw   : [C, D]   未校准的原始 abn_main (用于消融对比)
        abn_cf    : [C, K, D] 反事实 anchors (L2-normalized)
    """
    if text_encode_fn is None:
        text_encode_fn = getattr(
            model, "encode_text_with_adapter",
            getattr(model, "encode_text", None),
        )
        assert text_encode_fn is not None, \
            "please pass text_encode_fn explicitly"

    # 1) 构造原始三组 anchors (与训练时同接口)
    head = IRAHead(
        tokenizer=tokenizer,
        text_encode_fn=text_encode_fn,
        K=K,
    )
    anchors = head.build_anchors(class_names, all_classes, device=device)

    # 2) ESC 校准
    esc = ESCCalibrator(beta=beta, r=r)
    abn_calibrated = esc(
        abn_main=anchors["abn_main"],
        abn_cf  =anchors["abn_cf"],
    )

    return {
        "normal":   F.normalize(anchors["normal"],   dim=-1),
        "abn_main": abn_calibrated,
        "abn_raw":  F.normalize(anchors["abn_main"], dim=-1),
        "abn_cf":   F.normalize(anchors["abn_cf"],   dim=-1),
    }


# 兼容别名 (旧代码调用路径)
build_debiased_anchors = build_calibrated_anchors


if __name__ == "__main__":
    import ast
    ast.parse(open(__file__).read())
    print("test_ira_patch.py AST OK")