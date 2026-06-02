"""
model/ira_head.py
=================
Invariance-Regularized Anchor (IRA) Head

封装三个核心操作:
  1) encode_anchors     : 把 normal / abn_main / abn_cf prompts 编码成 anchor 张量
  2) invariance_loss    : 跨条件方向一致性 + normal/abnormal 正交性
  3) debias_anchors     : 推理时的闭式去偏投影 (DAR)

设计原则:
  * 不改动 HiD-CLIP 的 CLIP backbone 与 Residual Adapter
  * text encoder 外部传入 (与 HiD-CLIP 的 encode_text_with_adapter 接口一致即可)
  * 全部操作支持 batched class, 一次 forward 出多类 anchor
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Callable

from .ira_prompts import build_all_prompts_for_class


class IRAHead(nn.Module):
    """
    用法 (在训练/测试循环外, 按一次 epoch 或一次推理构造):
        head = IRAHead(tokenizer=..., text_encode_fn=..., K=3)
        anchors = head.build_anchors(class_names, all_classes, device)
        # anchors: dict with keys 'normal' [C,D], 'abn_main' [C,D], 'abn_cf' [C,K,D]
    """

    def __init__(
        self,
        tokenizer: Callable,
        text_encode_fn: Callable,   # 输入 token_ids -> 返回 text embedding [N, D]
        K: int = 3,
        feat_dim: int = 768,
        tau_inv: float = 1.0,       # invariance 项权重
        tau_ortho: float = 0.1,     # 正交项权重
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.text_encode_fn = text_encode_fn
        self.K = K
        self.D = feat_dim
        self.tau_inv = tau_inv
        self.tau_ortho = tau_ortho

    # -------------------------------------------------------
    # 1) Anchor construction
    # -------------------------------------------------------
    def _encode_group(self, prompts: List[str], device) -> torch.Tensor:
        """
        把一组 prompts 编码成一个 anchor:
          token -> text_encode_fn -> L2-normalize -> 平均 -> L2-normalize
        返回: [D]
        """
        # tokenizer 输出的张量形状取决于具体实现, 统一假设是 [N_prompts, L]
        tokens = self.tokenizer(prompts).to(device)
        feats = self.text_encode_fn(tokens)                  # [N_prompts, D]
        feats = F.normalize(feats, dim=-1)
        anchor = feats.mean(dim=0)                           # [D]
        anchor = F.normalize(anchor, dim=-1)
        return anchor

    def build_anchors(
        self,
        class_names: List[str],
        all_classes: List[str],
        device,
    ) -> dict:
        """
        class_names: 本 batch/本次构造涉及的类 (可以等于 all_classes)
        all_classes: 完整训练类池, 用于采样反事实 source

        返回 dict:
            normal   : [C, D]
            abn_main : [C, D]
            abn_cf   : [C, K, D]
        """
        nor_list, main_list, cf_list = [], [], []
        for cls in class_names:
            others = [c for c in all_classes if c != cls]
            n_p, m_p, cf_p = build_all_prompts_for_class(cls, others, K=self.K)

            nor_list.append(self._encode_group(n_p, device))           # [D]
            main_list.append(self._encode_group(m_p, device))          # [D]

            cf_group = []
            for cond_prompts in cf_p:                                   # 每个条件 len = Tm_cf
                cf_group.append(self._encode_group(cond_prompts, device))   # [D]
            cf_list.append(torch.stack(cf_group, dim=0))               # [K, D]

        return {
            "normal":   torch.stack(nor_list,  dim=0),                 # [C, D]
            "abn_main": torch.stack(main_list, dim=0),                 # [C, D]
            "abn_cf":   torch.stack(cf_list,   dim=0),                 # [C, K, D]
        }

    # -------------------------------------------------------
    # 2) Invariance-Consistency Regularization
    # -------------------------------------------------------
    @staticmethod
    def invariance_loss(
        abn_main: torch.Tensor,    # [C, D]
        abn_cf:   torch.Tensor,    # [C, K, D]
        nor:      torch.Tensor,    # [C, D]
        tau_inv:  float = 1.0,
        tau_ortho: float = 0.1,
    ) -> Tuple[torch.Tensor, dict]:
        """
        L_inv   = mean_{c,k} (1 - cos(abn_main[c], abn_cf[c,k]))
        L_ortho = mean_c <nor[c], abn_main[c]>^2
        total   = tau_inv * L_inv + tau_ortho * L_ortho

        所有输入张量假设已经 L2-normalized.
        """
        # 形状保险
        assert abn_main.dim() == 2 and nor.dim() == 2, \
            f"abn_main/nor must be [C,D], got {abn_main.shape}, {nor.shape}"
        assert abn_cf.dim() == 3 and abn_cf.size(0) == abn_main.size(0), \
            f"abn_cf must be [C,K,D], got {abn_cf.shape}"

        # 归一化兜底(万一上游忘了)
        abn_main = F.normalize(abn_main, dim=-1)
        abn_cf   = F.normalize(abn_cf,   dim=-1)
        nor      = F.normalize(nor,      dim=-1)

        cos_mk = torch.einsum('cd,ckd->ck', abn_main, abn_cf)          # [C, K]
        L_inv = (1.0 - cos_mk).mean()

        dot_na = torch.einsum('cd,cd->c', nor, abn_main)               # [C]
        L_ortho = (dot_na ** 2).mean()

        total = tau_inv * L_inv + tau_ortho * L_ortho
        log = {
            "L_inv":   L_inv.detach(),
            "L_ortho": L_ortho.detach(),
            "L_total": total.detach(),
        }
        return total, log

    # -------------------------------------------------------
    # 3) Debiased Anchor Reweighting (inference)
    # -------------------------------------------------------
    @staticmethod
    @torch.no_grad()
    def debias_anchors(
        abn_main: torch.Tensor,   # [C, D]
        abn_cf:   torch.Tensor,   # [C, K, D]
        alpha: float = 1.0,       # 去偏强度, 1.0 = full projection removal
    ) -> torch.Tensor:
        """
        将反事实条件下的"共性方向"视为伪相关分量, 从 abn_main 中剔除:
            mean_cf = normalize(mean_k abn_cf[:,k,:])
            proj    = <abn_main, mean_cf> * mean_cf
            debias  = normalize(abn_main - alpha * proj)

        返回: [C, D]
        """
        abn_cf_mean = F.normalize(abn_cf.mean(dim=1), dim=-1)           # [C, D]
        coef = torch.einsum('cd,cd->c', abn_main, abn_cf_mean)          # [C]
        proj = coef.unsqueeze(-1) * abn_cf_mean                         # [C, D]
        debiased = abn_main - alpha * proj
        debiased = F.normalize(debiased, dim=-1)                        # [C, D]
        return debiased


# ---------------- shape-only self-test (no CLIP required) ----------------
if __name__ == "__main__":
    torch.manual_seed(0)
    C, K, D = 5, 3, 64

    abn_main = F.normalize(torch.randn(C, D), dim=-1)
    abn_cf   = F.normalize(torch.randn(C, K, D), dim=-1)
    nor      = F.normalize(torch.randn(C, D), dim=-1)

    # invariance loss
    loss, log = IRAHead.invariance_loss(abn_main, abn_cf, nor)
    print("invariance loss ok:", float(loss), log)
    assert loss.requires_grad is False  # 输入 leaf 是 detached random

    # 重新带梯度
    abn_main_p = torch.randn(C, D, requires_grad=True)
    abn_cf_p   = torch.randn(C, K, D, requires_grad=True)
    nor_p      = torch.randn(C, D, requires_grad=True)
    loss2, _   = IRAHead.invariance_loss(abn_main_p, abn_cf_p, nor_p)
    loss2.backward()
    assert abn_main_p.grad is not None and abn_cf_p.grad is not None and nor_p.grad is not None
    print("grad flow ok, main grad norm =", float(abn_main_p.grad.norm()))

    # debias
    deb = IRAHead.debias_anchors(abn_main, abn_cf)
    assert deb.shape == (C, D)
    # 去偏后应与 mean_cf 正交
    mean_cf = F.normalize(abn_cf.mean(dim=1), dim=-1)
    dots = torch.einsum('cd,cd->c', deb, mean_cf).abs().max().item()
    print(f"debias ok, max |<deb, mean_cf>| = {dots:.2e}")
    assert dots < 1e-5

    print("IRAHead self-test passed")