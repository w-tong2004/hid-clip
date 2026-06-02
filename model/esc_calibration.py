"""
model/esc_calibration.py
========================
Energy-based Subspace Calibration (ESC)

ESC 替代原 DAR,包含两个改进:
  (A) Energy-based Anchor Calibration (EAC):
      基于能量的反事实加权,与主 anchor 越"共振"的反事实权重越大,
      形成更精准的伪相关中心估计。
  (B) Orthogonal Prompt Subspace Decomposition (OPSD):
      将伪相关视为**子空间**而非单向量,用 SVD 提取前 r 个主变化方向,
      一次性投影去除。r=1 时退化为一阶投影;r>1 时捕捉高阶伪相关。

数学定义:
    w_k     = softmax(β · <t_c^{a,0}, t_c^{a,k}>)      # 能量权重
    center  = normalize(Σ_k w_k · t_c^{a,k})            # 能量加权中心
    M_c     = [t_c^{a,k} - center]_{k=1..K}            # 残差矩阵 [K, D]
    U_c^r   = top-r right singular vectors of M_c       # 伪相关子空间 [D, r]
    debiased = normalize(t_c^{a,0} - U_c^r (U_c^r)^T t_c^{a,0})

退化性:
    β=0, r=1 时与原 DAR 数值接近 (mean cosine ~0.99)
    子空间奇异值过小时 (反事实退化情形) 跳过投影,返回原 anchor

接口与原 DAR 兼容:
    esc_calibrate(abn_main, abn_cf, beta=5.0, r=2)
        对应原
    debias_anchors(abn_main, abn_cf, alpha=1.0)
"""
import torch
import torch.nn.functional as F
from typing import Optional, Tuple


class ESCCalibrator:
    """
    Inference-time module. 纯闭式操作, 无可学习参数, 可作为 plug-in.
    """

    def __init__(
        self,
        beta: float = 5.0,
        r: int = 2,
        sv_threshold: float = 1e-6,
    ):
        """
        Args:
            beta: energy sharpness. β=0 → uniform weights; β=∞ → nearest.
            r:    subspace rank. r=1 → first-order; larger → multi-dim debias.
            sv_threshold: minimum singular value; below it we skip projection.
        """
        self.beta = beta
        self.r = r
        self.sv_threshold = sv_threshold

    # --------------------------------------------------------------
    @torch.no_grad()
    def __call__(
        self,
        abn_main: torch.Tensor,           # [C, D]
        abn_cf:   torch.Tensor,           # [C, K, D]
        return_debug: bool = False,
    ):
        """
        Returns:
            debiased: [C, D]  anchors after ESC
            (optional) debug dict with weights/center/subspace/proj
        """
        assert abn_main.dim() == 2 and abn_cf.dim() == 3
        assert abn_main.size(0) == abn_cf.size(0)
        assert abn_main.size(-1) == abn_cf.size(-1)

        abn_main = F.normalize(abn_main, dim=-1)
        abn_cf   = F.normalize(abn_cf,   dim=-1)
        C, K, D  = abn_cf.shape
        r_eff    = min(self.r, K)

        # ---- (A) EAC: energy-weighted center ----
        # energies[c, k] = <abn_main[c], abn_cf[c, k]>
        energies = torch.einsum('cd,ckd->ck', abn_main, abn_cf)    # [C, K]
        w = torch.softmax(self.beta * energies, dim=-1)             # [C, K]
        center = torch.einsum('ck,ckd->cd', w, abn_cf)              # [C, D]
        center = F.normalize(center, dim=-1)

        # ---- (B) OPSD: SVD-based subspace projection ----
        # Residual matrix M[c] = abn_cf[c] - center[c]
        M = abn_cf - center.unsqueeze(1)                            # [C, K, D]

        # Batched SVD: torch.linalg.svd supports batched input
        try:
            # full_matrices=False -> Vh is [C, min(K, D), D]
            _, S, Vh = torch.linalg.svd(M, full_matrices=False)
        except Exception as e:
            # 极少情况下 SVD 不收敛; fallback 到原 DAR
            mean_cf = F.normalize(abn_cf.mean(dim=1), dim=-1)
            proj = (abn_main * mean_cf).sum(-1, keepdim=True) * mean_cf
            return F.normalize(abn_main - proj, dim=-1)

        # Vh shape: [C, min(K, D), D]; 取前 r_eff 行, 转置得 [C, D, r_eff]
        U_sub = Vh[:, :r_eff, :].transpose(-1, -2).contiguous()     # [C, D, r_eff]

        # 有效子空间检测: 奇异值过小的类不做投影
        # S shape: [C, min(K, D)]
        if S.size(-1) >= r_eff:
            valid = S[:, r_eff - 1] >= self.sv_threshold            # [C] bool
        else:
            valid = torch.zeros(C, dtype=torch.bool, device=M.device)

        # 投影计算: proj[c] = U_sub[c] (U_sub[c]^T abn_main[c])
        coefs = torch.einsum('cdr,cd->cr', U_sub, abn_main)         # [C, r_eff]
        proj  = torch.einsum('cdr,cr->cd', U_sub, coefs)            # [C, D]

        # 对无效子空间的类, proj 置零 (退化为恒等)
        proj = proj * valid.unsqueeze(-1).float()

        debiased = F.normalize(abn_main - proj, dim=-1)             # [C, D]

        if return_debug:
            return debiased, {
                "weights":  w.detach(),
                "center":   center.detach(),
                "subspace": U_sub.detach(),
                "proj":     proj.detach(),
                "valid":    valid.detach(),
                "sing_vals": S.detach(),
            }
        return debiased


# --------------------------------------------------------------
# 便捷函数: 与原 DAR 的 debias_anchors 接口对齐
# --------------------------------------------------------------
@torch.no_grad()
def esc_calibrate(
    abn_main: torch.Tensor,
    abn_cf: torch.Tensor,
    beta: float = 5.0,
    r: int = 2,
    return_debug: bool = False,
):
    """与 IRAHead.debias_anchors 同接口, 可直接替换."""
    calibrator = ESCCalibrator(beta=beta, r=r)
    return calibrator(abn_main, abn_cf, return_debug=return_debug)


# --------------------------------------------------------------
# AST + self-test (可在有 torch 环境下运行)
# --------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(7)
    C, K, D = 5, 4, 64
    abn_main = torch.randn(C, D)
    abn_cf   = torch.randn(C, K, D)

    # Shape
    out = esc_calibrate(abn_main, abn_cf, beta=5.0, r=2)
    assert out.shape == (C, D)
    print(f"[Case1] shape {tuple(out.shape)}")

    # 正交性
    _, dbg = esc_calibrate(abn_main, abn_cf, beta=5.0, r=2, return_debug=True)
    U = dbg["subspace"]                                               # [C, D, r]
    resid = torch.einsum('cd,cdr->cr', out, U).abs().max().item()
    print(f"[Case3] max |<out, U_col>| = {resid:.2e}")
    assert resid < 1e-5

    # 退化情形
    identical = abn_main.unsqueeze(1).expand(-1, K, -1).contiguous()
    out_id = esc_calibrate(abn_main, identical, beta=5.0, r=2)
    cos = F.cosine_similarity(out_id, F.normalize(abn_main, dim=-1), dim=-1).mean().item()
    print(f"[Case6] identical CF: cos(out, main) = {cos:.4f}")
    assert cos > 0.99

    # 近似退化 β=0, r=1
    out_base = esc_calibrate(abn_main, abn_cf, beta=0.0, r=1)
    # 原 DAR
    mean_cf = F.normalize(abn_cf.mean(dim=1), dim=-1)
    coef = (F.normalize(abn_main, dim=-1) * mean_cf).sum(-1, keepdim=True)
    out_dar = F.normalize(F.normalize(abn_main, dim=-1) - coef * mean_cf, dim=-1)
    cos_base = F.cosine_similarity(out_base, out_dar, dim=-1).mean().item()
    print(f"[Case2] ESC(β=0,r=1) vs 原 DAR: mean cosine = {cos_base:.4f}")

    print("ESC PyTorch module self-test passed")