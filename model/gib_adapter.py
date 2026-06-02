"""
model/gib_adapter.py
====================
Gated Invariance Branch (GIB) Adapter

适配 HiD-CLIP 的 SimpleAdapter (单层 Linear + LeakyReLU) 与 bottleneck Adapter 两种结构.

退化性保证:
  * use_inv_branch=False 或 lam=0 时, 严格等价于原 HiD-CLIP SimpleAdapter
  * 主支路权重从原 Adapter 完整复制, 不变支路初始化输出为 0

参数分组 (用于给 optimizer 设置不同学习率或冻结):
  * main_params(): fc_main 或 W_down/W_up
  * inv_params():  V_down, V_up, gate_proj
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class GIBAdapter(nn.Module):
    """
    支持两种主支路模式:
      - bottleneck=False (默认): 单层 Linear + act, 与 SimpleAdapter 结构一致
      - bottleneck=True:  W_down → act → W_up, 与 ResidualAdapter 等 bottleneck 结构一致

    skip_residual 控制是否在 forward 中加内部残差:
      - True  (默认): 输出 = main(h) [+ inv(h)], 与 SimpleAdapter 一致 (外部做插值)
      - False: 输出 = h + main(h) [+ inv(h)], 与 ResidualAdapter 一致
    """

    def __init__(
        self,
        d_model: int,
        d_hidden_main: int = None,
        d_hidden_inv: int = 8,
        lam: float = 0.5,
        use_inv_branch: bool = True,
        bottleneck: bool = False,
        skip_residual: bool = True,
        use_bias_main: bool = False,
        act: str = "leaky_relu",
        init_scale: float = 0.02,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_hidden_main = d_hidden_main
        self.d_hidden_inv = d_hidden_inv
        self.lam = lam
        self.use_inv_branch = use_inv_branch
        self.bottleneck = bottleneck
        self.skip_residual = skip_residual

        # ---- 主支路 ----
        if bottleneck:
            assert d_hidden_main is not None, "bottleneck mode requires d_hidden_main"
            self.W_down = nn.Linear(d_model, d_hidden_main, bias=True)
            self.W_up   = nn.Linear(d_hidden_main, d_model, bias=True)
        else:
            self.fc_main = nn.Linear(d_model, d_model, bias=use_bias_main)

        # ---- 不变支路 (低秩) ----
        self.V_down = nn.Linear(d_model, d_hidden_inv, bias=True)
        self.V_up   = nn.Linear(d_hidden_inv, d_model, bias=True)

        # ---- 门控 (per-token 标量) ----
        self.gate_proj = nn.Linear(d_model, 1, bias=True)

        # ---- 激活 ----
        act_map = {
            "leaky_relu": nn.LeakyReLU(),
            "gelu": nn.GELU(),
            "relu": nn.ReLU(),
        }
        if act not in act_map:
            raise ValueError(f"unknown act: {act}, choose from {list(act_map.keys())}")
        self.act = act_map[act]

        self._init_weights(init_scale)

    def _init_weights(self, s: float):
        # 不变支路 + 门控: 小随机初始化, up 层置零 → 初始输出 ≈ 0
        for m in [self.V_down, self.V_up, self.gate_proj]:
            nn.init.normal_(m.weight, std=s)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        nn.init.zeros_(self.V_up.weight)

        # 主支路: bottleneck 模式下也做类似初始化 (会被权重复制覆盖)
        if self.bottleneck:
            for m in [self.W_down, self.W_up]:
                nn.init.normal_(m.weight, std=s)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            nn.init.zeros_(self.W_up.weight)
        # 单层模式: fc_main 的权重会被原 SimpleAdapter 权重覆盖, 不需特殊初始化

    def forward(self, h: torch.Tensor, return_branches: bool = False):
        # 主支路
        if self.bottleneck:
            h_main = self.W_up(self.act(self.W_down(h)))
        else:
            h_main = self.act(self.fc_main(h))

        # 不变支路
        if self.use_inv_branch:
            h_inv = self.V_up(self.act(self.V_down(h)))
            g = torch.sigmoid(self.gate_proj(h))
            if self.skip_residual:
                h_out = h_main + self.lam * g * h_inv
            else:
                h_out = h + h_main + self.lam * g * h_inv
        else:
            h_inv, g = None, None
            if self.skip_residual:
                h_out = h_main
            else:
                h_out = h + h_main

        if return_branches:
            return h_out, {"h_main": h_main, "h_inv": h_inv, "gate": g}
        return h_out

    def main_params(self):
        if self.bottleneck:
            return list(self.W_down.parameters()) + list(self.W_up.parameters())
        return list(self.fc_main.parameters())

    def inv_params(self):
        return (list(self.V_down.parameters()) +
                list(self.V_up.parameters()) +
                list(self.gate_proj.parameters()))

    def extra_repr(self) -> str:
        return (f"d_model={self.d_model}, d_hidden_main={self.d_hidden_main}, "
                f"d_hidden_inv={self.d_hidden_inv}, lam={self.lam}, "
                f"bottleneck={self.bottleneck}, skip_residual={self.skip_residual}")


# ============================================================
# 替换辅助: 把 HiD-CLIP 原 Adapter 就地替换成 GIBAdapter
# ============================================================
def upgrade_aa_adapter_to_gib(
    model: nn.Module,
    original_adapter_class_name: str = "SimpleAdapter",
    d_hidden_inv: int = 8,
    lam: float = 0.5,
    use_inv_branch: bool = True,
):
    replaced = 0
    for parent_name, parent in model.named_modules():
        for child_name, child in list(parent.named_children()):
            if type(child).__name__ == original_adapter_class_name:
                d_model, d_hidden_main, use_bias, is_bottleneck, act_name = \
                    _infer_adapter_dims(child)
                new_mod = GIBAdapter(
                    d_model=d_model,
                    d_hidden_main=d_hidden_main,
                    d_hidden_inv=d_hidden_inv,
                    lam=lam,
                    use_inv_branch=use_inv_branch,
                    bottleneck=is_bottleneck,
                    skip_residual=True,
                    use_bias_main=use_bias,
                    act=act_name,
                )
                _copy_main_branch_weights(child, new_mod)
                new_mod = new_mod.to(next(child.parameters()).device)
                setattr(parent, child_name, new_mod)
                replaced += 1
    print(f"[GIB] replaced {replaced} {original_adapter_class_name} modules with GIBAdapter")
    return replaced


def _infer_adapter_dims(old_adapter):
    """
    从旧 Adapter 推断维度和结构.
    返回: (d_model, d_hidden_main, use_bias, is_bottleneck, act_name)
    """
    linears = [m for m in old_adapter.modules() if isinstance(m, nn.Linear)]
    if len(linears) == 0:
        raise ValueError(f"no Linear layers found in {type(old_adapter).__name__}")

    # 检测激活函数类型
    act_name = "leaky_relu"
    for m in old_adapter.modules():
        if isinstance(m, nn.LeakyReLU):
            act_name = "leaky_relu"; break
        elif isinstance(m, nn.GELU):
            act_name = "gelu"; break
        elif isinstance(m, nn.ReLU):
            act_name = "relu"; break

    if len(linears) == 1:
        linear = linears[0]
        return linear.in_features, None, (linear.bias is not None), False, act_name
    else:
        sorted_linears = sorted(linears, key=lambda m: -m.in_features)
        down = sorted_linears[0]
        return down.in_features, down.out_features, (down.bias is not None), True, act_name


def _copy_main_branch_weights(old_adapter, new_gib: "GIBAdapter"):
    """
    把旧 Adapter 的 Linear 权重复制到 GIBAdapter 主支路.
    """
    linears = sorted(
        [m for m in old_adapter.modules() if isinstance(m, nn.Linear)],
        key=lambda m: -m.in_features,
    )

    if not new_gib.bottleneck and len(linears) >= 1:
        old_linear = linears[0]
        if old_linear.weight.shape == new_gib.fc_main.weight.shape:
            with torch.no_grad():
                new_gib.fc_main.weight.copy_(old_linear.weight)
                if old_linear.bias is not None and new_gib.fc_main.bias is not None:
                    new_gib.fc_main.bias.copy_(old_linear.bias)

    elif new_gib.bottleneck and len(linears) >= 2:
        down, up = linears[0], linears[1]
        if (down.weight.shape == new_gib.W_down.weight.shape and
            up.weight.shape   == new_gib.W_up.weight.shape):
            with torch.no_grad():
                new_gib.W_down.weight.copy_(down.weight)
                new_gib.W_up.weight.copy_(up.weight)
                if down.bias is not None and new_gib.W_down.bias is not None:
                    new_gib.W_down.bias.copy_(down.bias)
                if up.bias is not None and new_gib.W_up.bias is not None:
                    new_gib.W_up.bias.copy_(up.bias)


# ============================================================
# Self-test
# ============================================================
if __name__ == "__main__":
    # --- Test 1: 单层模式 (SimpleAdapter 替换) ---
    B, N, D = 2, 16, 1024
    a = GIBAdapter(d_model=D, d_hidden_inv=8, bottleneck=False,
                   skip_residual=True, use_bias_main=False, act="leaky_relu")
    h = torch.randn(B, N, D)
    out = a(h)
    assert out.shape == (B, N, D)
    print(f"[Test1] single-linear mode shape OK: {tuple(out.shape)}")

    # 退化性: inv branch off -> 纯 LeakyReLU(Linear(h))
    a.use_inv_branch = False
    out_base = a(h)
    expected = nn.LeakyReLU()(a.fc_main(h))
    assert torch.allclose(out_base, expected, atol=1e-6)
    print("[Test2] degradation: inv_branch=False == LeakyReLU(Linear(h)) ✓")

    # 参数组
    a.use_inv_branch = True
    main_p = list(a.main_params())
    inv_p = list(a.inv_params())
    assert len(main_p) == 1  # fc_main.weight (no bias)
    assert len(inv_p) == 6   # V_down.w/b, V_up.w/b, gate.w/b
    print(f"[Test3] param groups: main={len(main_p)}, inv={len(inv_p)} ✓")

    # 梯度流
    out = a(h).sum()
    out.backward()
    for p in a.parameters():
        assert p.grad is not None
    print("[Test4] gradient flow OK ✓")

    # --- Test 5: 模拟 SimpleAdapter 替换 ---
    from model.adapter_modules import SimpleAdapter
    sa = SimpleAdapter(1024, 1024)
    d_model, d_hidden, use_bias, is_bn, act_n = _infer_adapter_dims(sa)
    assert d_model == 1024 and d_hidden is None and not is_bn and not use_bias
    assert act_n == "leaky_relu"
    print(f"[Test5] infer SimpleAdapter dims: d_model={d_model}, bottleneck={is_bn}, act={act_n} ✓")

    gib = GIBAdapter(d_model=d_model, d_hidden_inv=8, bottleneck=is_bn,
                     use_bias_main=use_bias, act=act_n)
    _copy_main_branch_weights(sa, gib)
    assert torch.equal(gib.fc_main.weight, sa.fc[0].weight)
    print("[Test6] weight copy from SimpleAdapter ✓")

    # --- Test 7: bottleneck 模式 (兼容性) ---
    a2 = GIBAdapter(d_model=768, d_hidden_main=64, d_hidden_inv=8,
                    bottleneck=True, skip_residual=False, act="gelu")
    h2 = torch.randn(2, 16, 768)
    out2 = a2(h2)
    assert out2.shape == h2.shape
    print(f"[Test7] bottleneck mode shape OK ✓")

    print("\nGIBAdapter all self-tests passed")
