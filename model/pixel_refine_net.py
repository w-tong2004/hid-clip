"""
model/pixel_refine_net.py
=========================
Lightweight Pixel Refinement Network (PRN)

设计原则 (针对跨域泛化):
  1. 输入只用 text-image 相似度 (domain-agnostic), 不用原始图像特征
  2. 仅用 1x1 conv (per-pixel MLP), 不引入空间归纳偏置 → 不记忆特定纹理
  3. 残差连接: output = input + alpha * refinement, alpha 可学习初始化为 0
     → 训练初期等价于不加精炼, 安全保底
  4. 多尺度输入: 把 4 个层级的相似度作为 channel 输入, 让网络学习最优融合权重

输入:  4 个尺度的 text-image 相似度 [B, 4, H, H] (H = patch grid size, e.g. 37)
输出:  精炼后的 anomaly map [B, 1, H, H]

参数量: ~3K (极小, 几乎不增加显存)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PixelRefineNet(nn.Module):

    def __init__(self, num_scales=4, hidden_dim=16, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(num_scales, hidden_dim, kernel_size=1),
            nn.LeakyReLU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
            nn.LeakyReLU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(hidden_dim, 1, kernel_size=1),
        )
        self.alpha = nn.Parameter(torch.zeros(1))
        self._init_weights()

    def _init_weights(self):
        for m in self.net:
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.zeros_(self.net[-1].weight)
        if self.net[-1].bias is not None:
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, multi_scale_sim):
        """
        Args:
            multi_scale_sim: [B, num_scales, H, H]
                每个 channel 是一个尺度的 (abn_score - nor_score) 相似度图

        Returns:
            refined: [B, 1, H, H] 精炼后的 anomaly map
        """
        baseline = multi_scale_sim.mean(dim=1, keepdim=True)
        refinement = self.net(multi_scale_sim)
        refined = baseline + self.alpha * refinement
        return refined


def build_multiscale_sim_input(patch_features_list, text_embedding):
    """
    从多尺度 patch features 和 text embedding 构建 PRN 的输入.

    Args:
        patch_features_list: list of [B, L, D] tensors (from different layers)
        text_embedding: [D, 2] tensor (col0=normal, col1=abnormal)

    Returns:
        [B, num_scales, H, H] similarity difference maps
    """
    sim_maps = []
    for f in patch_features_list:
        B, L, D = f.shape
        H = int(L ** 0.5)
        scores = 100.0 * torch.matmul(f, text_embedding)  # [B, L, 2]
        diff = scores[:, :, 1] - scores[:, :, 0]          # [B, L]
        diff = diff.view(B, H, H)
        sim_maps.append(diff)
    return torch.stack(sim_maps, dim=1)  # [B, num_scales, H, H]


if __name__ == "__main__":
    B, H, D = 2, 37, 768
    L = H * H

    net = PixelRefineNet(num_scales=4, hidden_dim=16)
    print(f"Parameters: {sum(p.numel() for p in net.parameters())}")

    multi_sim = torch.randn(B, 4, H, H)
    out = net(multi_sim)
    assert out.shape == (B, 1, H, H)

    # alpha=0 at init → output should equal mean of input
    expected = multi_sim.mean(dim=1, keepdim=True)
    assert torch.allclose(out, expected, atol=1e-5), "residual init failed"
    print("alpha=0 init: output == mean(input) ✓")

    # gradient flow
    out.sum().backward()
    assert net.alpha.grad is not None
    for p in net.parameters():
        assert p.grad is not None
    print("gradient flow OK ✓")

    # build_multiscale_sim_input
    feats = [torch.randn(B, L, D) for _ in range(4)]
    text_emb = torch.randn(D, 2)
    sim_input = build_multiscale_sim_input(feats, text_emb)
    assert sim_input.shape == (B, 4, H, H)
    print(f"build_multiscale_sim_input: {tuple(sim_input.shape)} ✓")

    print("\nPixelRefineNet self-test passed")
