"""
model/ira_prompts.py
====================
Invariance-Regularized Anchor (IRA) 扩展:Cross-category Anomaly Templates (CAT)

功能:
- 为每个训练类生成 (K+1) 组 abnormal prompt templates:
    * condition 0  : "a photo of a {cls} with defect"                (主 anchor)
    * condition 1..K: "a photo of a {cls} that looks like a defective {other_cls}"
                      (跨类反事实条件, 用于 invariance 正则)
- normal prompt 保持 HiD-CLIP 原样
- 本模块只负责**字符串模板的组装**,tokenize 与 encode 在 ira_head.py 中做

与 HiD-CLIP 原仓库衔接点:
- HiD-CLIP 原有 prompts 应该在 ./model 下某个 py 文件(常见命名 prompts.py 或写在模型类里)
- 只需要新增 build_cross_category_prompts 函数, 不修改原函数
"""
from typing import List, Tuple

# 原 HiD-CLIP 的 normal/abnormal 模板组(沿用 WinCLIP/APRIL-GAN 的做法)
NORMAL_TEMPLATES = [
    "a photo of a normal {}.",
    "a photo of a flawless {}.",
    "a photo of a perfect {}.",
    "a photo of an undamaged {}.",
]

ABNORMAL_TEMPLATES_MAIN = [
    "a photo of a defective {}.",
    "a photo of a damaged {}.",
    "a photo of a {} with flaw.",
    "a photo of a {} with defect.",
]

# 跨类反事实模板:将一个类的异常描述"条件在"另一个类上
# 这是 CAT 的核心:同一 abnormal 语义 + 不同类别上下文
ABNORMAL_TEMPLATES_CF = [
    "a photo of a defective {tgt} that resembles a broken {src}.",
    "a photo of a {tgt} with flaw similar to a damaged {src}.",
    "a photo of a {tgt} showing defects like a faulty {src}.",
]


def build_normal_prompts(class_name: str) -> List[str]:
    return [t.format(class_name) for t in NORMAL_TEMPLATES]


def build_main_abnormal_prompts(class_name: str) -> List[str]:
    return [t.format(class_name) for t in ABNORMAL_TEMPLATES_MAIN]


def build_counterfactual_prompts(
    tgt_class: str,
    other_classes: List[str],
    K: int = 3,
) -> List[List[str]]:
    """
    返回 shape 为 [K][len(templates)] 的 prompt 二维列表.
    - tgt_class: 当前目标类
    - other_classes: 其它训练类的名字池
    - K: 反事实条件数量, 从 other_classes 中等距采样 K 个
    """
    assert len(other_classes) >= 1, "need at least one other class"
    # 等距采样 K 个 source 类, 保证可复现
    if len(other_classes) >= K:
        step = max(1, len(other_classes) // K)
        sampled = [other_classes[i * step % len(other_classes)] for i in range(K)]
    else:
        # 不够就循环补齐
        sampled = [other_classes[i % len(other_classes)] for i in range(K)]

    cf_prompts = []
    for src in sampled:
        group = [t.format(tgt=tgt_class, src=src) for t in ABNORMAL_TEMPLATES_CF]
        cf_prompts.append(group)
    return cf_prompts


def build_all_prompts_for_class(
    tgt_class: str,
    other_classes: List[str],
    K: int = 3,
) -> Tuple[List[str], List[str], List[List[str]]]:
    """
    一站式获得该类的三组 prompts:
      normal       : List[str]              len = Tn
      abn_main     : List[str]              len = Tm
      abn_cf       : List[List[str]]        shape [K][Tm_cf]
    """
    normal = build_normal_prompts(tgt_class)
    abn_main = build_main_abnormal_prompts(tgt_class)
    abn_cf = build_counterfactual_prompts(tgt_class, other_classes, K=K)
    return normal, abn_main, abn_cf


# ---------------- self-test ----------------
if __name__ == "__main__":
    classes = ["bottle", "cable", "capsule", "carpet", "grid"]
    n, m, cf = build_all_prompts_for_class("bottle", classes[1:], K=3)
    print("normal:", n)
    print("abn_main:", m)
    print("abn_cf:")
    for i, g in enumerate(cf):
        print(f"  cond {i}: {g}")
    assert len(n) == len(NORMAL_TEMPLATES)
    assert len(m) == len(ABNORMAL_TEMPLATES_MAIN)
    assert len(cf) == 3
    assert all(len(g) == len(ABNORMAL_TEMPLATES_CF) for g in cf)
    print("prompts module OK")