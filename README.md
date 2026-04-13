# 疗愈图像视觉特征批量提取程序（第一阶段：10项）

本程序用于对文件夹内静态图片进行批量分析，输出统一字段的 Excel（`image_feature_analysis.xlsx`），用于后续科研统计。

## 第一阶段已实现指标（10项）

1. 前五主色及占比（`color_1~5_*`）
2. 冷暖色比例（`warm/cool/neutral_color_ratio`）
3. 平均饱和度（`saturation_mean/std`）
4. 平均明度（`brightness_mean/std`）
5. 对比度（`contrast_rms` + `contrast_local_mean`）
6. 留白比例（`whitespace_ratio`，基于低信息密度网格）
7. 视觉平衡度（`visual_balance_score` + 左右/上下差异）
8. 边缘密度（`edge_density`）
9. 图像复杂度（`image_entropy`、`feature_point_count`、`image_complexity_score`）
10. 场景类别（`scene_category`、`scene_confidence`、`scene_top3`）

> 说明：当前版本按你的“第一阶段10项”实现，不包含主体前三面积占比与自然元素占比。

## 安装依赖（核心）

```bash
pip install -r requirements.txt
```

## 可选依赖（增强场景分类）

如果你希望启用 CLIP 零样本场景分类（而不是启发式后备模式），可额外安装：

```bash
pip install transformers torch
```

## 运行方式

```bash
python image_feature_analysis.py \
  --input_dir /path/to/images \
  --output_dir output \
  --output_excel image_feature_analysis.xlsx \
  --save_debug
```

## 输入要求

- 支持格式：`jpg`、`jpeg`、`png`
- 程序会检查并提示每张图原始尺寸/模式是否符合统一标准。
- 所有图片将统一预处理为 `1024x1024` + `RGB`（等比缩放 + 填充）。

## 输出目录结构

```text
output/
├── image_feature_analysis.xlsx
├── error_log.csv                  # 有失败样本时生成
└── visual_checks/                 # 仅在 --save_debug 时生成
    ├── xxx_preprocessed.png
    ├── xxx_edges.png
    └── xxx_whitespace.png
```

## 指标核心定义（简版）

- **主色提取**：KMeans(`k=5`)，输出 RGB/HEX/ratio，按面积占比降序。
- **冷暖中性色**：HSV 规则；低饱和或低明度判中性，其余按色相分暖/冷。
- **留白比例**：32x32 网格，融合局部边缘均值与灰度方差构建信息量，低分网格判为留白。
- **视觉平衡**：灰度强度+边缘响应作为视觉权重，计算左右/上下差异并汇总平衡分数。
- **复杂度**：融合边缘密度、灰度熵、ORB 特征点数量（标准化加权）。
- **场景类别**：优先 CLIP 零样本分类（预设场景词表）；若模型不可用，自动回退到启发式弱语义分类并继续输出稳定字段。

## 稳定性与异常处理

- 单图失败不会中断全批任务，失败信息记录到 `error_log.csv`。
- 场景模型不可用时，会自动进入启发式后备模式（不报错中断）。
