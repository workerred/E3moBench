# README 配图指南

图片放在当前 `assets/` 目录。主 README 已按下面的 PNG 文件名直接引用；放入文件即可显示，无需修改链接。文件名区分大小写，请使用小写英文和下划线。

## 优先准备四张图

| 文件名 | README 位置 | 建议图片内容 | 指定 ICLR PDF 中可使用的位置 |
|---|---|---|---|
| `teaser.png` | 标题和徽章下方 | 项目整体介绍：双视角示例、任务、结果概览与方法亮点 | **Figure 1**，完整主视觉图 |
| `benchmark_construction.png` | Dataset 部分 | 8个来源数据集、CMRA、两层标注、BPA与任务构建流程 | **Figure 2**，构建流程图；注意使用含 2,176/1,793 等新版数字的版本 |
| `task_examples.png` | Tasks 部分 | 上下两行分别展示 evoked/expressed，同步给出视频帧、感知问题与选项、OV情绪和VAD | 可单独导出 **Figure 1(a)**，或重新排成一张放大的双视角任务示例图 |
| `performance_overview.png` | Benchmark Results 部分 | 两个视角的模型表现概览，如并列雷达图或分组柱状图 | 可使用 **Figure 1(b)** 的结果部分；也可使用当前 PDF 的相应结果图重新排版 |

建议先放入这四张。不要把整页 PDF 的页眉、行号、正文或图注截进图片；从 PPT/矢量源文件导出，或从 PDF 单独导出图区域。

## 可选图片

| 文件名 | 内容 | 使用方法 |
|---|---|---|
| `logo.png` | E³mo-Bench 的项目图标；没有图标时可以省略 | 主 README 顶部已留 HTML 注释，准备好后取消该行注释 |
| `e3mo_score.png` | BPA / E³mo-Score 的初始化、委员会、比较调度和贝叶斯更新流程 | 对应指定 PDF 的 **Figure 3**；主 README 底部已预留注释图位，可按需启用 |

E³mo-Score 图用于说明论文方法。当前首批 GitHub 代码仅包含推理与评测，启用该图片不代表本目录已经提供 agent 或 BPA 标注系统。

## 导出与内容建议

- 宽图建议宽度约 1800–2400 px，白色背景，保持文字清晰；不要为了缩小文件把图内小字压得不可读。
- `teaser.png` 建议横向排版，`task_examples.png` 可用上下两行。README 会按比例缩放，不需要给图片补固定尺寸边框。
- 尽量使用 PNG，避免对含文字的示意图使用压缩明显的 JPEG。若要改用 SVG，请同步修改 README 中对应扩展名。
- 图片统计统一为 **2,176 videos / 10,122 QA pairs / 383 anchors / 1,793 broad-coverage samples**；两个视角分别为 1,057 和 1,119 个视频。
- 图片内容对应 **E³mo-Bench / E³mo-Score** 这一版论文。E³mo-READ 的 SFT/GRPO 训练图和后续难度表不属于这份介绍页的当前版本。
- `performance_overview.png` 应与所引用论文的模型集合和评测口径一致。不要把不同数据版本或不同空输出处理方式的数字放在同一张比较图中。

当前没有自动复制或生成示意图。README 中四个主动引用的图片路径，是有意留给你补充的图位。
