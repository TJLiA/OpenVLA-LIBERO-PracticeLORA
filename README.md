# OpenVLA-LIBERO-PracticeLORA

这是一个 OpenVLA 在 LIBERO_spatial 上进行 LoRA 微调的复现实践仓库，重点记录了：
- 环境搭建与训练/评测自动化流程
- 不同步数 checkpoint 的推理表现对比
- 失败模式分析与下一轮优化方向

## 1. 实验范围
- 任务套件：`libero_spatial`
- 对比步数：`1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 6500, 9000`
- 可视化材料：
  - 成功率曲线
  - 每任务热力图
  - step6500 vs step9000 对比视频

## 2. 关键结果
- 当前已评测的所有 checkpoint 总成功率均为 `0.0`
- `step6500`（每任务 1 次）：`0/10`
- `step9000`（每任务 1 次）：`0/10`
- `step6500` 与 `step9000` 的 episode 都能跑满 horizon（230 步），说明主要是策略质量问题，而不是评测脚本崩溃。

## 3. 目录说明
- `assets/figures/`：图表（曲线、热力图、关键帧）
- `assets/videos/`：原始视频与 step 对比视频
- `results/`：汇总 csv / json
- `scripts/`：后处理脚本
- `notes/`：中文复盘总结
- `hf_model/`：可上传 Hugging Face 的 LoRA 权重目录

## 4. 重点图与视频
- 成功率曲线：`assets/figures/success_rate_vs_step.png`
- 任务热力图：`assets/figures/per_task_success_heatmap.png`
- 视频对比：`assets/videos/compare_step6500_vs_step9000_ep1.mp4`

## 5. 当前结论（简版）
- 模型具备一定“靠近目标物”的粗粒度行为。
- 主要失效在“抓稳 + 放置”阶段，接触后动作稳定性不足。
- 下一轮建议：低学习率继续拉长训练（12k+），并保留小样本高频评测机制。