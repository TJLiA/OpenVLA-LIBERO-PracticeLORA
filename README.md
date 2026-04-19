# OpenVLA-LIBERO-PracticeLORA

一个面向具身智能/VLA 方向实习的复现型项目：在 LIBERO_spatial 上对 OpenVLA-7B 进行 LoRA 微调，完成训练、续训、评测、视频导出、结果可视化与发布打包的全流程。

## 项目定位

本项目重点不是刷高分，而是验证并沉淀一条可复用的 VLA 复现工作流：
- 能从 0 到 1 跑通微调与仿真评测
- 能稳定记录中间资产（checkpoint、日志、视频、图表）
- 能对失败结果做结构化诊断并提出下一轮实验方案

## 核心亮点（面试可讲）

1. 全流程工程化：训练、续训、批量评测、后处理、可视化、发布全部打通。
2. 资产管理完整：保留多 step adapter 快照、评测 summary、对比视频与图表。
3. 排障能力可复述：处理过无头渲染、磁盘预算、断点续训、评测稳定性等问题。
4. 结果诚实透明：当前成功率未达标，但失败模式与改进方向清晰。

## 实验设置（当前版本）

- 基座模型：OpenVLA-7B
- 任务套件：LIBERO_spatial
- 训练方式：LoRA 微调
- 对比步数：1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 6500, 9000
- 评测口径：统一脚本下统计 successes / episodes

说明：1500 到 5000 为快速扫点；6500 和 9000 额外保留了代表性视频用于定性分析。

## 结果摘要（截至 2026-04-19）

| step | episodes | successes | success_rate |
|---|---:|---:|---:|
| 1500 | 20 | 0 | 0.0 |
| 2000 | 20 | 0 | 0.0 |
| 2500 | 20 | 0 | 0.0 |
| 3000 | 20 | 0 | 0.0 |
| 3500 | 20 | 0 | 0.0 |
| 4000 | 20 | 0 | 0.0 |
| 4500 | 20 | 0 | 0.0 |
| 5000 | 20 | 0 | 0.0 |
| 6500 | 10 | 0 | 0.0 |
| 9000 | 10 | 0 | 0.0 |

补充结论：6500 与 9000 的 episode 大多能跑满 horizon，说明系统没有直接崩，主要瓶颈在策略质量而非脚本可用性。

## 可视化与视频

- 成功率曲线：assets/figures/success_rate_vs_step.png
- 预算与成功计数：assets/figures/success_count_and_budget_vs_step.png
- 每任务热力图：assets/figures/per_task_success_heatmap.png
- 关键帧对比：
  - assets/figures/keyframes_step6500_ep1.png
  - assets/figures/keyframes_step9000_ep1.png
- 代表性对比视频：
  - assets/videos/compare_step6500_vs_step9000_ep1.mp4
  - assets/videos/compare_step6500_vs_step9000_ep4.mp4
  - assets/videos/compare_step6500_vs_step9000_ep9.mp4

## 失败模式与原因分析（当前观察）

- 机械臂通常能靠近目标，说明粗粒度空间行为已出现。
- 主要失败在 抓稳 -> 搬运 -> 放置链路，常见现象：
  - 闭合后物体脱落
  - 放置前动作发散（漂移/碰撞）
  - 到达时间上限仍未完成任务

推断原因：
- 接触密集阶段对动作精度和鲁棒性要求高，当前策略尚不足。
- 训练预算与数据覆盖对长链条任务仍偏紧。
- 小动作误差在接触阶段被环境反馈放大。

## 下一轮优化计划

1. 训练侧：低学习率继续拉长训练（建议 12k+），每 500 step 做一次小评测。
2. 评测侧：先小样本筛选 Top checkpoint，再做大样本精评。
3. 诊断侧：增加动作幅值和夹爪状态统计，定位接触阶段不稳定来源。
4. 展示侧：新增成功案例 + 典型失败并排视频，提升可解释性。

## 仓库结构

- assets/figures/：图表与关键帧
- assets/videos/：原始与对比视频
- results/：评测汇总数据（csv/json）
- scripts/：后处理脚本
- notes/：中文复盘文档
- hf_model/：LoRA 上传目录（不在 GitHub 存大权重）

## 相关链接

- GitHub：https://github.com/TJLiA/OpenVLA-LIBERO-PracticeLORA
- Hugging Face（LoRA）：https://huggingface.co/TJLiA/TJLiA_openvla_libero_spatial_lora_step9000_lr1e4
- 复盘文档：notes/repro_diagnosis_and_next_steps.md

---

如果你是面试官，可重点看三部分：
1. 复现全流程是否真实可执行
2. 结果不理想时是否有系统化诊断能力
3. 下一轮实验设计是否具备可验证性
