# Hugging Face 上传说明（LoRA 权重）

## 你需要新建什么？
在 Hugging Face 点 `+ New`，选择 **Model** 即可（不是 Dataset / Space）。

建议仓库名示例：
- `TJLiA/openvla-libero-spatial-lora-step9000-lr1e4`

## 本仓库中可直接上传的目录
- `hf_model/openvla-libero-spatial-lora-step9000-lr1e4/`

该目录包含：
- `adapter_config.json`
- `adapter_model.safetensors`

## 上传后在模型卡里建议注明
- 基座模型：`openvla-7b`
- 数据/任务：`LIBERO_spatial`
- 训练方式：LoRA
- 当前评测结论：本轮为复现实践版，成功率仍待后续优化