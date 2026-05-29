# Knowledge Distillation

Teacher-student model compression with logit distillation, feature transfer, pruning, and quantization.

## Techniques

| Method | Description |
|---|---|
| Logit Distillation | KL divergence with temperature |
| Feature Distillation | Hint layer + attention transfer |
| Magnitude Pruning | Unstructured weight pruning |
| Structured Pruning | Channel/filter removal |
| Post-training Quantization | INT8 quantization |

## Quick Start

```bash
pip install -r requirements.txt

# Train teacher
python train_teacher.py --model resnet34 --dataset cifar10 --epochs 200

# Distill to student
python -m methods.logit_distill --teacher resnet34 --student mobilenetv2 --temperature 4

# Prune student
python -m pruning.magnitude_pruning --model checkpoint.pt --sparsity 0.5

# Quantize
python -m quantization.post_training_quant --model pruned.pt
```

## GPU

NVIDIA CUDA ✅, AMD ROCm ✅, CPU ✅

## License

MIT
