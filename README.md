# Deep-learning

## Pretrained CIFAR-10 Experiments (ResNet-18 / VGG-16)

This repository now supports two CIFAR-10 adaptation options for pretrained models:

- `resize_freeze`: resize CIFAR-10 images to ImageNet size and freeze early layers.
- `conv_finetune`: modify early layers for CIFAR-10-sized inputs and fine-tune early layers.

Results are appended to `experiment_results.csv` by default.

## Install

```bash
pip install -r requirements.txt
```

## Option A: Resize + Freeze Early Layers

### ResNet-18

```bash
python main.py --mode both --dataset cifar10 --model resnet --pretrained --adaptation resize_freeze --resize_size 224 --freeze_stages 3 --epochs 10 --lr 1e-4 --batch_size 64
```

### VGG-16

```bash
python main.py --mode both --dataset cifar10 --model vgg --pretrained --adaptation resize_freeze --resize_size 224 --freeze_stages 2 --epochs 10 --lr 1e-4 --batch_size 64
```

## Option B: Modify Early Layers + Fine-tune

For `conv_finetune`, `--freeze_stages` must be `0`.

### ResNet-18

```bash
python main.py --mode both --dataset cifar10 --model resnet --pretrained --adaptation conv_finetune --freeze_stages 0 --epochs 10 --lr 1e-4 --batch_size 64
```

### VGG-16

```bash
python main.py --mode both --dataset cifar10 --model vgg --pretrained --adaptation conv_finetune --freeze_stages 0 --epochs 10 --lr 1e-4 --batch_size 64
```

## Compare Results

Each run appends one row to `experiment_results.csv` with:

- model and adaptation settings
- best validation accuracy (when training was run)
- final test accuracy

Use this file to compare the four required experiments:

1. ResNet-18 + `resize_freeze`
2. ResNet-18 + `conv_finetune`
3. VGG-16 + `resize_freeze`
4. VGG-16 + `conv_finetune`

## Part B: Knowledge Distillation on CIFAR-10

This repository includes an end-to-end script for the requested Part B workflow:

1. Train `SimpleCNN` from scratch.
2. Train `ResNet-18` from scratch without label smoothing.
3. Train `ResNet-18` from scratch with label smoothing.
4. Select the better ResNet checkpoint as teacher.
5. Distill the teacher to `SimpleCNN` (standard KD).
6. Distill the teacher to `MobileNetV2` using teacher confidence on the true class only, with uniform mass on other classes.
7. Compare FLOPs and accuracy across runs.

Run:

```bash
python distillation_experiments.py --data_dir ./data --epochs 40 --batch_size 128 --lr 1e-3 --label_smoothing 0.1 --temperature 4.0 --alpha 0.7
```

Outputs:

- checkpoints are saved in `checkpoints/`
- tabular metrics are appended to `distillation_results.csv`
- console summary prints validation/test accuracy and complexity (FLOPs, parameters)

Notes:

- if `thop` is installed, FLOPs are computed with THOP
- if `thop` is not available, the script falls back to an internal Conv/Linear FLOPs estimator