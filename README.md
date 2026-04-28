# Unsupervised Co-Generation of Foreground-Background Segmentation From Text-to-Image Synthesis

PyTorch implementation snapshot for the paper "Unsupervised Co-Generation of Foreground-Background Segmentation From Text-to-Image Synthesis" on the CUB birds dataset.

## Repository layout

- `train.py`: main training script.
- `cosam/`: model package with the generator, discriminator, text encoder, attention blocks, losses, and dataset helpers.
- `paper/wacv2024-cosam-paper.pdf`: reference paper associated with this project.

## Main components

- `cosam/generator.py`: conditioning augmentation and generator network.
- `cosam/discriminator.py`: image discriminator and contrastive matching head.
- `cosam/text_encoder.py`: DAMSM-style text encoder and KL loss helper.
- `cosam/attention.py`: attention and gated text-memory blocks.
- `cosam/losses.py`: adversarial, contrastive, and visualization helpers.
- `cosam/dataset.py`: dataset class and caption tokenization utilities.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the NLTK tokenizer data before training:

```bash
python -m nltk.downloader punkt
```

## Expected local data and checkpoints

This code expects the original experiment assets to exist locally and does not bundle them in the repository:

- `train_names_150.txt`
- `test_names_50.txt`
- `word_dict.p`
- `images_crop_extreme_1/`
- `text_no_folder/`
- `models_saving/old_model_word_latent_style_cosam_ca_word_1/state.pt`
- `models_saving/cosam/48_1/state.pt`

The training script also writes outputs to:

- `results/cosam/`
- `models_saving/cosam/`

## Running training

```bash
python train.py
```

## Notes

- The current training script is still research code and assumes CUDA is available.
- Multi-GPU execution is configured with `DataParallel(device_ids=[0, 1])`.
