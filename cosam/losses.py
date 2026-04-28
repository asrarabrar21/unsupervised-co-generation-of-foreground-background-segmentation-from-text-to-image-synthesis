"""Losses and visualization helpers used by training."""

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.utils as vutils


device = 'cuda:0'
criterion_cross = nn.CrossEntropyLoss(reduction='none').to(device)


def criterion_hinge(value, train_type):
    """Hinge loss for generator and discriminator updates."""

    if train_type == 'd_true':
        return torch.relu(1.0 - value).mean()
    if train_type in {'d_false', 'd_diff'}:
        return torch.relu(1.0 + value).mean()
    if train_type == 'g_train':
        return -value.mean()
    raise ValueError(f'Unsupported train type: {train_type}')


def _batch_labels(size):
    labels = torch.arange(size, device=device)
    return labels.type(torch.LongTensor).to(device)


def _bidirectional_contrastive_loss(scores, labels):
    return torch.mean(criterion_cross(scores, labels)) + torch.mean(
        criterion_cross(scores.transpose(0, 1), labels)
    )


def model_loss_disc(netD, netC, real_images, fake_image_1, fake_image_2, sent, words, train_type, caption_lengths):
    """Discriminator loss with paired text-image contrastive supervision."""

    real_score, global_features, local_features = netD(real_images, sent, words, 'd_true', caption_lengths)
    fake_score_1, _, _ = netD(fake_image_1, sent, words, 'd_false', caption_lengths)
    fake_score_2, _, _ = netD(fake_image_2, sent, words, 'd_false', caption_lengths)

    sent_scores, word_scores = netC(global_features, local_features, sent, words, caption_lengths)

    loss = criterion_hinge(real_score, 'd_true')
    loss = loss + criterion_hinge(fake_score_1, 'd_false')
    loss = loss + criterion_hinge(fake_score_2, 'd_false')

    if train_type in {'d_true', 'g_train'}:
        labels = _batch_labels(sent_scores.shape[1])
        loss = loss + _bidirectional_contrastive_loss(sent_scores, labels)
        loss = loss + _bidirectional_contrastive_loss(word_scores, labels)

    return loss


def model_loss(netD, netC, fake_images, sent, words, train_type, caption_lengths):
    """Generator loss with adversarial and text-image alignment terms."""

    fake_score, global_features, local_features = netD(fake_images, sent, words, train_type, caption_lengths)
    sent_scores, word_scores = netC(global_features, local_features, sent, words, caption_lengths)

    loss = criterion_hinge(fake_score, train_type)

    if train_type in {'d_true', 'g_train'}:
        labels = _batch_labels(sent_scores.shape[1])
        loss = loss + _bidirectional_contrastive_loss(sent_scores, labels)
        loss = loss + _bidirectional_contrastive_loss(word_scores, labels)

    return loss


def return_seg(mask):
    """Normalize and resize an attention mask for visualization."""

    peak, _ = mask.max(dim=-1)
    peak, _ = peak.max(dim=-1)
    peak = peak.view([-1, 1, 1, 1])
    mask = mask / peak
    return F.interpolate(mask, (128, 128), mode='bilinear')


def save_img(images, path):
    """Save a grid of RGB images."""

    grid = np.transpose(
        vutils.make_grid(images.to(device)[:36], padding=2, normalize=True, nrow=6).cpu(),
        (1, 2, 0),
    )
    matplotlib.image.imsave(f'{path}.jpg', grid.numpy())


def save_map(images, path):
    """Save a grid of single-channel attention maps."""

    grid = np.transpose(
        vutils.make_grid(images.to(device)[:36], padding=2, normalize=True, nrow=6).cpu(),
        (1, 2, 0),
    )
    matplotlib.image.imsave(f'{path}.jpg', grid.numpy()[:, :, 0], cmap='jet')
