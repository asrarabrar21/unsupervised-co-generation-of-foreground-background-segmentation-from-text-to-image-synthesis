"""Dataset and caption loading helpers for CUB bird training."""

import os
import pickle
import random

from nltk.tokenize import word_tokenize
from PIL import Image
from torch.utils.data import Dataset


MAX_CAPTION_LENGTH = 18
IMAGE_DIR = './images_crop_extreme_1'
CAPTION_DIR = './text_no_folder'

with open('./word_dict.p', 'rb') as fp:
    word_dict = pickle.load(fp)


def word_to_caption(names, cap_number):
    """Load one random caption per sample name and convert it to token ids."""

    caption_ids = []
    caption_lengths = []
    raw_captions = []
    caption_tokens = []

    for name in names:
        caption_path = os.path.join(CAPTION_DIR, f'{name}.txt')
        with open(caption_path) as file:
            candidates = file.readlines()

        selected_caption = candidates[random.randint(0, 9)]
        tokens = word_tokenize(selected_caption)
        caption_length = min(len(tokens), MAX_CAPTION_LENGTH)

        if len(tokens) > MAX_CAPTION_LENGTH:
            tokens = tokens[:MAX_CAPTION_LENGTH]
        else:
            tokens.extend(['</s>'] * (MAX_CAPTION_LENGTH - len(tokens)))

        token_ids = [word_dict.get(token, word_dict['in']) for token in tokens]

        caption_ids.append(token_ids)
        caption_lengths.append(caption_length)
        raw_captions.append(selected_caption)
        caption_tokens.append(tokens)

    return caption_ids, caption_lengths, raw_captions, caption_tokens


class cub_bird_inception_w_e(Dataset):
    """Dataset returning transformed bird images and their sample ids."""

    def __init__(self, file, transform=None, max_seq_len=MAX_CAPTION_LENGTH, line_num=0):
        del max_seq_len, line_num
        self.file = file
        with open(self.file, 'r') as file_obj:
            self.names = file_obj.readlines()
        self.transform = transform

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        sample_name = self.names[index].strip()
        image_path = os.path.join(IMAGE_DIR, f'{sample_name}.jpg')
        image = Image.open(image_path)

        if image.mode == 'L':
            rgb_image = Image.new('RGB', image.size)
            rgb_image.paste(image)
            image = rgb_image

        if self.transform:
            image = self.transform(image)

        return image, sample_name
