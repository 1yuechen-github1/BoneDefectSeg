import os

import numpy as np
import SimpleITK as sitk
from monai import transforms
from torch.utils.data import Dataset

from preprocess import build_channels


class BoneDataset(Dataset):
    def __init__(self, cases, transform, intensity_min, intensity_max, **prior_options):
        if intensity_max <= intensity_min:
            raise ValueError("intensity_max must be greater than intensity_min")
        self.cases = cases
        self.transform = transform
        self.intensity_min = intensity_min
        self.intensity_max = intensity_max
        self.preprocessed_dir = prior_options.pop('preprocessed_dir', None)
        self.channel_mode = prior_options.pop('channel_mode', 1)
        self.num_channels = {1: 4, 2: 2, 3: 5}[self.channel_mode]
        self.prior_options = prior_options

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, index):
        name, image_path, label_path = self.cases[index]
        image = sitk.ReadImage(image_path)
        label = sitk.ReadImage(label_path)
        if (image.GetSize() != label.GetSize()
                or not np.allclose(image.GetSpacing(), label.GetSpacing())
                or not np.allclose(image.GetOrigin(), label.GetOrigin())
                or not np.allclose(image.GetDirection(), label.GetDirection())):
            raise ValueError(f"{name}: image and label geometry do not match")
        channel_dir = os.path.dirname(image_path)
        if self.preprocessed_dir:
            folder = os.path.basename(os.path.dirname(image_path))
            channel_dir = os.path.join(self.preprocessed_dir, folder)
        prior_paths = [os.path.join(channel_dir, f'{name}_{channel:04d}.nii.gz')
                       for channel in range(self.num_channels)]
        extra_paths = [os.path.join(channel_dir, f'{name}_{channel:04d}.nii.gz')
                       for channel in range(self.num_channels, 5)]
        if any(os.path.isfile(path) for path in extra_paths):
            raise ValueError(f'{name}: channel files do not match channel_mode={self.channel_mode}')
        has_priors = any(os.path.isfile(path) for path in prior_paths[1:])
        if self.preprocessed_dir or has_priors:
            for path in prior_paths:
                if not os.path.isfile(path):
                    raise FileNotFoundError(f'Missing preprocessed channel: {path}')
            arrays = []
            for path in prior_paths:
                prior = sitk.ReadImage(path)
                if (prior.GetSize() != image.GetSize()
                        or not np.allclose(prior.GetSpacing(), image.GetSpacing())
                        or not np.allclose(prior.GetOrigin(), image.GetOrigin())
                        or not np.allclose(prior.GetDirection(), image.GetDirection())):
                    raise ValueError(f'{path}: prior and CT geometry do not match')
                arrays.append(sitk.GetArrayFromImage(prior).astype(np.float32))
            image_array = np.stack(arrays)
            if not np.all(np.isfinite(image_array)):
                raise ValueError(f'{name}: preprocessed channels contain non-finite values')
        else:
            if self.channel_mode != 1:
                raise ValueError('Run preprocess.py with the selected channel_mode and tooth masks first')
            image_array = build_channels(
                image, self.intensity_min, self.intensity_max, **self.prior_options)
        label_array = (sitk.GetArrayFromImage(label) > 0).astype(np.float32)
        return self.transform({
            "image": image_array,
            "label": label_array[None],
            "info": {"name": name, "image_path": image_path},
        })


def collect_cases(data_dir, image_folder, label_folder):
    image_dir = os.path.join(data_dir, image_folder)
    label_dir = os.path.join(data_dir, label_folder)
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(image_dir)
    cases = []
    for filename in sorted(os.listdir(image_dir)):
        if not filename.endswith(".nii.gz"):
            continue
        name = filename[:-7]
        if name.endswith(('_0001', '_0002', '_0003', '_0004')):
            continue
        if name.endswith("_0000"):
            name = name[:-5]
        label_path = os.path.join(label_dir, name + ".nii.gz")
        if not os.path.isfile(label_path):
            raise FileNotFoundError(label_path)
        cases.append((name, os.path.join(image_dir, filename), label_path))
    if not cases:
        raise ValueError(f"No NIfTI cases found in {image_dir}")
    if len({case[0] for case in cases}) != len(cases):
        raise ValueError(f"Duplicate case names in {image_dir}")
    return cases


def get_bone_dataset(data_dir, is_train=True, intensity_min=0.0, intensity_max=255.0,
                     **prior_options):
    tensor_transform = transforms.Compose([
        transforms.ToTensord(keys=["image", "label"]),
    ])
    if not is_train:
        cases = collect_cases(data_dir, "imagesTs", "labelsTs")
        return BoneDataset(cases, tensor_transform, intensity_min, intensity_max, **prior_options)
    train_transform = transforms.Compose([
        transforms.SpatialPadd(keys=["image", "label"], spatial_size=(128, 128, 128)),
        transforms.RandCropByPosNegLabeld(
            keys=["image", "label"], label_key="label",
            spatial_size=(128, 128, 128), pos=1, neg=1, num_samples=1,
        ),
        transforms.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
        transforms.ToTensord(keys=["image", "label"]),
    ])
    val_transform = transforms.Compose([
        transforms.SpatialPadd(keys=["image", "label"], spatial_size=(128, 128, 128)),
        transforms.CenterSpatialCropd(keys=["image", "label"], roi_size=(128, 128, 128)),
        transforms.ToTensord(keys=["image", "label"]),
    ])
    train_cases = collect_cases(data_dir, "imagesTr", "labelsTr")
    val_cases = collect_cases(data_dir, "imagesVal", "labelsVal")
    return (
        BoneDataset(train_cases, train_transform, intensity_min, intensity_max, **prior_options),
        BoneDataset(val_cases, val_transform, intensity_min, intensity_max, **prior_options),
    )
