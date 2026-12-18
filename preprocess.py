import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage


def add_preprocess_args(parser):
    parser.add_argument('--preprocessed_dir', type=str, default=None,
                        help='Optional channel directory; otherwise auto-detect four channels in dataset_dir')
    parser.add_argument('--low_mean', type=float, default=0.0)
    parser.add_argument('--low_sigma', type=float, default=50.0)
    parser.add_argument('--std_window', type=int, default=5)
    parser.add_argument('--bone_threshold', type=float, default=300.0)
    parser.add_argument('--distance_max_mm', type=float, default=20.0)
    return parser


def build_channels(image, intensity_min=0.0, intensity_max=255.0,
                   low_mean=0.0, low_sigma=50.0, std_window=5,
                   bone_threshold=300.0, distance_max_mm=20.0):
    values = (intensity_min, intensity_max, low_mean, low_sigma,
              bone_threshold, distance_max_mm)
    if not np.all(np.isfinite(values)):
        raise ValueError('Preprocessing parameters must be finite')
    if intensity_max <= intensity_min or low_sigma <= 0 or distance_max_mm <= 0:
        raise ValueError('Invalid intensity range, low_sigma or distance_max_mm')
    if std_window < 1 or std_window % 2 != 1:
        raise ValueError('std_window must be a positive odd integer')
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError('Expected a scalar 3D CT image')
    raw = sitk.GetArrayFromImage(image).astype(np.float32)
    if not np.all(np.isfinite(raw)):
        raise ValueError('CT contains non-finite values')
    channels = np.empty((4, *raw.shape), dtype=np.float32)
    channels[0] = np.clip((raw - intensity_min) / (intensity_max - intensity_min), 0, 1)
    channels[1] = np.exp(-0.5 * np.square((raw - low_mean) / low_sigma))
    mean = ndimage.uniform_filter(channels[0], size=std_window, mode='reflect')
    variance = ndimage.uniform_filter(channels[0] ** 2, size=std_window, mode='reflect')
    channels[2] = np.sqrt(np.maximum(variance - mean ** 2, 0))
    del mean, variance
    bone = raw >= bone_threshold
    del raw
    if np.any(bone):
        surface = bone & ~ndimage.binary_erosion(bone, border_value=0)
        distance = ndimage.distance_transform_edt(
            ~surface, sampling=image.GetSpacing()[::-1])
        channels[3] = np.minimum(distance / distance_max_mm, 1)
    else:
        channels[3].fill(1)
    return channels


def main():
    parser = argparse.ArgumentParser(description='Export CT and three CT-derived prior maps')
    parser.add_argument('--dataset_dir', type=Path, required=True)
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--intensity_min', type=float, default=0.0)
    parser.add_argument('--intensity_max', type=float, default=255.0)
    add_preprocess_args(parser)
    args = parser.parse_args()
    if args.dataset_dir.resolve() == args.output_dir.resolve():
        parser.error('output_dir must differ from dataset_dir to preserve raw CT')
    options = vars(args).copy()
    options.pop('dataset_dir')
    options.pop('output_dir')
    options.pop('preprocessed_dir')
    count = 0
    for folder in ('imagesTr', 'imagesVal', 'imagesTs'):
        for path in sorted((args.dataset_dir / folder).glob('*.nii.gz')):
            stem = path.name[:-7]
            if stem.endswith(('_0001', '_0002', '_0003')):
                continue
            name = stem[:-5] if stem.endswith('_0000') else stem
            image = sitk.ReadImage(str(path))
            channels = build_channels(image, **options)
            target = args.output_dir / folder
            target.mkdir(parents=True, exist_ok=True)
            for channel, array in enumerate(channels):
                output = sitk.GetImageFromArray(array)
                output.CopyInformation(image)
                sitk.WriteImage(output, str(target / f'{name}_{channel:04d}.nii.gz'))
            count += 1
            print(f'Preprocessed {folder}/{name}')
    if not count:
        parser.error('No NIfTI images found in imagesTr, imagesVal or imagesTs')


if __name__ == '__main__':
    main()
