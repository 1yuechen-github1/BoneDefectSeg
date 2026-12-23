import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage


def add_preprocess_args(parser):
    parser.add_argument('--channel_mode', type=int, choices=[1, 2, 3], default=1,
                        help='1: CT + 灰度四通道; 2: CT + binary tooth mask (2); '
                             '3: mode 1 channels + binary tooth mask from mode 2 (5); '
                             'training selects 0000-0003 / 0000,0004 / 0000-0004')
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


def build_tooth_channel(image, tooth_mask, tooth_sigma_mm=10.0, tooth_labels=None,
                        binary=False):
    if not binary and (not np.isfinite(tooth_sigma_mm) or tooth_sigma_mm <= 0):
        raise ValueError('tooth_sigma_mm must be positive and finite')
    if (tooth_mask.GetDimension() != 3
            or tooth_mask.GetNumberOfComponentsPerPixel() != 1
            or tooth_mask.GetSize() != image.GetSize()
            or not np.allclose(tooth_mask.GetSpacing(), image.GetSpacing())
            or not np.allclose(tooth_mask.GetOrigin(), image.GetOrigin())
            or not np.allclose(tooth_mask.GetDirection(), image.GetDirection())):
        raise ValueError('Tooth mask and CT geometry must match')
    values = sitk.GetArrayFromImage(tooth_mask)
    if not np.all(np.isfinite(values)):
        raise ValueError('Tooth mask contains non-finite values')
    teeth = np.isin(values, tooth_labels) if tooth_labels else values > 0
    if not np.any(teeth):
        raise ValueError('No teeth found in tooth mask; check tooth_labels')
    if binary:
        return teeth.astype(np.float32)
    distance = ndimage.distance_transform_edt(~teeth, sampling=image.GetSpacing()[::-1])
    return np.exp(-0.5 * (distance / tooth_sigma_mm) ** 2).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description='Export CT and three CT-derived prior maps')
    parser.add_argument('--dataset_dir', type=Path, required=True)
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--intensity_min', type=float, default=0.0)
    parser.add_argument('--intensity_max', type=float, default=255.0)
    parser.add_argument('--teeth_mask_dir', type=Path, default=None,
                        help='Flat directory containing case.nii.gz tooth masks; default: dataset_dir/Tooth')
    parser.add_argument('--tooth_sigma_mm', type=float, default=10.0,
                        help='Legacy option; unused in modes 2 and 3 (binary tooth masks)')
    parser.add_argument('--tooth_labels', type=int, nargs='+', default=None,
                        help='Tooth label IDs; omitted means all positive mask values')
    add_preprocess_args(parser)
    args = parser.parse_args()
    if args.dataset_dir.resolve() == args.output_dir.resolve():
        parser.error('output_dir must differ from dataset_dir to preserve raw CT')
    if args.teeth_mask_dir is None:
        args.teeth_mask_dir = args.dataset_dir / 'Tooth'
    if (args.teeth_mask_dir is not None
            and args.teeth_mask_dir.resolve() == args.output_dir.resolve()):
        parser.error('output_dir must differ from teeth_mask_dir')
    options = vars(args).copy()
    options.pop('dataset_dir')
    options.pop('output_dir')
    options.pop('preprocessed_dir')
    for key in ('channel_mode', 'teeth_mask_dir', 'tooth_sigma_mm', 'tooth_labels'):
        options.pop(key)
    count = 0
    for folder in ('imagesTr', 'imagesVal', 'imagesTs'):
        for path in sorted((args.dataset_dir / folder).glob('*.nii.gz')):
            stem = path.name[:-7]
            if stem.endswith(('_0001', '_0002', '_0003', '_0004')):
                continue
            name = stem[:-5] if stem.endswith('_0000') else stem
            image = sitk.ReadImage(str(path))
            if args.channel_mode == 2:
                if (not np.isfinite(args.intensity_min) or not np.isfinite(args.intensity_max)
                        or args.intensity_max <= args.intensity_min):
                    parser.error('Invalid intensity range')
                raw = sitk.GetArrayFromImage(image).astype(np.float32)
                if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
                    raise ValueError('Expected a scalar 3D CT image')
                if not np.all(np.isfinite(raw)):
                    raise ValueError('CT contains non-finite values')
                channels = np.clip((raw - args.intensity_min)
                                   / (args.intensity_max - args.intensity_min), 0, 1)[None]
            else:
                channels = build_channels(image, **options)
            if args.channel_mode in (2, 3):
                mask_path = args.teeth_mask_dir / f'{name}.nii.gz'
                if not mask_path.is_file():
                    raise FileNotFoundError(f'Tooth mask not found: {mask_path}')
                tooth = build_tooth_channel(image, sitk.ReadImage(str(mask_path)),
                                            args.tooth_sigma_mm, args.tooth_labels,
                                            binary=True)
                channels = np.concatenate((channels, tooth[None]), axis=0)
            target = args.output_dir / folder
            channel_ids = (0, 4) if args.channel_mode == 2 else tuple(range(len(channels)))
            stale = [target / f'{name}_{channel:04d}.nii.gz'
                     for channel in range(5) if channel not in channel_ids]
            if any(path.exists() for path in stale):
                raise ValueError(f'{target}/{name}: channels from another mode exist; use a new output_dir')
            target.mkdir(parents=True, exist_ok=True)
            for channel_id, array in zip(channel_ids, channels):
                output = sitk.GetImageFromArray(array)
                output.CopyInformation(image)
                sitk.WriteImage(output, str(target / f'{name}_{channel_id:04d}.nii.gz'))
            count += 1
            print(f'Preprocessed {folder}/{name}')
    if not count:
        parser.error('No NIfTI images found in imagesTr, imagesVal or imagesTs')


if __name__ == '__main__':
    main()
