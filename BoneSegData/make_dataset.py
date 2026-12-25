
import os
import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to

FILE_DIR = "/home/amax/copy/cheny/nnUnet/CODE/BoneDefectSeg/Processed/origin"
OUT_CT_DIR1 = '/home/amax/copy/cheny/nnUnet/CODE/BoneDefectSeg/Processed/roi'
Tooth_mask_dir = 'BoneDefectSeg/dataset/origin/Tooth_mask'

CT_DIR = os.path.join(FILE_DIR, "imagesTr")
MASK_DIR = os.path.join(FILE_DIR, "labelsTr")

OUT_CT_DIR = os.path.join(OUT_CT_DIR1, "imagesTr")
OUT_MASK_DIR = os.path.join(OUT_CT_DIR1, "labelsTr")
roi_tooth_mask_dir = os.path.join(OUT_CT_DIR1, "Tooth")

ROI_MM = np.array([30.0, 30.0, 30.0])



def resample_mask(mask_nii, ct_nii):
    return resample_from_to(
        mask_nii,
        (ct_nii.shape[:3], ct_nii.affine),
        order=0
    )


def crop_roi(image, mask, tooth_mask, affine, roi_mm):
    points = np.argwhere(mask > 0)

    if len(points) == 0:
        raise ValueError("Mask 中没有大于 0 的体素")

    center = np.rint(points.mean(axis=0)).astype(int)

    spacing = np.sqrt(np.sum(affine[:3, :3] ** 2, axis=0))
    roi_size = np.maximum(np.rint(roi_mm / spacing).astype(int), 1)

    # 确保尺寸为奇数
    roi_size += (roi_size + 1) % 2

    start = center - roi_size // 2
    end = start + roi_size

    src_start = np.maximum(start, 0)
    src_end = np.minimum(end, image.shape[:3])

    dst_start = src_start - start
    dst_end = dst_start + (src_end - src_start)

    # ROI 初始化
    roi_image = np.zeros(roi_size, dtype=np.float32)
    roi_mask = np.zeros(roi_size, dtype=np.uint8)
    roi_tooth_mask = np.zeros(roi_size, dtype=np.uint8)

    src = tuple(slice(src_start[i], src_end[i]) for i in range(3))
    dst = tuple(slice(dst_start[i], dst_end[i]) for i in range(3))

    roi_image[dst] = image[src]
    roi_mask[dst] = mask[src]
    roi_tooth_mask[dst] = tooth_mask[src]

    roi_affine = affine.copy()
    roi_affine[:3, 3] = nib.affines.apply_affine(affine, start)

    return roi_image, roi_mask, roi_affine, roi_tooth_mask


def print_stats(title, image):
    values = image[np.isfinite(image)]

    print(
        title,
        f"min={values.min():.1f}, "
        f"p1={np.percentile(values, 1):.1f}, "
        f"p50={np.percentile(values, 50):.1f}, "
        f"p99={np.percentile(values, 99):.1f}, "
        f"max={values.max():.1f}"
    )


import random
import numpy as np
import SimpleITK as sitk
from pathlib import Path
from tqdm import tqdm

# ================= 配置区域 =================
IMAGE_DIR = r"/home/amax/copy/cheny/nnUnet/CODE/BoneDefectSeg/dataset/origin/ArtificialDefect/imagesTr"
LABEL_DIR = r"/home/amax/copy/cheny/nnUnet/CODE/BoneDefectSeg/dataset/origin/ArtificialDefect/labelsTr"

OUTPUT_DIR = r"/home/amax/copy/cheny/nnUnet/CODE/BoneDefectSeg/Processed"

HU_MIN = -1000
HU_MAX = 4000

# Mask 区域灰度调整比例
DARK_MIN = 0.45
DARK_MAX = 0.5

SEED = 42

# ============================================


from scipy.ndimage import distance_transform_edt, gaussian_filter

# ============== 新的增强参数 ==============

# 从缺损边界向内部过渡的距离，单位 mm
# 越大，过渡越柔和，小缺损也会越浅
TRANSITION_MM = 0.2

# 缺损深处的混合强度；不是灰度乘数
# 越大，缺损越明显
STRENGTH_MIN = 0.40
STRENGTH_MAX = 0.6

# 向这一范围的 HU 值靠近
# 作为增强参数使用，需要结合实际 CT 调整
TARGET_HU_MIN = 100.0
TARGET_HU_MAX = 250.0

# 平滑随机变化的空间尺度和幅度
TEXTURE_SIGMA_MM = 1.0
TEXTURE_STD_HU = 20.0

# ========================================


def process_case(image_path, label_path):
    image = sitk.ReadImage(str(image_path))
    label = sitk.ReadImage(str(label_path))

    if image.GetDimension() != label.GetDimension():
        raise ValueError(f"CT 与 Mask 维度不同，无法直接重采样: {image_path.name}")

    # 以 CT 的尺寸、间距、原点和方向为参考，统一 Mask 网格。
    same_geometry = (
        image.GetSize() == label.GetSize()
        and all(
            np.allclose(
                getattr(image, attr)(),
                getattr(label, attr)(),
                rtol=0,
                atol=1e-5,
            )
            for attr in ("GetSpacing", "GetOrigin", "GetDirection")
        )
    )

    if not same_geometry:
        tqdm.write(f"重采样 Mask 到 CT 网格: {label_path.name}")
        label = sitk.Resample(
            label,
            image,
            sitk.Transform(image.GetDimension(), sitk.sitkIdentity),
            sitk.sitkNearestNeighbor,  # 最近邻插值，保留离散标签值
            0,                       # Mask 覆盖范围外填背景
            label.GetPixelID(),
        )

    # 必须在重采样之后再转换为数组
    image_array = sitk.GetArrayFromImage(image).astype(np.float32)
    label_array = sitk.GetArrayFromImage(label)

    mask = label_array > 0

    # 先在 HU 空间截断和修改
    np.clip(image_array, HU_MIN, HU_MAX, out=image_array)

    if np.any(mask):
        # 只处理缺损包围盒，减少内存占用
        coords = np.nonzero(mask)
        roi = tuple(
            slice(int(c.min()), int(c.max()) + 1)
            for c in coords
        )

        local_mask = mask[roi]
        local_image = image_array[roi]

        # SimpleITK spacing 顺序为 xyz，NumPy 数组为 zyx
        spacing_zyx = np.asarray(
            image.GetSpacing()[::-1],
            dtype=np.float64,
        )

        # 补一圈背景，保证包围盒边缘的距离计算正确
        padded_mask = np.pad(
            local_mask,
            pad_width=1,
            mode="constant",
            constant_values=False,
        )

        distance_mm = distance_transform_edt(
            padded_mask,
            sampling=spacing_zyx,
        )[1:-1, 1:-1, 1:-1].astype(np.float32)

        # 边缘弱、内部强，使用 smoothstep 让变化更平缓
        t = np.clip(distance_mm / TRANSITION_MM, 0.0, 1.0)
        soft_mask = t * t * (3.0 - 2.0 * t)
        soft_mask[~local_mask] = 0.0

        strength = float(
            np.random.uniform(STRENGTH_MIN, STRENGTH_MAX)
        )
        alpha = strength * soft_mask

        # 空间相关的平滑随机场，替代逐体素独立随机系数
        noise = np.random.standard_normal(
            local_image.shape
        ).astype(np.float32)

        noise = gaussian_filter(
            noise,
            sigma=TEXTURE_SIGMA_MM / spacing_zyx,
            mode="reflect",
        )

        noise -= noise.mean()
        noise_std = float(noise.std())

        if noise_std > 1e-6:
            noise /= noise_std
        else:
            noise.fill(0.0)

        noise = np.clip(noise, -2.0, 2.0)

        target_hu = float(
            np.random.uniform(TARGET_HU_MIN, TARGET_HU_MAX)
        )
        target = target_hu + TEXTURE_STD_HU * noise

        # 只调暗，避免原本较暗的区域反而被提亮
        target = np.minimum(target, local_image)

        # 保留一部分原始纹理
        blended = (
            (1.0 - alpha) * local_image
            + alpha * target
        )

        # Mask 外保持原始 HU 值
        local_image[local_mask] = blended[local_mask]

    # 最后统一映射到 0～255，兼容你原来的输出方式
    image_array -= HU_MIN
    image_array *= 255.0 / (HU_MAX - HU_MIN)
    np.clip(image_array, 0.0, 255.0, out=image_array)

    output_image = sitk.GetImageFromArray(
        np.rint(image_array).astype(np.uint8)
    )
    output_image.CopyInformation(image)

    sitk.WriteImage(
        output_image,
        str(Path(OUTPUT_DIR) / "imagesTr" / image_path.name),
    )

    # 保存与 CT 对齐的标签；发生重采样时保存重采样结果
    sitk.WriteImage(
        label,
        str(Path(OUTPUT_DIR) / "labelsTr" / label_path.name),
    )

def save_case_roi(image_path, label_path):
    ct_path = Path(OUTPUT_DIR) / "imagesTr" / image_path.name
    mask_path = Path(OUTPUT_DIR) / "labelsTr" / label_path.name
    tooth_path = Path(Tooth_mask_dir) / label_path.name
    ct_nii = nib.load(str(ct_path))
    mask_nii = nib.load(str(mask_path))
    tooth_nii = nib.load(str(tooth_path))
    if tooth_nii.shape[:3] != ct_nii.shape[:3] or not np.allclose(tooth_nii.affine, ct_nii.affine):
        tooth_nii = resample_mask(tooth_nii, ct_nii)
    image = ct_nii.get_fdata(dtype=np.float32)
    mask = (mask_nii.get_fdata() > 0).astype(np.uint8)
    tooth = np.isin(np.rint(tooth_nii.get_fdata()), [3, 4]).astype(np.uint8)
    roi_image, roi_mask, roi_affine, roi_tooth = crop_roi(
        image, mask, tooth, ct_nii.affine, ROI_MM
    )
    if np.count_nonzero(roi_mask) != np.count_nonzero(mask):
        raise ValueError(f"{image_path.name}: configured ROI does not contain the entire defect")
    for array, directory, filename in (
        (roi_image, OUT_CT_DIR, image_path.name),
        (roi_mask, OUT_MASK_DIR, label_path.name),
        (roi_tooth, roi_tooth_mask_dir, label_path.name),
    ):
        output = nib.Nifti1Image(array, roi_affine)
        output.set_qform(roi_affine, code=1)
        output.set_sform(roi_affine, code=1)
        nib.save(output, str(Path(directory) / filename))
    print_stats("ROI CT (0-255):", roi_image)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    for directory in (
        Path(OUTPUT_DIR) / "imagesTr", Path(OUTPUT_DIR) / "labelsTr",
        OUT_CT_DIR, OUT_MASK_DIR, roi_tooth_mask_dir,
    ):
        Path(directory).mkdir(parents=True, exist_ok=True)
    image_files = sorted(
        Path(IMAGE_DIR).glob("*.nii.gz")
    )

    label_files = sorted(
        Path(LABEL_DIR).glob("*.nii.gz")
    )

    label_dict = {
        f.name: f for f in label_files
    }

    print(f"CT 数量: {len(image_files)}")
    print(f"Mask 数量: {len(label_files)}")

    for image_path in tqdm(image_files):
        label_name = image_path.name.replace("_0000.nii.gz", ".nii.gz")
        if label_name not in label_dict:
            raise FileNotFoundError(Path(LABEL_DIR) / label_name)
        tooth_path = Path(Tooth_mask_dir) / label_name
        if not tooth_path.is_file():
            raise FileNotFoundError(tooth_path)
        process_case(image_path, label_dict[label_name])
        save_case_roi(image_path, label_dict[label_name])

    print("处理完成！")
    print(f"输出目录: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()



