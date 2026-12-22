import os
import argparse

from dataset import get_bone_dataset
from engine import Engine
from models.factory import MODEL_NAMES, build_model
from preprocess import add_preprocess_args


def get_args_parser():
    parser = argparse.ArgumentParser('', add_help=False)
    parser.add_argument('--results_dir', type=str, default='./results')
    parser.add_argument('--dataset_dir', type=str, default='./dataset')
    parser.add_argument('--task', type=str, default='BoneDefect_UNet')
    parser.add_argument('--model', choices=MODEL_NAMES, default='unet')
    parser.add_argument('--intensity_min', type=float, default=0.0)
    parser.add_argument('--intensity_max', type=float, default=255.0)
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Checkpoint path; defaults to results_dir/task/weight/best.pt')
    parser.add_argument('--num_workers', type=int, default=0)

    return add_preprocess_args(parser)


def main(args) :
    
    test_ds = get_bone_dataset(args.dataset_dir, is_train=False,
                               intensity_min=args.intensity_min, intensity_max=args.intensity_max,
                               low_mean=args.low_mean, low_sigma=args.low_sigma,
                               std_window=args.std_window, bone_threshold=args.bone_threshold,
                               distance_max_mm=args.distance_max_mm,
                               preprocessed_dir=args.preprocessed_dir,
                               channel_mode=args.channel_mode)

    model = build_model(args.model, in_channels={1: 4, 2: 2, 3: 5}[args.channel_mode])
    
    engine = Engine(
        model = model,
        results_dir = args.results_dir,
        num_workers = args.num_workers,
    )

    engine.load_state_dict(args.checkpoint or os.path.join(args.results_dir, "weight", "best.pt"))
    engine.inference(test_dataset=test_ds)


if __name__ == "__main__" :
    
    parser = argparse.ArgumentParser('', parents=[get_args_parser()])
    args = parser.parse_args()
    
    args.results_dir = os.path.join(args.results_dir, args.task)
    os.makedirs(args.results_dir, exist_ok=True)
    
    main(args)
