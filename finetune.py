import argparse
from pathlib import Path

import torch

from dataset import get_bone_dataset
from engine import Engine
from models.factory import MODEL_NAMES, build_model


def get_args_parser():
    parser = argparse.ArgumentParser(
        description='Fine-tune pretrained segmentation weights on a new dataset',
    )
    parser.add_argument('--num_epochs', type=int, default=50,
                        help='Total fine-tuning epochs, including completed epochs when resuming')
    parser.add_argument('--val_every', type=int, default=2)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--results_dir', type=str, default='./results')
    parser.add_argument('--dataset_dir', type=str, default='./dataset')
    parser.add_argument('--task', type=str, default='BoneDefect_finetune')
    parser.add_argument('--model', type=str, choices=MODEL_NAMES, default='unet')
    parser.add_argument('--intensity_min', type=float, default=0.0)
    parser.add_argument('--intensity_max', type=float, default=255.0)
    parser.add_argument('--num_workers', type=int, default=0,
                        help='Data loading workers; use 0 on Windows')
    parser.add_argument('--resume', type=str, nargs='?', const='auto', default=None,
                        help='Resume fine-tuning; omit path to use results_dir/task/weight/last.pt')
    parser.add_argument('--channel_mode', type=int, choices=[1, 2, 3], default=1,
                        help='1: channels 0000-0003; 2: 0000 and 0004; 3: 0000-0004')
    parser.add_argument('--preprocessed_dir', type=str, default=None)
    parser.add_argument('--low_mean', type=float, default=0.0)
    parser.add_argument('--low_sigma', type=float, default=50.0)
    parser.add_argument('--std_window', type=int, default=5)
    parser.add_argument('--bone_threshold', type=float, default=300.0)
    parser.add_argument('--distance_max_mm', type=float, default=20.0)
    parser.add_argument('--pretrained', type=Path, default=None,
                        help='Pretrained best.pt or model-only weights; required unless resuming')
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--weight_decay', type=float, default=1e-3)
    return parser


def load_pretrained(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    weights = checkpoint['model'] if 'model' in checkpoint else checkpoint
    try:
        model.load_state_dict(weights, strict=True)
    except RuntimeError as error:
        raise RuntimeError(
            'Pretrained weights do not match the selected model/channel_mode. '
            'Use the same architecture and input channels as pretraining.'
        ) from error
    print(f'Loaded pretrained model weights from {checkpoint_path}; '
          'fine-tuning starts at epoch 0 with a new optimizer and scheduler')


def main(args):
    if args.lr <= 0 or args.num_epochs < 1 or args.batch_size < 1 or args.val_every < 1:
        raise ValueError('lr, num_epochs, batch_size and val_every must be positive')
    output = Path(args.results_dir) / args.task
    resume_path = None
    if args.resume:
        resume_path = output / 'weight' / 'last.pt' if args.resume == 'auto' else Path(args.resume)
        source = resume_path
    else:
        if args.pretrained is None:
            raise ValueError('--pretrained is required when starting fine-tuning')
        source = args.pretrained
    if not source.is_file():
        raise FileNotFoundError(source)
    if not args.resume:
        for filename in ('best.pt', 'last.pt'):
            target = output / 'weight' / filename
            if source.resolve() == target.resolve():
                raise ValueError('Use a separate results_dir/task to preserve pretrained weights')
            if target.exists():
                raise FileExistsError(f'{target} already exists; use --resume or a new task')

    model = build_model(args.model, in_channels={1: 4, 2: 2, 3: 5}[args.channel_mode])
    if resume_path is None:
        load_pretrained(model, source)
    train_ds, val_ds = get_bone_dataset(
        args.dataset_dir, intensity_min=args.intensity_min, intensity_max=args.intensity_max,
        low_mean=args.low_mean, low_sigma=args.low_sigma, std_window=args.std_window,
        bone_threshold=args.bone_threshold, distance_max_mm=args.distance_max_mm,
        preprocessed_dir=args.preprocessed_dir, channel_mode=args.channel_mode,
    )
    engine = Engine(
        model=model, max_epochs=args.num_epochs, batch_size=args.batch_size,
        val_every=args.val_every, num_workers=args.num_workers, amp=True,
        results_dir=str(output), lr=args.lr, weight_decay=args.weight_decay,
    )
    engine.best_dice = -1.0
    if resume_path is not None:
        engine.load_state_dict(str(resume_path))
    engine.train(train_dataset=train_ds, val_dataset=val_ds)


if __name__ == '__main__':
    parser = get_args_parser()
    args = parser.parse_args()
    if args.pretrained is not None and args.resume:
        parser.error('Use --pretrained for a new fine-tuning run or --resume to continue it, not both')
    main(args)
