"""Train ScoreLens on the prepared training split and save the final model."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import Trainer, TrainingArguments, get_cosine_schedule_with_warmup, set_seed

from scorelens.checkpoint import save_checkpoint
from scorelens.data import DEFAULT_MANIFEST, Preprocess, load_samples
from scorelens.model import DOMAINS, ScoreLens


class ScoreTrainer(Trainer):
    def create_optimizer(self):
        if self.optimizer is None:
            model = self.model
            lr = self.args.learning_rate
            groups = [
                {'params': [p for p in model.backbone.parameters() if p.requires_grad], 'lr': lr},
                {'params': model.score_head.parameters(), 'lr': 1e-3},
                {'params': model.domain_embedding.parameters(), 'lr': lr},
            ]
            self.optimizer = torch.optim.AdamW(groups, weight_decay=self.args.weight_decay)
        return self.optimizer

    def create_scheduler(self, num_training_steps, optimizer=None):
        if self.lr_scheduler is None:
            self.lr_scheduler = get_cosine_schedule_with_warmup(
                optimizer or self.optimizer, max(1, int(0.03 * num_training_steps)), num_training_steps)
            self._created_lr_scheduler = True
        return self.lr_scheduler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True, help='Local Qwen3-VL-2B-Instruct directory')
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--datasets', nargs='+', choices=DOMAINS)
    parser.add_argument('--output', type=Path, required=True, help='Directory for the final checkpoint')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=4, help='Per GPU per forward pass')
    parser.add_argument('--global-batch-size', type=int, default=16)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--max-steps', type=int, default=-1, help='Override epochs for a short test')
    args = parser.parse_args()
    world = int(os.environ.get('WORLD_SIZE', '1'))
    if not args.base.is_dir():
        parser.error('--base must be a local directory')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error('The training recipe requires a BF16-capable CUDA GPU')
    if 'LOCAL_RANK' not in os.environ and torch.cuda.device_count() > 1:
        parser.error('Select a GPU with CUDA_VISIBLE_DEVICES or use torchrun for multi-GPU training')
    if min(args.batch_size, args.global_batch_size, args.epochs) <= 0 or args.workers < 0:
        parser.error('Expected positive batch sizes and epochs, and nonnegative workers')
    if args.max_steps != -1 and args.max_steps < 1:
        parser.error('--max-steps must be positive when supplied')
    accumulation, remainder = divmod(args.global_batch_size, args.batch_size * world)
    if remainder or accumulation < 1:
        parser.error('--global-batch-size must be a multiple of batch size times GPU count')
    if any((args.output / f).exists() for f in ('config.json', 'model.safetensors')):
        parser.error(f'Checkpoint already exists in {args.output}, choose a new output directory')

    rows = load_samples(args.manifest, 'train', args.datasets)
    domains = list(dict.fromkeys(r.domain for r in rows))
    training = TrainingArguments(
        output_dir=str(args.output), num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size, gradient_accumulation_steps=accumulation,
        learning_rate=5e-5, weight_decay=1e-4, max_grad_norm=1.0, lr_scheduler_type='cosine',
        seed=args.seed, data_seed=args.seed, bf16=True, tf32=False, ddp_find_unused_parameters=False,
        dataloader_num_workers=args.workers, remove_unused_columns=False, label_names=['labels'],
        eval_strategy='no', save_strategy='no', report_to=[], disable_tqdm=True,
        logging_steps=50, logging_first_step=True, logging_nan_inf_filter=False,
    )
    set_seed(args.seed)
    model = ScoreLens.from_base(args.base, domains, args.seed)
    trainer = ScoreTrainer(model=model, args=training, train_dataset=rows,
                           data_collator=Preprocess(model.spec).train_batch)
    settings = dict(seed=args.seed, epochs=args.epochs, domains=domains, train_rows=len(rows),
                    devices=world, batch_size=args.batch_size, accumulation=accumulation,
                    global_batch_size=args.global_batch_size, max_steps=args.max_steps)
    if trainer.is_world_process_zero():
        print(settings, flush=True)
    result = trainer.train()
    if trainer.is_world_process_zero():
        save_checkpoint(trainer.accelerator.unwrap_model(trainer.model), args.output)
        settings.update(steps=result.global_step, metrics=result.metrics)
        (args.output / 'training.json').write_text(json.dumps(settings, indent=2) + '\n')
        print(f'Saved {args.output}')
    trainer.accelerator.wait_for_everyone()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
