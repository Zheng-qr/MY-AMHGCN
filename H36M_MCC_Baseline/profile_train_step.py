import argparse
import csv
import statistics
import time
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from models.config import config
from models.HypergraphModel import HypergraphRep as Model
from datasets_setting.h36m import Datasets as H36MDataset


def get_dct_matrix(n):
    dct_m = np.eye(n)
    for k in np.arange(n):
        for i in np.arange(n):
            w = np.sqrt(2 / n)
            if k == 0:
                w = np.sqrt(1 / n)
            dct_m[k, i] = w * np.cos(np.pi * (i + 1 / 2) * k / n)
    idct_m = np.linalg.inv(dct_m)
    return dct_m, idct_m


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def now_after_sync():
    sync()
    return time.perf_counter()


def gen_velocity(motion):
    return motion[:, 1:] - motion[:, :-1]


def update_lr(nb_iter, optimizer):
    current_lr = 1e-5 if nb_iter > 30000 else 3e-4
    for param_group in optimizer.param_groups:
        param_group["lr"] = current_lr
    return current_lr


def make_iterator(dataloader):
    while True:
        for batch in dataloader:
            yield batch


def percentile(values, pct):
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = int(round((len(ordered) - 1) * pct / 100.0))
    return ordered[idx]


def summarize(name, values):
    if not values:
        return None
    return {
        "stage": name,
        "count": len(values),
        "mean_ms": statistics.mean(values) * 1000.0,
        "median_ms": statistics.median(values) * 1000.0,
        "p90_ms": percentile(values, 90) * 1000.0,
        "min_ms": min(values) * 1000.0,
        "max_ms": max(values) * 1000.0,
    }


def profile_step(batch, model, optimizer, dct_m, idct_m, nb_iter, tb_writer):
    timings = {}

    h36m_motion_input, h36m_motion_target = batch
    t0 = now_after_sync()
    input_gpu = h36m_motion_input.cuda(non_blocking=True)
    if config.deriv_input:
        model_input = torch.matmul(dct_m[:, :, :config.motion.input_length], input_gpu.clone())
    else:
        model_input = input_gpu.clone()
    t1 = now_after_sync()
    timings["h2d_and_dct"] = t1 - t0

    motion_pred = model(model_input)
    motion_pred = torch.matmul(idct_m[:, :config.motion.input_length, :], motion_pred)
    if config.deriv_output:
        offset = input_gpu[:, -1:]
        motion_pred = motion_pred[:, :config.motion.target_length] + offset
    else:
        motion_pred = motion_pred[:, :config.motion.h36m_target_length]
    t2 = now_after_sync()
    timings["forward_and_idct"] = t2 - t1

    b, n, c = h36m_motion_target.shape
    target_gpu = h36m_motion_target.cuda(non_blocking=True)
    motion_pred_flat = motion_pred.reshape(b, n, 22, 3).reshape(-1, 3)
    target_flat = target_gpu.reshape(b, n, 22, 3).reshape(-1, 3)
    loss = torch.mean(torch.norm(motion_pred_flat - target_flat, 2, 1))

    if config.use_identity_loss:
        reverse_input = input_gpu[:, config.motion.target_length:, ].clone()
        reverse_input = torch.cat([reverse_input, target_gpu.reshape(b, config.motion.target_length, -1)], dim=1)
        reverse_idx = torch.arange(reverse_input.size(1) - 1, -1, -1, device=reverse_input.device).long()
        reverse_input = reverse_input[:, reverse_idx]
        reverse_model_input = torch.matmul(dct_m[:, :, :config.motion.input_length], reverse_input)
        pred_reverse = model(reverse_model_input)
        pred_reverse = torch.matmul(idct_m[:, :config.motion.input_length, :], pred_reverse)
        reverse_offset = reverse_input[:, -1:]
        pred_reverse = pred_reverse[:, :config.motion.target_length] + reverse_offset
        pred_reverse = pred_reverse.reshape(b, n, 22, 3).reshape(-1, 3)
        reverse_target_idx = torch.arange(config.motion.target_length - 1, -1, -1, device=reverse_input.device).long()
        reverse_target = reverse_input[:, reverse_target_idx]
        reverse_target = reverse_target.reshape(b, config.motion.target_length, 22, 3).reshape(-1, 3)
        reverse_loss = torch.mean(torch.norm(pred_reverse - reverse_target, 2, 1))
        loss = loss + config.reverse_weight * reverse_loss

    if config.use_relative_loss:
        motion_pred_seq = motion_pred_flat.reshape(b, n, 22, 3)
        dmotion_pred = gen_velocity(motion_pred_seq)
        motion_gt = target_flat.reshape(b, n, 22, 3)
        dmotion_gt = gen_velocity(motion_gt)
        dloss = torch.mean(torch.norm((dmotion_pred - dmotion_gt).reshape(-1, 3), 2, 1))
        loss = loss + dloss
    else:
        loss = loss.mean()
    t3 = now_after_sync()
    timings["loss_including_reverse_branch"] = t3 - t2

    if tb_writer is not None:
        tb_writer.add_scalar("Loss/angle", loss.detach().cpu().numpy(), nb_iter)
    t_writer_loss = now_after_sync()
    timings["tensorboard_loss_scalar"] = t_writer_loss - t3

    optimizer.zero_grad()
    loss.backward()
    t4 = now_after_sync()
    timings["backward"] = t4 - t_writer_loss

    optimizer.step()
    current_lr = update_lr(nb_iter, optimizer)
    t5 = now_after_sync()
    timings["optimizer_step"] = t5 - t4

    if tb_writer is not None:
        tb_writer.add_scalar("LR/train", current_lr, nb_iter)
    t_writer_lr = now_after_sync()
    timings["tensorboard_lr_scalar"] = t_writer_lr - t5

    _ = loss.item()
    t6 = time.perf_counter()
    timings["loss_item_sync"] = t6 - t_writer_lr
    timings["total_measured_step"] = t6 - t0
    return timings


def main():
    parser = argparse.ArgumentParser(description="Profile MY-AMHGCN train step stages.")
    parser.add_argument("--ablation-mode", default="baseline", choices=["baseline", "original", "mirror", "cross", "centric"])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num", type=int, default=64)
    parser.add_argument("--reverse-weight", type=float, default=0.0)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--writer-mode", default="project", choices=["project", "run-dir", "none"])
    parser.add_argument("--output-csv", default="profile_step_timing.csv")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    config._curUsed = config.h36m
    config.ablation_mode = args.ablation_mode
    config.motion_mlp.num_layers = args.num
    config.reverse_weight = args.reverse_weight
    config.batch_size = args.batch_size
    config.num_workers = args.num_workers
    config.motion.target_length = config.motion.target_length_train

    print("[ENV] torch:", torch.__version__, "cuda:", torch.version.cuda)
    print("[ENV] gpu:", torch.cuda.get_device_name(0))
    print("[PROFILE] mode:", args.ablation_mode, "batch:", args.batch_size, "steps:", args.steps, "warmup:", args.warmup, "workers:", args.num_workers, "writer:", args.writer_mode)
    print("[PROFILE] use_identity_loss:", config.use_identity_loss, "reverse_weight:", config.reverse_weight, "use_relative_loss:", config.use_relative_loss)

    dct_np, idct_np = get_dct_matrix(config.motion.input_length_dct)
    dct_m = torch.tensor(dct_np).float().cuda().unsqueeze(0)
    idct_m = torch.tensor(idct_np).float().cuda().unsqueeze(0)

    t_dataset0 = time.perf_counter()
    dataset = H36MDataset(config, split=0, data_aug=config.data_aug)
    t_dataset1 = time.perf_counter()
    print("[PROFILE] dataset_init_sec:", round(t_dataset1 - t_dataset0, 3), "samples:", len(dataset))

    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        drop_last=True,
        shuffle=True,
        pin_memory=True,
    )
    iterator = make_iterator(dataloader)

    t_model0 = time.perf_counter()
    model = Model(config).cuda()
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.cos_lr_max, weight_decay=config.weight_decay)
    sync()
    t_model1 = time.perf_counter()
    print("[PROFILE] model_init_sec:", round(t_model1 - t_model0, 3))

    tb_writer = None
    if args.writer_mode == "project":
        tb_writer = SummaryWriter()
    elif args.writer_mode == "run-dir":
        tb_writer = SummaryWriter(log_dir=args.output_csv + ".tb")

    timings_by_stage = defaultdict(list)
    rows = []
    total_steps = args.warmup + args.steps
    for step in range(total_steps):
        fetch_start = now_after_sync()
        batch = next(iterator)
        fetch_end = time.perf_counter()
        timings = profile_step(batch, model, optimizer, dct_m, idct_m, step, tb_writer)
        if step >= args.warmup:
            measured_step = step - args.warmup + 1
            timings_by_stage["fetch_batch"].append(fetch_end - fetch_start)
            for key, value in timings.items():
                timings_by_stage[key].append(value)
            row = {"step": measured_step, "fetch_batch": fetch_end - fetch_start}
            row.update(timings)
            rows.append(row)
        if (step + 1) % 20 == 0:
            print("[PROFILE] completed raw step", step + 1, "of", total_steps)

    stage_order = [
        "fetch_batch",
        "h2d_and_dct",
        "forward_and_idct",
        "loss_including_reverse_branch",
        "tensorboard_loss_scalar",
        "backward",
        "optimizer_step",
        "tensorboard_lr_scalar",
        "loss_item_sync",
        "total_measured_step",
    ]
    summaries = [summarize(stage, timings_by_stage[stage]) for stage in stage_order]
    summaries = [item for item in summaries if item is not None]

    print("\n[PROFILE SUMMARY]")
    for item in summaries:
        print(
            "{stage}: mean={mean_ms:.3f}ms median={median_ms:.3f}ms p90={p90_ms:.3f}ms min={min_ms:.3f}ms max={max_ms:.3f}ms count={count}".format(**item)
        )

    with open(args.output_csv, "w", newline="") as handle:
        fieldnames = ["step", "fetch_batch"] + [stage for stage in stage_order if stage != "fetch_batch"]
        csv_writer = csv.DictWriter(handle, fieldnames=fieldnames)
        csv_writer.writeheader()
        for row in rows:
            csv_writer.writerow(row)
    print("[PROFILE] wrote", args.output_csv)
    if tb_writer is not None:
        tb_writer.close()


if __name__ == "__main__":
    main()
