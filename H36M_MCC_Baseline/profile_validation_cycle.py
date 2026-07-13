import argparse
import csv
import copy
import os
import sys
import time
import types

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.config import config
from models.HypergraphModel import HypergraphRep as Model
from datasets_setting.h36m_eval import Datasets as H36MEval
from test_H36M import results_keys, test


ACTIONS = [
    "walking",
    "eating",
    "smoking",
    "discussion",
    "directions",
    "greeting",
    "phoning",
    "posing",
    "purchases",
    "sitting",
    "sittingdown",
    "takingphoto",
    "waiting",
    "walkingdog",
    "walkingtogether",
]


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(label, fn):
    sync()
    start = time.perf_counter()
    value = fn()
    sync()
    elapsed = time.perf_counter() - start
    print("[PROFILE] {} sec {:.3f}".format(label, elapsed))
    return value, elapsed


def make_loader(dataset, batch_size):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=0,
        drop_last=False,
        sampler=None,
        shuffle=False,
        pin_memory=True,
    )


def write_csv(path, fieldnames, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description="Profile one H36M validation cycle.")
    parser.add_argument("--ablation-mode", default="baseline", choices=["baseline", "original", "mirror", "cross", "centric"])
    parser.add_argument("--num", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--model-pth", default=None)
    parser.add_argument("--output-dir", default="validation_profile_runs/default")
    parser.add_argument("--disable-visualization", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    os.makedirs(args.output_dir, exist_ok=True)

    config._curUsed = config.h36m
    config.motion_mlp.num_layers = args.num
    config.ablation_mode = args.ablation_mode
    config.motion.target_length = config.motion.target_length_eval

    print("[ENV] torch:", torch.__version__, "cuda:", torch.version.cuda)
    print("[ENV] gpu:", torch.cuda.get_device_name(0))
    print("[PROFILE] mode:", args.ablation_mode, "num:", args.num, "batch:", args.batch_size)
    print("[PROFILE] disable_visualization:", args.disable_visualization)
    print("[PROFILE] output:", args.output_dir)

    if args.disable_visualization:
        vis_module = types.ModuleType("vis_utils")
        vis_module.plot_3d_skeleton = lambda *unused_args, **unused_kwargs: None
        sys.modules["vis_utils"] = vis_module

    def build_model():
        model = Model(config)
        if args.model_pth:
            state_dict = torch.load(args.model_pth)
            model.load_state_dict(state_dict, strict=True)
            print("[PROFILE] loaded model:", args.model_pth)
        model.eval()
        model.cuda()
        return model

    model, model_init_sec = timed("model_init", build_model)

    val_config = copy.deepcopy(config)
    val_config.motion.target_length = val_config.motion.target_length_eval

    def build_val_dataset():
        dataset = H36MEval(val_config, split=2, data_aug=False)
        return dataset, make_loader(dataset, args.batch_size)

    (val_dataset, val_dataloader), val_dataset_init_sec = timed("val_dataset_init", build_val_dataset)
    print("[PROFILE] val samples:", len(val_dataset), "batches:", len(val_dataloader))

    def run_val():
        return test(val_config, model, val_dataloader)

    val_result, val_test_sec = timed("val_test_all_actions", run_val)
    print("[PROFILE] val result:", val_result)

    eval_config = copy.deepcopy(config)
    eval_config.motion.target_length = eval_config.motion.target_length_eval

    action_rows = []
    dataset_rows = []
    errs = np.zeros([len(ACTIONS) + 1, len(results_keys)])

    for idx, action in enumerate(ACTIONS):
        def build_action_dataset(action_name=action):
            dataset = H36MEval(eval_config, actions=[action_name], split=2, data_aug=False)
            return dataset, make_loader(dataset, args.batch_size)

        (action_dataset, action_loader), dataset_sec = timed("dataset_{}".format(action), build_action_dataset)
        dataset_rows.append({
            "action": action,
            "dataset_init_sec": dataset_sec,
            "samples": len(action_dataset),
            "batches": len(action_loader),
        })

        def run_action(loader=action_loader):
            return test(eval_config, model, loader)

        action_result, action_sec = timed("test_{}".format(action), run_action)
        errs[idx] = action_result
        action_rows.append({
            "action": action,
            "test_sec": action_sec,
            "samples": len(action_dataset),
            "batches": len(action_loader),
            "result": " ".join(str(x) for x in action_result),
        })
        print("[PROFILE] action:", action, "sec:", round(action_sec, 3), "result:", action_result)

    errs[-1] = np.mean(errs[:-1], axis=0)
    full_action_test_sec = sum(row["test_sec"] for row in action_rows)
    full_dataset_init_sec = sum(row["dataset_init_sec"] for row in dataset_rows)
    train_cycle_test_sec = val_test_sec + full_action_test_sec

    summary_rows = [
        {"metric": "model_init_sec", "value": model_init_sec},
        {"metric": "val_dataset_init_sec", "value": val_dataset_init_sec},
        {"metric": "val_test_sec", "value": val_test_sec},
        {"metric": "action_dataset_init_total_sec", "value": full_dataset_init_sec},
        {"metric": "full_action_test_total_sec", "value": full_action_test_sec},
        {"metric": "train_validation_cycle_test_only_sec", "value": train_cycle_test_sec},
    ]

    write_csv(
        os.path.join(args.output_dir, "validation_profile_summary.csv"),
        ["metric", "value"],
        summary_rows,
    )
    write_csv(
        os.path.join(args.output_dir, "validation_action_timing.csv"),
        ["action", "test_sec", "samples", "batches", "result"],
        action_rows,
    )
    write_csv(
        os.path.join(args.output_dir, "validation_dataset_timing.csv"),
        ["action", "dataset_init_sec", "samples", "batches"],
        dataset_rows,
    )

    print("\n[PROFILE SUMMARY]")
    for row in summary_rows:
        print("{}: {:.3f}".format(row["metric"], float(row["value"])))
    print("Mean Error:", errs[-1])
    print("[PROFILE] wrote:", args.output_dir)


if __name__ == "__main__":
    main()
