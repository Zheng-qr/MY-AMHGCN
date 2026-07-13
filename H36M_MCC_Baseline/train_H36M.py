import argparse
import json
import os, sys
import numpy as np
import copy
import time

from models.config import config
from models.HypergraphModel import HypergraphRep as Model
from datasets_setting.h36m import Datasets as H36MDataset
from datasets_setting.h36m_eval import Datasets as H36MEval
from datasets_setting.occlusion import H36M_OCCLUSION_CHOICES

from test_H36M import results_keys
from test_H36M import test

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('--exp-name', type=str, default=None, help='=exp name')
parser.add_argument('--temporal-only', action='store_true', help='=temporal only')
parser.add_argument('--spatial-fc', action='store_true', help='=use only spatial fc')
parser.add_argument('--num', type=int, default=64, help='=num of blocks')
parser.add_argument('--weight', type=float, default=1., help='=loss weight')
parser.add_argument('--reverse_weight', type=float, default=0., help='=the weight of the reverse loss')
parser.add_argument('--iter', type=int, default=40000, help='=iter number')
parser.add_argument('--batch-size', type=int, default=None, help='=optional batch size override for platform probes')
parser.add_argument('--occlusion-part', type=str, default='none', choices=H36M_OCCLUSION_CHOICES,
                    help='=zero one H36M 22-joint body part in training inputs only')
parser.add_argument('--run-id', type=str, default=None,
                    help='=outer formal-run identifier used in logs and checkpoints')

# ================= 新增命令行参数 =================
parser.add_argument('--ablation-mode', type=str, default='original', 
                    choices=['baseline', 'original', 'mirror', 'cross', 'centric'], 
                    help='=Choose ablation study mode')

args = parser.parse_args()

config._curUsed=config.h36m
config.motion_mlp.spatial_fc_only = args.spatial_fc
config.motion_mlp.num_layers = args.num
if args.batch_size is not None:
    config.batch_size = args.batch_size
config.reverse_weight=args.reverse_weight
config.cos_lr_total_iters=args.iter
config.ablation_mode = args.ablation_mode # 写入Config传给模型
config.occlusion_part = args.occlusion_part
if config.cos_lr_total_iters < 1:
    raise ValueError("--iter must be at least 1")
if config.batch_size < 1:
    raise ValueError("--batch-size must be at least 1")
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available; refusing to start a formal GPU training run")

current_train_id = time.strftime("%Y_%m_%d_%HH_%MM_%SS", time.localtime())
script_name = os.path.basename(sys.argv[0])[:-3]
raw_run_id = args.run_id or os.environ.get("RUN_ID") or current_train_id
run_id = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in raw_run_id)
if not run_id:
    raise ValueError("--run-id must contain at least one letter or number")

# ================= 加上 ablation_mode 防止日志覆盖 =================
exp_name="{}_{}_occ_{}_run{}_{}.txt".format(script_name, config.ablation_mode, config.occlusion_part, run_id, current_train_id)
log_name = '{}_{}_occ_{}_bs{}_num{}_reverseweight{}_run{}_{}'.format(script_name, config.ablation_mode, config.occlusion_part, config.batch_size,config.motion_mlp.num_layers,config.reverse_weight,run_id,current_train_id)

ckpt = os.path.join(config.checkpoint, log_name)
if not os.path.isdir(ckpt):
    os.makedirs(ckpt)

log_dir=os.path.join(ckpt,exp_name)
metadata_path = os.path.join(ckpt, 'run_metadata.json')
acc_log = open(log_dir, 'a', encoding='utf-8', buffering=1)
writer = SummaryWriter(log_dir=os.path.join('runs', run_id, '{}_occ_{}'.format(config.ablation_mode, config.occlusion_part)))

def write_run_metadata(status, completed_iterations=0, best_validation_error=None):
    metadata = {
        'run_id': run_id,
        'train_id': current_train_id,
        'status': status,
        'completed_iterations': completed_iterations,
        'target_iterations': config.cos_lr_total_iters,
        'ablation_mode': config.ablation_mode,
        'occlusion_part': config.occlusion_part,
        'batch_size': config.batch_size,
        'num_layers': config.motion_mlp.num_layers,
        'reverse_weight': config.reverse_weight,
        'best_validation_error': best_validation_error,
        'checkpoint_dir': os.path.abspath(ckpt),
        'updated_at': time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime()),
    }
    temp_path = metadata_path + '.tmp'
    with open(temp_path, 'w', encoding='utf-8') as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write('\n')
    os.replace(temp_path, metadata_path)

write_run_metadata('initializing')

for key in config :
    print(key,":",config[key])
    acc_log.write(''.join(str(key)+' : '+ str(config[key]) + '\n'))

def get_dct_matrix(N):
    dct_m = np.eye(N)
    for k in np.arange(N):
        for i in np.arange(N):
            w = np.sqrt(2 / N)
            if k == 0:
                w = np.sqrt(1 / N)
            dct_m[k, i] = w * np.cos(np.pi * (i + 1 / 2) * k / N)
    idct_m = np.linalg.inv(dct_m)
    return dct_m, idct_m

dct_m,idct_m = get_dct_matrix(config.motion.input_length_dct)
dct_m = torch.tensor(dct_m).float().cuda().unsqueeze(0)
idct_m = torch.tensor(idct_m).float().cuda().unsqueeze(0)

def update_lr_multistep(nb_iter, total_iter, max_lr, min_lr, optimizer) :
    if nb_iter > 30000:
        current_lr = 1e-5
    else:
        current_lr = 3e-4

    for param_group in optimizer.param_groups:
        param_group["lr"] = current_lr

    return optimizer, current_lr

def gen_velocity(m):
    dm = m[:, 1:] - m[:, :-1]
    return dm

def train_step(h36m_motion_input, h36m_motion_target, model, optimizer, nb_iter, total_iter, max_lr, min_lr) :
    if config.deriv_input:
        b,n,c = h36m_motion_input.shape
        h36m_motion_input_ = h36m_motion_input.clone()
        h36m_motion_input_ = torch.matmul(dct_m[:, :, :config.motion.input_length], h36m_motion_input_.cuda())
    else:
        h36m_motion_input_ = h36m_motion_input.clone()

    motion_pred = model(h36m_motion_input_.cuda())
    motion_pred = torch.matmul(idct_m[:, :config.motion.input_length, :], motion_pred)

    if config.deriv_output:
        offset = h36m_motion_input[:, -1:].cuda()
        motion_pred = motion_pred[:, :config.motion.target_length] + offset
    else:
        motion_pred = motion_pred[:, :config.motion.h36m_target_length]

    b,n,c = h36m_motion_target.shape
    motion_pred = motion_pred.reshape(b,n,22,3).reshape(-1,3)
    h36m_motion_target = h36m_motion_target.cuda().reshape(b,n,22,3).reshape(-1,3)
    loss = torch.mean(torch.norm(motion_pred - h36m_motion_target, 2, 1))

    if config.use_identity_loss:
        h36m_motion_input_reverse = h36m_motion_input[:, config.motion.target_length:, ].clone().cuda()
        h36m_motion_input_reverse = torch.cat([h36m_motion_input_reverse, h36m_motion_target.reshape(b,config.motion.target_length,-1)], dim=1)
        reverse_input_idx = [i for i in range(h36m_motion_input_reverse.size(1) - 1, -1, -1)]
        reverse_input_idx = torch.LongTensor(reverse_input_idx)
        h36m_motion_input_reverse = h36m_motion_input_reverse[:,reverse_input_idx]
        h36m_motion_input_reverse_ = torch.matmul(dct_m[:, :, :config.motion.input_length], h36m_motion_input_reverse.cuda())
        motion_pred_reverse = model(h36m_motion_input_reverse_.cuda())
        motion_pred_reverse = torch.matmul(idct_m[:, :config.motion.input_length, :], motion_pred_reverse)
        reverse_offset = h36m_motion_input_reverse[:, -1:].cuda()
        motion_pred_reverse = motion_pred_reverse[:, :config.motion.target_length] + reverse_offset
        motion_pred_reverse = motion_pred_reverse.reshape(b, n, 22, 3).reshape(-1, 3)
        h36m_motion_target_reverse=h36m_motion_input[:, :config.motion.target_length, ].clone().cuda()
        reverse_target_idx = [i for i in range(h36m_motion_target_reverse.size(1) - 1, -1, -1)]
        reverse_target_idx = torch.LongTensor(reverse_target_idx)
        h36m_motion_input_reverse = h36m_motion_input_reverse[:,reverse_target_idx]
        h36m_motion_input_reverse = h36m_motion_input_reverse.cuda().reshape(b, config.motion.target_length, 22, 3).reshape(-1, 3)
        reverse_loss = torch.mean(torch.norm(motion_pred_reverse - h36m_motion_input_reverse, 2, 1))
        loss=loss+config.reverse_weight*reverse_loss

    if config.use_relative_loss:
        motion_pred = motion_pred.reshape(b,n,22,3)
        dmotion_pred = gen_velocity(motion_pred)
        motion_gt = h36m_motion_target.reshape(b,n,22,3)
        dmotion_gt = gen_velocity(motion_gt)
        dloss = torch.mean(torch.norm((dmotion_pred - dmotion_gt).reshape(-1,3), 2, 1))
        loss = loss + dloss
    else:
        loss = loss.mean()

    writer.add_scalar('Loss/angle', loss.detach().cpu().numpy(), nb_iter)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    optimizer, current_lr = update_lr_multistep(nb_iter, total_iter, max_lr, min_lr, optimizer)
    writer.add_scalar('LR/train', current_lr, nb_iter)

    return loss.item(), optimizer, current_lr

model = Model(config)
model.train()
model.cuda()

config.motion.target_length = config.motion.target_length_train
dataset = H36MDataset(config,split=0, data_aug=config.data_aug)

shuffle = True
sampler = None
dataloader = DataLoader(dataset, batch_size=config.batch_size, num_workers=config.num_workers, drop_last=True, sampler=sampler, shuffle=shuffle, pin_memory=True)

eval_config = copy.deepcopy(config)
eval_config.motion.target_length = eval_config.motion.target_length_eval
shuffle = False

val_config = copy.deepcopy(config)
val_config.motion.target_length = val_config.motion.target_length_eval
val_dataset = H36MEval(val_config,split=2, data_aug=False)
val_shuffle = False
val_sampler = None
val_dataloader = DataLoader(val_dataset, batch_size=128,num_workers=0, drop_last=False, sampler=val_sampler, shuffle=val_shuffle, pin_memory=True)

actions = ["walking", "eating", "smoking", "discussion", "directions",
           "greeting", "phoning", "posing", "purchases", "sitting",
           "sittingdown", "takingphoto", "waiting", "walkingdog",
           "walkingtogether"]
eval_config = copy.deepcopy(config)
eval_config.motion.target_length = eval_config.motion.target_length_eval
shuffle = False

test_data = dict()
for act in actions:
    test_dataset = H36MEval(eval_config,actions=[act],split=2, data_aug=False)
    test_data[act] = DataLoader(test_dataset, batch_size=128,num_workers=0, drop_last=False,sampler=sampler, shuffle=shuffle, pin_memory=True)

optimizer = torch.optim.Adam(model.parameters(),  lr=config.cos_lr_max,  weight_decay=config.weight_decay)

nb_iter = 0
avg_loss = 0.
avg_lr = 0.
err_best = 10000

write_run_metadata('running', nb_iter)
while nb_iter < config.cos_lr_total_iters:
    for (h36m_motion_input, h36m_motion_target) in dataloader:
        if nb_iter >= config.cos_lr_total_iters:
            break
        model.train()
        loss, optimizer, current_lr = train_step(h36m_motion_input, h36m_motion_target, model, optimizer, nb_iter, config.cos_lr_total_iters, config.cos_lr_max, config.cos_lr_min)
        if not np.isfinite(loss):
            write_run_metadata('failed_non_finite_loss', nb_iter, None if err_best == 10000 else err_best)
            raise FloatingPointError('Non-finite loss at iteration {}: {}'.format(nb_iter + 1, loss))
        avg_loss += loss
        avg_lr += current_lr
        current_iter = nb_iter + 1
        # Count the optimizer update before any validation branch can continue.
        nb_iter = current_iter
        
        if current_iter % config.print_every ==  0 :
            avg_loss = avg_loss / config.print_every
            avg_lr = avg_lr / config.print_every
            print('iter:{}   loss:{}'.format(current_iter, avg_loss))
            avg_loss = 0.0
            avg_lr = 0.0
            write_run_metadata('running', nb_iter, None if err_best == 10000 else err_best)

        if current_iter % (config.save_every * 5) == 0:
            print('iter:', current_iter)
            model.eval()

            valid_value= test(val_config, model, val_dataloader)
            validation_error = float(np.mean(valid_value))
            if not np.isfinite(validation_error):
                write_run_metadata('failed_non_finite_validation', nb_iter, None if err_best == 10000 else err_best)
                raise FloatingPointError('Non-finite validation error at iteration {}'.format(current_iter))
            validation_improved = validation_error < err_best
            if validation_improved:
                err_best = validation_error
            else:
                print('[VAL] iter:{} no improvement ({:.6f} >= {:.6f}); training continues'.format(current_iter, validation_error, err_best))
                write_run_metadata('running', nb_iter, None if err_best == 10000 else err_best)

            if validation_improved:
                errs = np.zeros([len(actions) + 1, len(results_keys)])
                for i, act in enumerate(actions):
                    errs[i] = test(eval_config, model, test_data[act])
                errs[-1] = np.mean(errs[:-1], axis=0)
                print("Mean Error:",errs[-1])

            # ================= 新增：将验证集的平均误差记录到 TensorBoard =================
                writer.add_scalar('Val_Error/Mean_MPJPE', np.mean(errs[-1]), current_iter)
            # =========================================================================
                        
                acc_log.write(''.join(str(current_iter) + '\n'))
                line = ''
                err_name=''
                for ii in errs[-1]:
                    line += str('{:.3f}'.format(ii)) + ' '
                    err_name += str('{:.3f}'.format(ii)) + '_'
                line += '\n'
                err_name = err_name[:-1]
                acc_log.write(''.join(line))
                checkpoint_path = config.checkpoint + '/' + log_name+ '/' + 'iter-' + str(current_iter) +'-AverageEror:'+err_name+ '.pth'
                checkpoint_temp = checkpoint_path + '.tmp'
                torch.save(model.state_dict(), checkpoint_temp)
                os.replace(checkpoint_temp, checkpoint_path)
                print('[CHECKPOINT]', checkpoint_path)
                write_run_metadata('running', nb_iter, err_best)
            model.train()

        if nb_iter >= config.cos_lr_total_iters :
            break

write_run_metadata('success', nb_iter, None if err_best == 10000 else err_best)
acc_log.close()
writer.close()
