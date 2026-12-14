import os

import argparse
import functools
import time
import datetime

import torch
import tqdm
import yaml

import data
import models_dst as models

import jiwer
import compute_metrics
from torch.utils.tensorboard import SummaryWriter

import accelerate
import build_model
from accelerate.utils import InitProcessGroupKwargs
from datetime import timedelta

try:
    import flash_attn
    print(f'Using flash_attn version {flash_attn.__version__}')
except ImportError:
    flash_attn = None
    
print("HF datasets cache", os.environ.get('HF_DATASETS_CACHE', ''))
print("hf home", os.environ.get('HF_HOME', ''))
hf_dataset_path = os.environ.get('DATA_DIR', '')
if not hf_dataset_path:
    hf_dataset_path = os.environ.get('HF_HOME', '') + '/modules/datasets_modules/datasets'

def lr_lambda_linear_with_min_lr(step, args):
    peak_lr = args.peak_lr
    min_lr = peak_lr * args.min_lr_ratio
    if step < args.warmup_steps:
        return step / args.warmup_steps
    slope = (peak_lr - min_lr) / (args.max_steps - args.warmup_steps)
    intercept = peak_lr - slope * args.warmup_steps
    current_lr = - slope * step + intercept
    return max(current_lr, min_lr) / peak_lr


def lr_lambda_cosine_with_min_lr(step, args):
    peak_lr = args.peak_lr
    min_lr = peak_lr * args.min_lr_ratio
    if step < args.warmup_steps:
        return step / args.warmup_steps
    slope = (peak_lr - min_lr) / 2
    intercept = min_lr
    current_lr = - slope * (1 + torch.cos(
        torch.tensor(step - args.warmup_steps) / (
                args.max_steps - args.warmup_steps) * torch.pi)).item() + intercept
    return current_lr / peak_lr


def lr_lambda(step, args):
    if args.scheduler == 'linear':
        return lr_lambda_linear_with_min_lr(step, args)
    return lr_lambda_cosine_with_min_lr(step, args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no_cuda', action='store_true',
                        help='do not use cuda even if it is available')
    # parser.add_argument('--num_heads', type=int, default=16,
    #                     help='number of attention heads')
    # parser.add_argument('--ff_size', type=int, default=2048,
    #                     help='feed forward size in transformer model')
    # parser.add_argument('--num_layers', type=int, default=10,
    #                     help='number of layers in transformer model')
    # parser.add_argument('--max_len', type=int, default=10000,
    #                     help='maximum allowed length of input sequence')
    # parser.add_argument('--dropout', type=float, default=0,
    #                     help='dropout probability in transformer model')

    parser.add_argument('--dataloader_num_workers', type=int, default=2,
                        help='number of workers for dataloader')
    parser.add_argument('--dataloader_num_workers_val', type=int, default=2,
                        help='number of workers for val dataloader')
    parser.add_argument('--validation_steps', type=int, default=1000,
                        help='number of steps between validation runs')
    parser.add_argument('--save_steps', type=int, default=1000,
                        help='number of steps between saving model checkpoints')
    parser.add_argument('--warmup_steps', type=int, default=1000,
                        help='number of steps for linear warmup')
    parser.add_argument('--early_stopping_patience', type=int, default=5,
                        help='number of validation runs to wait before early stopping')
    parser.add_argument('--max_steps', type=int, default=50000,
                        help='maximum number of steps to train for')
    parser.add_argument('--scheduler', type=str, default='linear', choices=['linear', 'cosine'],
                        help='learning rate scheduler to use')
    parser.add_argument('--per_device_train_asr_batch_size', type=int, default=8,
                        help='asr batch size per device for training')
    parser.add_argument('--per_device_train_text_batch_size', type=int, default=8,
                        help='text batch size per device for training')
    parser.add_argument('--per_device_eval_batch_size', type=int, default=8,
                        help='batch size per device for evaluation')
    parser.add_argument('--accumulation_steps', type=int, default=1,
                        help='number of steps to accumulate gradients for')

    parser.add_argument('--peak_connector_lr', type=float, default=5e-4,
                        help='peak connector learning rate')
    parser.add_argument('--peak_lm_lr', type=float, default=5e-4,
                        help='peak lm learning rate')
    parser.add_argument('--peak_lr', type=float, default=1e-4,
                        help='peak encoder learning rate')
    parser.add_argument('--peak_text_encoder_lr', type=float, default=5e-4,
                        help = 'peak text encoder learning rate')
    parser.add_argument('--min_lr_ratio', type=float, default=0.4,
                        help='minimum learning rate as a ratio of peak learning rate')
    parser.add_argument('--use_llm_emb', action='store_true',
                        help = "set to True if you don't want to initialize new embeddings in the Text Encoder")
    # parser.add_argument('--bos_token', type=str, default=None, 
    #                     help="bos_token for lm, if None takes eos token from tokenizer")
    parser.add_argument('--weight_decay', type=float, default=0,
                        help='weight decay')
    parser.add_argument('--max_grad_value', type=float, default=5.0,
                        help='maximum absolute gradient value for gradient clipping')
    parser.add_argument('--decode_checkpoint', type=str, default='best',
                        help='checkpoint to use for decoding')
    parser.add_argument('--output_dir', type=str, default='models',
                        help='output directory to save model checkpoints and generated outputs')
    parser.add_argument('--resume', action='store_true',
                        help='resume training from latest')

    parser.add_argument('--log_dir', type=str, default=None,
                        help='log runs dir')

    parser.add_argument('--datasets_config', type=str, default=None,
                        help='datasets yaml file path')
    # parser.add_argument('--encoder_model_name', type=str, default='microsoft/wavlm-large',
    #                     help='encoder model name')
    # parser.add_argument('--lm_model_name', type=str, default="allenai/OLMo-1B-hf",
    #                     help='lm name as string')

    parser.add_argument('--pretrained_dir', type=str, default=None,
                        help='pretrained connector and encoder dir: takes models from this dir')
    parser.add_argument('--train_encoder', action='store_true',
                        help='train encoder')
    parser.add_argument('--train_lm', action='store_true',
                        help='train lm')
    parser.add_argument('--freeze_text_encoder', action='store_true',
                        help='freeze text encoder')
    parser.add_argument('--text_input', action='store_true',
                        help='use text and audio input for training, if False use audio input')
    parser.add_argument('--train_with_asr_text', action='store_true',
                        help='use text input from asr dataset for training, aligned with speech training, if False use text input from text dataset')
    parser.add_argument('--mse_loss', action='store_true',
                        help='only use in case asr text is true and text input is true, this will use mse loss between hidden states of text encoder and connector')
    parser.add_argument('--last_layer_mse', action='store_true',
                        help='only use in case asr text is true, text inpèut is true, and mse loss is true, this will use mse loss between last layer hidden states of text encoder and connector')
    parser.add_argument('--encoder_eval', action='store_true',
                        help='eval mode for encoder during training, if False train mode')
    parser.add_argument('--connector_eval', action='store_true',
                        help='eval mode for connector during training, if False train mode')
    parser.add_argument('--lm_eval', action='store_true',
                        help='eval mode for lm during training, if False train mode')
    parser.add_argument('--text_encoder_eval', action='store_true',
                        help='eval mode for text encoder during training, if False train mode')

    parser.add_argument('--text_weight', type=float, default=0.5,
                        help='weight for text encoder loss')
    parser.add_argument('--mse_weight', type=float, default=0.125,
                        help='weight for Mse loss')
    # parser.add_argument('--mask_rate', type=float, default=0.5,
    #                     help='mask rate for text encoder')
    # parser.add_argument('--text_encoder_dim', type=int, default=512,
    #                     help='text encoder dimension')
    # parser.add_argument('--connector_layers', type = int, default = 2,
    #                     help = 'number of connector layers')
    # parser.add_argument('--text_encoder_layers', type = int, default = 2,
    #                     help = 'number of text encoder layers')
    # parser.add_argument('--lora_rank', type=int,
    #                     help='rank of LoRA layers in connector model')
    parser.add_argument('--dataset_for_choosing_checkpoint',
                        help='validation dataset fo choosing the best checkpoint.'
                        'If unspecified, defaults to the validation dataset in the yaml')
    parser.add_argument('--mse_loss_logit', action='store_true', help = 'trai with mse loss calculated on logits')
    parser.add_argument('--no_text_encoder', action='store_true', default=False, help='do not use Text encoder')
    # parser.add_argument('--quantization_level', type=str, default='none',
    #                     choices=['none', '4bit', '8bit'],
    #                     help='Quantization level to use for the language model. Default is no quantization.')

    parser.add_argument('--model_config', type=str, help='path to config file with model components and their parameters')
    parser.add_argument('--ontology_config', type=str, help='path to config file with ontology parameters')
    parser.add_argument('--augment_config', type=str, help='path to config file with augmentation parameters')
    
    parser.add_argument('--augment', action='store_true', default=False, help='use data augmentation for audio input, settings in augment.yaml')
    parser.add_argument('--use_ontology', action='store_true', default=False, help='use ontology information for training')
    
    parser.add_argument('--use_dataset_weighting', action='store_true', default=False, help='use dataset weighting for training, must be as key in datasets_config')
    parser.add_argument('--use_kv_cache', action='store_true', default=False, help='use kv cache, swap context and audio for faster inference')
    parser.add_argument('--normalize_trans', action='store_true', help='normalize to literal numbers transcripts and context')
    
    
    args = parser.parse_args()
    torch.set_float32_matmul_precision('high')
    
    def place_holder_fn(x):
        pass

  #  init_process_kwargs = InitProcessGroupKwargs(timeout=timedelta(hours=1))
    
    init_process_kwargs = InitProcessGroupKwargs(timeout=timedelta(hours=1))
    accelerator = accelerate.Accelerator(kwargs_handlers=[init_process_kwargs])
    #ONLY AT INFERENCE!! ,dataloader_config=DataLoaderConfiguration(even_batches=False),)
        
    print("CUDA_VISIBLE_DEVICES:", os.environ.get('CUDA_VISIBLE_DEVICES', ''))
    _x = torch.tensor([1.0], device=accelerator.device, dtype=torch.bfloat16)

    device = accelerator.device
    print(f'Using device: {device} - index: {accelerator.process_index}')
    n_gpus = accelerator.num_processes

    if accelerator.is_main_process:
        writer = SummaryWriter(log_dir=args.log_dir)
    else:
        writer = None
        
    input_args = {}
    for arg in vars(args):
        accelerator.print(f'{arg}: {getattr(args, arg)}')
        input_args[f'{arg}'] = f'{getattr(args, arg)}'
    
    model_config = yaml.load(open(args.model_config), Loader=yaml.FullLoader)
    model, tokenizer, lora_config, lm_config, best_slot_k_f1, all_metrics = build_model.main(
        model_config, args.pretrained_dir, args.output_dir, resume=args.resume, device=device,
        text_input=(args.text_input and not args.no_text_encoder))
    bos_token = lm_config.get('bos_token')
    lora_rank = model_config.get('lora_rank')
    if not args.train_encoder:
        model.freeze_encoder()
    if not args.train_lm and lora_rank is None:
        model.freeze_lm()

    parameters_to_train = [{"params": model.connector.parameters(), "lr": args.peak_connector_lr, "weight_decay": args.weight_decay}]
    if args.train_encoder:
        parameters_to_train += [{"params": model.encoder.parameters(), "lr": args.peak_lr,"weight_decay": args.weight_decay}]
    if args.text_input and not args.freeze_text_encoder and not args.no_text_encoder:
        parameters_to_train += [{"params": model.text_encoder.parameters(), "lr": args.peak_text_encoder_lr,"weight_decay": args.weight_decay}]
    if args.train_lm:
        parameters_to_train += [{"params": model.lm.parameters(),"lr": args.peak_lm_lr,"weight_decay": args.weight_decay}]
    if lora_rank is not None:
        parameters_to_train += [{"params": [p for p in model.lm.parameters() if p.requires_grad], "lr": args.peak_lr,"weight_decay": args.weight_decay}]

    accelerator.print(model.config)
    accelerator.print(model)
    accelerator.print("Trainable parameters")
    accelerator.print([_k for (_k, _p) in accelerator.unwrap_model(model).named_parameters() if _p.requires_grad])
    
    accelerator.print(f'Number of total parameters: {sum(p.numel() for p in model.parameters())}')
    accelerator.print(f'Number of trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}')
    batch_asr_size = n_gpus*args.per_device_train_asr_batch_size*args.accumulation_steps
    batch_text_size =  n_gpus*args.per_device_train_text_batch_size*args.accumulation_steps
    accelerator.print(f'TEXT Batch size: {batch_text_size}')           
    accelerator.print(f'ASR Batch size: {batch_asr_size}')        

    datasets_config = yaml.load(open(args.datasets_config), Loader=yaml.FullLoader)

    # if accelerator.is_main_process:
    #     dset_train_s = data.load_from_config('train', datasets_config, hf_dataset_path, tokenizer,
    #                                               accelerator=accelerator, do_filter=True)
    #     if args.text_input:
    #         dset_train_t = data.load_from_config('text_train', datasets_config, hf_dataset_path, tokenizer,
    #                                                   accelerator=accelerator, do_filter=True)
    #     dset_valid = data.load_from_config('validation', datasets_config, hf_dataset_path, tokenizer,
    #                                             accelerator=accelerator, do_filter=True) # dictonary ["commonvoice": ..., "librispeech": ... etc]
    
    # accelerator.wait_for_everyone()
    with accelerator.main_process_first():

        dset_train_s = data.load_from_config('train', datasets_config, hf_dataset_path, tokenizer,
                                                    accelerator=accelerator, do_filter=True, return_weights=False)
                    
        if args.text_input:    
            if args.use_dataset_weighting:
                dset_train_t, weights = data.load_from_config('text_train', datasets_config, hf_dataset_path, tokenizer,
                                                        accelerator=accelerator, do_filter=True, return_weights=True)
            else:
                dset_train_t = data.load_from_config('text_train', datasets_config, hf_dataset_path, tokenizer,
                                                        accelerator=accelerator, do_filter=True, return_weights=False)
        dset_valid = data.load_from_config('validation', datasets_config, hf_dataset_path, tokenizer,
                                                accelerator=accelerator, do_filter=True, return_weights=False) # dictonary ["commonvoice": ..., "librispeech": ... etc]
    if args.resume:
        ontology_config = os.path.join(args.output_dir, "ontology_config.yaml")
        augment_config = os.path.join(args.output_dir, "augment_config.yaml")
    elif args.pretrained_dir:
        ontology_config = os.path.join(args.pretrained_dir, "ontology_config.yaml")
        augment_config = os.path.join(args.pretrained_dir, "augment_config.yaml")
    else:
        ontology_config = args.ontology_config
        augment_config = args.augment_config
    
    if args.use_ontology:
        train_asr_ontology = data.build_ontology(dset_train_s, ontology_config)
        yaml.dump(train_asr_ontology['cfg'], open(os.path.join(args.output_dir, "ontology_config.yaml"), "w"))
    else:
        train_asr_ontology = None
    train_asr_data = data.DialogDatasetHF(dset_train_s, tokenizer, bos_token, ontology=train_asr_ontology)
    
    if args.text_input:
        if args.use_ontology:
            train_text_ontology = data.build_ontology(dset_train_t,  ontology_config)
        else:
            train_text_ontology = None
        train_text_data = data.TextDialogDatasetHF(dset_train_t, tokenizer, bos_token, ontology=train_text_ontology, augment_config=augment_config if args.augment else None)
        if args.augment:
            yaml.dump(train_text_data.augment_config, open(os.path.join(args.output_dir, "augment_config.yaml"), "w"))
        

    val_subsets = {}
    for k, v in dset_valid.items():
        if args.use_ontology:
            val_ontology = data.build_ontology(v,  ontology_config)
            # val_ontology = train_asr_ontology
        else:
            val_ontology = None
        val_subsets[k] = data.DialogDatasetHF({k:v}, tokenizer, bos_token, ontology=val_ontology)
    if args.dataset_for_choosing_checkpoint is None:
        dataset_for_choosing_checkpoint = list(val_subsets.keys())[-1]
    else:
        dataset_for_choosing_checkpoint = args.dataset_for_choosing_checkpoint
    if args.resume:
        optimizer = torch.optim.AdamW(parameters_to_train, lr=args.peak_lr, weight_decay=args.weight_decay)
        lr_lambda_partial = functools.partial(lr_lambda, args=args)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda_partial)
        start_step = all_metrics[-1]['step']
        optimizer.load_state_dict(torch.load(os.path.join(args.output_dir, 'latest', 'optimizer.pt'), map_location=accelerator.device))
        scheduler.load_state_dict(torch.load(os.path.join(args.output_dir, 'latest', 'scheduler.pt')))
        accelerator.print(f'Resuming from step {start_step}')
    else:
        optimizer = torch.optim.AdamW(parameters_to_train)
        lr_lambda_partial = functools.partial(lr_lambda, args=args)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda_partial)
        start_step = 0

    torch.manual_seed(24)
    collate_fn_dialog = data.CollateFnDialog(tokenizer)
    train_asr_loader = torch.utils.data.DataLoader(train_asr_data, batch_size=args.per_device_train_asr_batch_size,
                                               collate_fn=collate_fn_dialog,
                                               shuffle=True,
                                               num_workers=args.dataloader_num_workers, prefetch_factor= 4, pin_memory= True, persistent_workers=True)
     
    if args.text_input:
        collate_fn_text = data.CollateFnDialogText(tokenizer=tokenizer)#, max_len = args.max_len)
        if args.use_dataset_weighting:
            sampler = data.load_sampler(dset_train_t, weights, train_text_data)
        else:
            sampler = None
        train_text_loader = torch.utils.data.DataLoader(train_text_data, batch_size=args.per_device_train_text_batch_size,
                                               collate_fn=collate_fn_text,
                                               sampler = sampler,
                                               shuffle=sampler is None,
                                               num_workers=args.dataloader_num_workers, prefetch_factor=4, pin_memory= True, persistent_workers=True)                                    
    
    validation_loaders = {}
    for name, ds in val_subsets.items():
        validation_loader = torch.utils.data.DataLoader(ds, batch_size=args.per_device_eval_batch_size,
                                                    collate_fn=collate_fn_dialog,
                                                    num_workers=args.dataloader_num_workers_val, prefetch_factor=4, pin_memory= True, persistent_workers=True)
        validation_loaders[name] = validation_loader

    if args.text_input:
        model, optimizer, train_asr_loader, train_text_loader = accelerator.prepare(
            model, optimizer, train_asr_loader, train_text_loader
        )
    else:
        model, optimizer, train_asr_loader = accelerator.prepare(
            model, optimizer, train_asr_loader
        )
    for k, v in validation_loaders.items():
        validation_loaders[k] = accelerator.prepare(v)

    if args.text_input:
        train_text_loader_iter = iter(train_text_loader)
    train_asr_loader_iter = iter(train_asr_loader)

    if args.resume:
        train_asr_loader.dataset.is_fake = True
        train_asr_loader_iter = iter(train_asr_loader)
        found = False
        current_step = 0
        while True:
            for _ in train_asr_loader:
                current_step += 1
                if current_step == start_step:
                    train_asr_loader.dataset.is_fake = False
                    train_asr_loader_iter = iter(train_asr_loader)
                    found = True
                    break
            if found:
                break
            else:
                train_asr_loader_iter = iter(train_asr_loader)
        if args.text_input:
            train_text_loader.dataset.is_fake = True
            train_text_loader_iter = iter(train_text_loader)
            found = False
            current_step = 0
            while True:
                for _ in train_text_loader:
                    current_step += 1
                    if current_step == start_step:
                        train_text_loader.dataset.is_fake = False
                        train_text_loader_iter = iter(train_text_loader)
                        found = True
                        break
                if found:
                    break
                else:
                    train_text_loader_iter = iter(train_text_loader)


    accelerator.print(f'Starting step: {start_step}, max steps: {args.max_steps}')
    train_loss = 0
    training_acc = 0
    training_count = 0
    if all_metrics:
        best_slot_k_f1 = max([m['slot_k_f1'] for m in all_metrics if m['dataset'] == dataset_for_choosing_checkpoint])
    else:
        best_slot_k_f1 = 0

    for j in tqdm.tqdm(range(start_step+1, args.max_steps + 1), disable=not accelerator.is_main_process):
        optimizer.zero_grad()
        if args.connector_eval:
            accelerator.unwrap_model(model).connector.eval()
        else:
            accelerator.unwrap_model(model).connector.train()
        if args.encoder_eval:
            accelerator.unwrap_model(model).encoder.eval()
        else:
            accelerator.unwrap_model(model).encoder.train()
        if args.lm_eval:
            accelerator.unwrap_model(model).lm.eval()
        else:
            accelerator.unwrap_model(model).lm.train()
        if args.text_input and not args.no_text_encoder:
            if args.text_encoder_eval:
                accelerator.unwrap_model(model).text_encoder.eval()
            else:
                accelerator.unwrap_model(model).text_encoder.train()

        for k in range(args.accumulation_steps):
            try:
                batch_s = next(train_asr_loader_iter)
            except StopIteration:
                train_asr_loader_iter = iter(train_asr_loader)
                batch_s = next(train_asr_loader_iter)
            for key, value in batch_s.items():
                if isinstance(value, torch.Tensor):
                    batch_s[key] = batch_s[key].to(device)
            x_s = batch_s
            x_s_clone = {}
            for key, value in x_s.items():
                if isinstance(value, torch.Tensor):
                    x_s_clone[key] = value.clone()
                else:
                    x_s_clone[key] = value
            y_s = batch_s['labels'].to(device)
            if args.text_input:
                try:
                    batch_t = next(train_text_loader_iter)
                except StopIteration:
                    train_text_loader_iter = iter(train_text_loader)
                    batch_t = next(train_text_loader_iter)
                for key, value in batch_t.items():
                    if isinstance(value, torch.Tensor):
                        batch_t[key] = batch_t[key].to(device)
                x_t = batch_t
                y_t = batch_t['labels'].to(device)
            if k < args.accumulation_steps - 1:
                with model.no_sync():
                    with torch.autocast(enabled = True, device_type = "cuda", dtype= torch.bfloat16):
                        z_s, loss_s, acc_s, hidden_states_s = model(x_s, is_text = False, output_hidden_states=True, last_layer_MSE = args.last_layer_mse)
                        if args.text_input:
                            if args.train_with_asr_text:
                                x_all_t = data.collate_all_dialog_text(x_s_clone, x_t, tokenizer = tokenizer)
                                z_t, loss_t, acc_t, hidden_states_all_t = model(x_all_t, is_text = True, output_hidden_states=True, last_layer_MSE = args.last_layer_mse)
                                hidden_states_s_t = hidden_states_all_t[0:args.per_device_train_asr_batch_size]
                                padded_len = x_all_t['labels'].shape[1]- x_s_clone['labels'].shape[1]
                                loss_t = args.text_weight*loss_t

                                if args.mse_loss:
                                    mse_loss = ((hidden_states_s - hidden_states_s_t[:,padded_len:,:])**2).to(device) #bxNxdims
                                    lengths = x_s_clone['input_len'].to(device)
                                    mask = models.lengths_to_mask(lengths).to(device) #bxdims
                                    mse_loss = mse_loss*mask[:, :, None] #bxNxdims
                                    mse_loss = mse_loss.sum() / (mask.sum() * hidden_states_s.shape[-1])
                                    loss_t += args.mse_weight*mse_loss
                                if args.mse_loss_logit:
                                    mse_loss = ((z_s - z_t[0:args.per_device_train_asr_batch_size, padded_len:,:])**2).to(device)
                                    lengths = x_s_clone['input_len'].to(device)
                                    mask = models.lengths_to_mask(lengths).to(device) #bxdims
                                    mse_loss = mse_loss*mask[:, :, None] #bxNxdims
                                    mse_loss = mse_loss.sum() / (mask.sum() * hidden_states_s.shape[-1])
                                    loss_t += args.mse_weight*mse_loss
                            else:
                                z_t, loss_t, acc_t = model(x_t, is_text = True, output_hidden_states=False)
                                loss_t = args.text_weight*loss_t
                            loss = loss_s + loss_t
                        else:
                            loss = loss_s
                    (loss/args.accumulation_steps).backward()
            
            else:
                with torch.autocast(enabled = True, device_type = "cuda", dtype= torch.bfloat16):
                    z_s, loss_s, acc_s, hidden_states_s = model(x_s, is_text = False, output_hidden_states=True, last_layer_MSE = args.last_layer_mse)
                    if args.text_input:
                        if args.train_with_asr_text:
                            x_all_t = data.collate_all_dialog_text(x_s_clone, x_t, tokenizer = tokenizer)
                            z_t, loss_t, acc_t, hidden_states_all_t = model(x_all_t, is_text = True, output_hidden_states=True, last_layer_MSE = args.last_layer_mse)
                            hidden_states_s_t = hidden_states_all_t[0:args.per_device_train_asr_batch_size]
                            padded_len = x_all_t['labels'].shape[1]- x_s_clone['labels'].shape[1]
                            loss_t = args.text_weight * loss_t
                            
                            if args.mse_loss:
                                mse_loss = ((hidden_states_s - hidden_states_s_t[:,padded_len:,:])**2).to(device) #bxNxdims
                                lengths = x_s_clone['input_len'].to(device)
                                mask = models.lengths_to_mask(lengths).to(device) #bxdims
                                mse_loss = mse_loss*mask[:, :, None] #bxNxdims
                                mse_loss = mse_loss.sum() / (mask.sum() * hidden_states_s.shape[-1])
                                loss_t += args.mse_weight*mse_loss
                            if args.mse_loss_logit:
                                mse_loss = ((z_s - z_t[0:args.per_device_train_asr_batch_size, padded_len:,:])**2).to(device)
                                lengths = x_s_clone['input_len'].to(device)
                                mask = models.lengths_to_mask(lengths).to(device) #bxdims
                                mse_loss = mse_loss*mask[:, :, None] #bxNxdims
                                mse_loss = mse_loss.sum() / (mask.sum() * hidden_states_s.shape[-1])
                                loss_t += args.mse_weight*mse_loss
                            
                        else:
                            z_t, loss_t, acc_t = model(x_t, is_text = True, output_hidden_states=False)
                            loss_t = args.text_weight*loss_t
                        loss = loss_s + loss_t
                    else:
                        loss = loss_s
                if torch.isnan(loss).any():
                    exit(55)
                (loss/args.accumulation_steps).backward()
                
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_value)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        loss_s = accelerator.gather(loss_s).mean().item()
        acc_s = accelerator.gather(acc_s).mean().item()
        loss = accelerator.gather(loss).mean().item()
        if args.text_input:
            loss_t = accelerator.gather(loss_t).mean().item()
            acc_t = accelerator.gather(acc_t).mean().item()
            if args.mse_loss:
                mse_loss = accelerator.gather(mse_loss).mean().item()
            else:
                loss_s_t = None
                acc_s_t = None
                mse_loss = None

        train_loss += loss
        training_acc += acc_s
        training_count += 1

        if accelerator.is_main_process:
            writer.add_scalar("Loss/train", loss_s, j)
            if args.text_input:
                writer.add_scalar("Loss/text_rain", loss_t, j)
                writer.add_scalar("Accuracy/text_train", acc_t, j)
                writer.add_scalar("Data/Text (TextEncoder) Length", batch_t['input_len'].float().mean().item(), j)
                writer.add_scalar("Data/Batch Text Size", batch_t['labels'].shape[0]*args.accumulation_steps*n_gpus, j)
                if not args.freeze_text_encoder and not args.no_text_encoder:
                    if args.train_encoder:
                        writer.add_scalar("Learning Rate/Text Encoder", optimizer.param_groups[2]['lr'], j)
                    else:
                        writer.add_scalar("Learning Rate/Text Encoder", optimizer.param_groups[1]['lr'], j)
                if args.train_with_asr_text:
                    if args.mse_loss:
                        writer.add_scalar("Loss/mse_loss", mse_loss, j)
            writer.add_scalar("Learning Rate/Connector", optimizer.param_groups[0]['lr'], j)
            if args.train_encoder:
                writer.add_scalar("Learning Rate/Encoder", optimizer.param_groups[1]['lr'], j)
            writer.add_scalar("Accuracy/train", acc_s, j)
            
            writer.add_scalar("Data/Audio Length", batch_s['audio_len'].float().mean().item(), j)
            writer.add_scalar("Data/Text Length", batch_s['input_len'].float().mean().item(), j)
            writer.add_scalar("Data/Batch Asr Size", batch_s['audio'].shape[0]*args.accumulation_steps*n_gpus, j)
            writer.add_scalar("Loss/Gradient Norm", grad_norm.item(), j)

        if j > 0 and j % args.validation_steps == 0:
            start_time = time.time()
            model.eval()
            train_loss = train_loss / training_count
            training_acc = training_acc / training_count
            if accelerator.is_main_process:
                for _k, _p in accelerator.unwrap_model(model).named_parameters():
                    if _p.requires_grad:
                        try:
                            writer.add_histogram(f"Parameters/{_k}", _p.detach().cpu().float().numpy(), j)        
                        except ValueError:
                            print("_k", _k)
                            print("_p", _p)
                            if torch.isnan(_p).any():
                                exit(55)

            for ds_name, val_dataset_loader in validation_loaders.items():
                with torch.no_grad():
                    val_loss = 0
                    val_acc = 0
                    val_count = 0
                    all_transcriptions = []
                    all_references = []
                    all_dst_metrics = {
                        "domain_tp": 0,
                        "domain_fp": 0,
                        "domain_fn": 0,
                        "slot_k_tp": 0,
                        "slot_k_fp": 0,
                        "slot_k_fn": 0,
                        "slot_v_tp": 0,
                        "slot_v_fp": 0,
                        "slot_v_fn": 0,
                        "num_erroneous_turns": 0,
                        "num_turns": 0,
                        }

                    for f, val_batch in enumerate(tqdm.tqdm(val_dataset_loader, disable=not accelerator.is_main_process)):
                        val_x = val_batch
                        for key, value in val_x.items():
                            if isinstance(value, torch.Tensor):
                                val_x[key] = val_x[key].to(device)
                        val_y = val_batch['labels'].to(device)

                        with torch.autocast(enabled = True, device_type = "cuda", dtype= torch.bfloat16):
                            z, loss, acc = model(val_x, is_text = False, output_hidden_states=False)
                        val_loss += loss.item() #accelerator.gather(loss).mean().item()
                        val_acc += acc.item() #accelerator.gather(acc).mean().item()
                        val_count += 1
                        ref = val_batch["text_trans"]
                        hyp = z.argmax(dim=-1)
                        hyp = [h[:l] for l, h in zip(val_x["input_len"], hyp)]
                        hyp = [tokenizer.decode(h, skip_special_tokens=True) for h in hyp]
                        
                        batch_metrics = compute_metrics.compute_dst_training_metrics(ref, hyp)
                        all_transcriptions += batch_metrics["hyp_labels"]
                        all_references += batch_metrics["ref_labels"]
                        all_dst_metrics = {k: all_dst_metrics[k] + batch_metrics[k] for k in all_dst_metrics.keys()}
                    keys = list(all_dst_metrics.keys())
                    vals = [all_dst_metrics[k] for k in keys] + [val_loss, val_acc, val_count]
                    vals = accelerator.reduce(torch.tensor(vals, device=device, dtype=torch.float64), reduction='sum').tolist()
                    all_dst_metrics = dict(zip(keys, vals[:len(keys)]))
                    val_loss, val_acc, val_count = vals[len(keys):]
                    val_loss /= max(val_count, 1)
                    val_acc  /= max(val_count, 1)

                    # values = torch.tensor(list(all_dst_metrics.values()), device=device)
                    # values = accelerator.reduce(values).tolist()
                    # all_dst_metrics = {k: v for k, v in zip(keys, values)}
                    dst_summary_metrics = compute_metrics.compute_dst_precision_recall_f1(all_dst_metrics)
                    jga = (all_dst_metrics["num_turns"] - all_dst_metrics["num_erroneous_turns"]) / all_dst_metrics["num_turns"] if all_dst_metrics["num_turns"] > 0 else 0.0
                    dst_summary_metrics["jga"] = jga

                    # val_loss = val_loss / val_count
                    # val_acc = val_acc / val_count    
                    output_wer = jiwer.process_words(all_references, all_transcriptions)
                    insertions = output_wer.insertions
                    deletions = output_wer.deletions
                    substitutions = output_wer.substitutions
                    wer = output_wer.wer
                    cer = jiwer.cer(all_references, all_transcriptions)
                    num_words = sum(len(t.split()) for t in all_references)
                    num_chars = sum(len(t) for t in all_references)

                    metrics = torch.tensor([insertions, deletions, substitutions, wer * num_words, cer * num_chars, num_words, num_chars], device=device)
                    current_time = time.time()
                    performance = (current_time - start_time) / 60  # in minutes
                    print(f"Validation on {ds_name} ended at {datetime.datetime.now()} for process {accelerator.process_index}, took {performance:.2f} minutes")
                    accelerator.wait_for_everyone()
                    metrics = accelerator.reduce(metrics, reduction='sum')
                    insertions, deletions, substitutions, wer, cer, num_words, num_chars = metrics.tolist()
                    wer = wer / num_words
                    cer = cer / num_chars

                    if accelerator.is_main_process:
                        accelerator.print(ds_name)
                    
                        full_trt = [[r, t_] for r, t_ in zip(all_references, all_transcriptions)]
                        to_write = full_trt[:50]
                        to_write = [f'| {x[0]} | {x[1]} |\n' for x in to_write]
                        to_write = ['| Reference | Transcription |\n',
                        '|------------|---------------|\n'] + to_write
                        to_write = ''.join(to_write)
                        writer.add_text(f'WER_{ds_name}', to_write, j)
                        writer.add_scalar(f"Loss/validation_{ds_name}", val_loss, j)                     
                        writer.add_scalar(f"Accuracy/validation_{ds_name}", val_acc, j)
                        writer.add_scalar(f"WER/wer_{ds_name}", wer, j)
                        for k, v in dst_summary_metrics.items():
                            writer.add_scalar(f"DST/{ds_name}_{k}", v, j)
                        logging_dict = {
                            'step': j,
                            'dataset' : ds_name,
                            'train_loss': train_loss,
                            'val_loss': val_loss,
                            'train_acc': training_acc,
                            'val_acc': val_acc,
                            'wer' : wer,
                            'learning_rate' : optimizer.param_groups[0]['lr'],
                            'batch_asr' : batch_asr_size,
                            'batch_text' : batch_text_size,
                            }
                        logging_dict.update(dst_summary_metrics)
                        all_metrics.append(logging_dict)
                        accelerator.print(logging_dict)
            train_loss = 0
            training_acc = 0
            training_count = 0

            if accelerator.is_main_process:
                accelerator.unwrap_model(model).connector.save_to_directory(os.path.join(args.output_dir, 'latest'))
                if args.text_input and not args.no_text_encoder:
                    accelerator.unwrap_model(model).text_encoder.save_to_directory(os.path.join(args.output_dir, 'latest'))
                if args.train_encoder or args.pretrained_dir is not None:
                    accelerator.unwrap_model(model).encoder.save_to_directory(os.path.join(args.output_dir, 'latest'))
                if lora_rank is not None:
                    accelerator.unwrap_model(model).lm.save_pretrained(os.path.join(args.output_dir, 'latest', 'lm'))
                yaml.dump(all_metrics, open(os.path.join(args.output_dir, 'latest', 'metrics.yaml'), 'w'))
                torch.save(optimizer.state_dict(), os.path.join(args.output_dir, 'latest', 'optimizer.pt'))
                torch.save(scheduler.state_dict(), os.path.join(args.output_dir, 'latest', 'scheduler.pt'))
                slot_k_f1 = dst_summary_metrics["slot_k_f1"]
                if slot_k_f1 > best_slot_k_f1:
                    best_slot_k_f1 = slot_k_f1
                    accelerator.unwrap_model(model).connector.save_to_directory(os.path.join(args.output_dir, 'best'))
                    if args.text_input and not args.no_text_encoder:
                        accelerator.unwrap_model(model).text_encoder.save_to_directory(os.path.join(args.output_dir, 'best'))
                    if args.train_encoder or args.pretrained_dir is not None:
                        accelerator.unwrap_model(model).encoder.save_to_directory(os.path.join(args.output_dir, 'best'))
                    if lora_rank is not None:# or args.multi_outputs is not None:
                        accelerator.unwrap_model(model).lm.save_pretrained(os.path.join(args.output_dir, 'best', 'lm'))
                    yaml.dump(all_metrics, open(os.path.join(args.output_dir, 'best', 'metrics.yaml'), 'w'))
                    yaml.dump(lm_config, open(os.path.join(args.output_dir, 'best', 'lm_config.yaml'), 'w'))

            recent_slot_k_f1 = [m['slot_k_f1'] for m in all_metrics[-args.early_stopping_patience:]
                          if m["dataset"] == dataset_for_choosing_checkpoint]
            all_slot_k_f1 = [m['slot_k_f1'] for m in all_metrics if m["dataset"] == dataset_for_choosing_checkpoint]

        if j % args.save_steps == 0 and accelerator.is_main_process:
            accelerator.unwrap_model(model).connector.save_to_directory(os.path.join(args.output_dir, f'checkpoint_{j}'))
            if args.text_input and not args.no_text_encoder:
                accelerator.unwrap_model(model).text_encoder.save_to_directory(os.path.join(args.output_dir, f'checkpoint_{j}'))
            if args.train_encoder or args.pretrained_dir is not None:
                accelerator.unwrap_model(model).encoder.save_to_directory(os.path.join(args.output_dir, f'checkpoint_{j}'))
            if lora_rank is not None:# or args.multi_outputs is not None:
                accelerator.unwrap_model(model).lm.save_pretrained(os.path.join(args.output_dir, f'checkpoint_{j}', 'lm'))
                yaml.dump(lora_config, open(os.path.join(args.output_dir, 'lora_config.yaml'), 'w'))
            yaml.dump(all_metrics, open(os.path.join(args.output_dir, f'checkpoint_{j}', 'metrics.yaml'), 'w'))
            yaml.dump(lm_config, open(os.path.join(args.output_dir, 'lm_config.yaml'), 'w'))
            yaml.dump(datasets_config, open(os.path.join(args.output_dir, 'datasets_config.yaml'), 'w'))
            yaml.dump(input_args, open(os.path.join(args.output_dir, "input_args.yaml"), 'w'))
            yaml.dump(model_config, open(os.path.join(args.output_dir, "model_config.yaml"), 'w'))
            
            yaml.dump(all_transcriptions, open(os.path.join(args.output_dir, f'checkpoint_{j}', 'transcriptions.yaml'), 'w'))
            yaml.dump(all_references, open(os.path.join(args.output_dir,  f'checkpoint_{j}', 'ref.yaml'), 'w'))
        if accelerator.is_main_process:
            writer.flush()
        
        if j > 0 and j % args.validation_steps == 0:
            if len(all_slot_k_f1) > args.early_stopping_patience and all(v < max(all_slot_k_f1) for v in recent_slot_k_f1):
                accelerator.print('Early stopping')
                break
            
    accelerator.print('Training complete!')
    with open(os.path.join(args.output_dir, ".train.done"), 'w'):
        pass

if __name__ == '__main__':
    main()
