import importlib
import torch
from collections import OrderedDict
from copy import deepcopy
from os import path as osp
from tqdm import tqdm

from basicsr.models.archs import define_network
from basicsr.models.base_model import BaseModel
from basicsr.utils import get_root_logger, imwrite, tensor2img

loss_module = importlib.import_module('basicsr.models.losses')
metric_module = importlib.import_module('basicsr.metrics')

import os
import random
import numpy as np
import cv2
import torch.nn.functional as F
from functools import partial

class Mixing_Augment:
    def __init__(self, mixup_beta, use_identity, device):
        self.dist = torch.distributions.beta.Beta(torch.tensor([mixup_beta]), torch.tensor([mixup_beta]))
        self.device = device

        self.use_identity = use_identity

        self.augments = [self.mixup]

    def mixup(self, target, input_):
        lam = self.dist.rsample((1,1)).item()
    
        r_index = torch.randperm(target.size(0)).to(self.device)
    
        target = lam * target + (1-lam) * target[r_index, :]
        input_ = lam * input_ + (1-lam) * input_[r_index, :]
    
        return target, input_

    def __call__(self, target, input_):
        if self.use_identity:
            augment = random.randint(0, len(self.augments))
            if augment < len(self.augments):
                target, input_ = self.augments[augment](target, input_)
        else:
            augment = random.randint(0, len(self.augments)-1)
            target, input_ = self.augments[augment](target, input_)
        return target, input_

class ImageCleanModel(BaseModel):
    """Base Deblur model for single image deblur."""

    def __init__(self, opt):
        super(ImageCleanModel, self).__init__(opt)

        # define network

        self.mixing_flag = self.opt['train']['mixing_augs'].get('mixup', False)
        if self.mixing_flag:
            mixup_beta       = self.opt['train']['mixing_augs'].get('mixup_beta', 1.2)
            use_identity     = self.opt['train']['mixing_augs'].get('use_identity', False)
            self.mixing_augmentation = Mixing_Augment(mixup_beta, use_identity, self.device)

        self.net_g = define_network(deepcopy(opt['network_g']))
        self.net_g = self.model_to_device(self.net_g)
        self.print_network(self.net_g)

        # load pretrained models
        load_path = self.opt['path'].get('pretrain_network_g', None)
        if load_path is not None:
            self._warmstart_compatible_load(
                self.net_g,
                load_path,
                self.opt['path'].get('strict_load_g', True),
                param_key=self.opt['path'].get('param_key', 'params')
            )

        if self.is_train:
            self.init_training_settings()

    def _warmstart_compatible_load(self, net, load_path, strict=True, param_key='params'):
        """Load pretrained weights, automatically expanding 4-ch patch_embed to 9-ch if needed."""
        bare_net = self.get_bare_model(net)
        state_dict = torch.load(load_path, map_location=lambda storage, loc: storage)
        if param_key in state_dict:
            state_dict = state_dict[param_key]
        elif 'params' in state_dict:
            state_dict = state_dict['params']

        model_dict = bare_net.state_dict()
        pe_key = 'patch_embed.proj.weight'
        if pe_key in state_dict and pe_key in model_dict:
            src_w = state_dict[pe_key]
            dst_w = model_dict[pe_key]
            if src_w.shape[1] != dst_w.shape[1] and src_w.shape[0] == dst_w.shape[0]:
                logger = get_root_logger()
                logger.info(f"Expanding pretrained {pe_key} from {tuple(src_w.shape)} to {tuple(dst_w.shape)}")
                expanded = torch.zeros_like(dst_w)
                min_c = min(src_w.shape[1], dst_w.shape[1])
                expanded[:, :min_c, :, :] = src_w[:, :min_c, :, :]
                state_dict[pe_key] = expanded

        # Populate any newly added global_row_modulator parameters from model_dict
        for k, v in model_dict.items():
            if k not in state_dict and 'global_row_modulator' in k:
                state_dict[k] = v

        bare_net.load_state_dict(state_dict, strict=strict)

    def init_training_settings(self):
        self.net_g.train()
        train_opt = self.opt['train']

        self.ema_decay = train_opt.get('ema_decay', 0)
        if self.ema_decay > 0:
            logger = get_root_logger()
            logger.info(
                f'Use Exponential Moving Average with decay: {self.ema_decay}')
            # define network net_g with Exponential Moving Average (EMA)
            # net_g_ema is used only for testing on one GPU and saving
            # There is no need to wrap with DistributedDataParallel
            self.net_g_ema = define_network(self.opt['network_g']).to(
                self.device)
            # load pretrained model
            load_path = self.opt['path'].get('pretrain_network_g', None)
            if load_path is not None:
                self._warmstart_compatible_load(
                    self.net_g_ema,
                    load_path,
                    self.opt['path'].get('strict_load_g', True),
                    param_key='params_ema'
                )
            else:
                self.model_ema(0)  # copy net_g weight
            self.net_g_ema.eval()

        # define losses
        if train_opt.get('pixel_opt'):
            pixel_type = train_opt['pixel_opt'].pop('type')
            cri_pix_cls = getattr(loss_module, pixel_type)
            self.cri_pix = cri_pix_cls(**train_opt['pixel_opt']).to(
                self.device)
        else:
            raise ValueError('pixel loss are None.')

        if train_opt.get('fft_opt'):
            self.fft_warmup_iters = train_opt['fft_opt'].pop('warmup_iters', 0)
            fft_type = train_opt['fft_opt'].pop('type')
            cri_fft_cls = getattr(loss_module, fft_type)
            self.cri_fft = cri_fft_cls(**train_opt['fft_opt']).to(self.device)
        else:
            self.cri_fft = None
            self.fft_warmup_iters = 0

        if train_opt.get('exposure_opt'):
            exp_opt = deepcopy(train_opt['exposure_opt'])
            exp_type = exp_opt.pop('type')
            cri_exp_cls = getattr(loss_module, exp_type)
            self.cri_exp = cri_exp_cls(**exp_opt).to(self.device)
        else:
            self.cri_exp = None

        if train_opt.get('flat_region_opt'):
            flat_opt = deepcopy(train_opt['flat_region_opt'])
            flat_type = flat_opt.pop('type')
            cri_flat_cls = getattr(loss_module, flat_type)
            self.cri_flat = cri_flat_cls(**flat_opt).to(self.device)
        else:
            self.cri_flat = None

        if train_opt.get('curvature_opt'):
            curv_opt = deepcopy(train_opt['curvature_opt'])
            curv_type = curv_opt.pop('type')
            cri_curv_cls = getattr(loss_module, curv_type)
            self.cri_curv = cri_curv_cls(**curv_opt).to(self.device)
        else:
            self.cri_curv = None

        if train_opt.get('scanline_opt'):
            scanline_opt = deepcopy(train_opt['scanline_opt'])
            scanline_type = scanline_opt.pop('type')
            cri_scanline_cls = getattr(loss_module, scanline_type)
            self.cri_scanline = cri_scanline_cls(**scanline_opt).to(self.device)
        else:
            self.cri_scanline = None

        if train_opt.get('chromatic_opt'):
            chromatic_opt = deepcopy(train_opt['chromatic_opt'])
            chromatic_type = chromatic_opt.pop('type')
            cri_chromatic_cls = getattr(loss_module, chromatic_type)
            self.cri_chromatic = cri_chromatic_cls(**chromatic_opt).to(self.device)
            self.chromatic_weight = float(train_opt['chromatic_opt'].get('loss_weight', 1.0))
        else:
            self.cri_chromatic = None
            self.chromatic_weight = 0.0

        # AMP and Gradient Accumulation settings for VRAM efficiency
        self.use_amp = train_opt.get('use_amp', False)
        self.accum_iters = train_opt.get('accum_iters', 1)
        self.grad_clip_norm = float(train_opt.get('grad_clip_norm', 0.5))
        if self.use_amp:
            try:
                self.scaler = torch.amp.GradScaler('cuda')
            except Exception:
                self.scaler = torch.cuda.amp.GradScaler()
        else:
            self.scaler = None

        # set up optimizers and schedulers
        self.setup_optimizers()
        self.setup_schedulers()

    def setup_optimizers(self):
        train_opt = self.opt['train']
        base_lr = train_opt['optim_g'].get('lr', 2e-4)
        modulator_lr_mult = float(train_opt.get('modulator_lr_mult', 1.0))

        if modulator_lr_mult > 1.0:
            backbone_params = []
            modulator_params = []
            for k, v in self.net_g.named_parameters():
                if not v.requires_grad:
                    continue
                if 'global_row_modulator' in k or 'to_row_residual' in k:
                    modulator_params.append(v)
                else:
                    backbone_params.append(v)

            optim_params = [
                {'params': backbone_params, 'lr': base_lr},
                {'params': modulator_params, 'lr': base_lr * modulator_lr_mult}
            ]
            logger = get_root_logger()
            logger.info(f'Using differential LR: backbone={base_lr}, debanding heads={base_lr * modulator_lr_mult} ({modulator_lr_mult}x multiplier)')
        else:
            optim_params = []
            for k, v in self.net_g.named_parameters():
                if v.requires_grad:
                    optim_params.append(v)
                else:
                    logger = get_root_logger()
                    logger.warning(f'Params {k} will not be optimized.')

        optim_type = train_opt['optim_g'].pop('type')
        use_8bit = train_opt['optim_g'].pop('use_8bit', False)

        if optim_type == 'Adam':
            self.optimizer_g = torch.optim.Adam(optim_params, **train_opt['optim_g'])
        elif optim_type == 'AdamW':
            if use_8bit:
                try:
                    import bitsandbytes as bnb
                    self.optimizer_g = bnb.optim.AdamW8bit(optim_params, **train_opt['optim_g'])
                    logger = get_root_logger()
                    logger.info('Using bitsandbytes 8-bit AdamW optimizer.')
                except Exception as e:
                    logger = get_root_logger()
                    logger.warning(f'bitsandbytes 8-bit AdamW unavailable ({e}), falling back to standard AdamW')
                    try:
                        self.optimizer_g = torch.optim.AdamW(optim_params, fused=True, **train_opt['optim_g'])
                    except Exception:
                        self.optimizer_g = torch.optim.AdamW(optim_params, **train_opt['optim_g'])
            else:
                try:
                    self.optimizer_g = torch.optim.AdamW(optim_params, fused=True, **train_opt['optim_g'])
                except Exception:
                    self.optimizer_g = torch.optim.AdamW(optim_params, **train_opt['optim_g'])
        else:
            raise NotImplementedError(
                f'optimizer {optim_type} is not supperted yet.')
        self.optimizers.append(self.optimizer_g)

    def feed_train_data(self, data):
        self.lq = data['lq'].to(self.device)
        if 'gt' in data:
            self.gt = data['gt'].to(self.device)

        if self.mixing_flag:
            self.gt, self.lq = self.mixing_augmentation(self.gt, self.lq)

    def feed_data(self, data):
        self.lq = data['lq'].to(self.device)
        if 'gt' in data:
            self.gt = data['gt'].to(self.device)

    def optimize_parameters(self, current_iter):
        try:
            self._optimize_parameters_impl(current_iter)
        except torch.cuda.OutOfMemoryError:
            logger = get_root_logger()
            logger.warning(f'OOM encountered at iter {current_iter}! Skipping batch and clearing CUDA cache.')
            torch.cuda.empty_cache()
            self.optimizer_g.zero_grad(set_to_none=True)

    def _optimize_parameters_impl(self, current_iter):
        if (current_iter - 1) % self.accum_iters == 0:
            self.optimizer_g.zero_grad(set_to_none=True)

        loss_dict = OrderedDict()

        # FFT warmup multiplier (linearly ramps 0 -> 1 over self.fft_warmup_iters)
        fft_warmup = 1.0
        if getattr(self, 'fft_warmup_iters', 0) > 0:
            fft_warmup = min(1.0, float(current_iter) / float(self.fft_warmup_iters))

        if self.use_amp:
            autocast_ctx = torch.amp.autocast('cuda') if hasattr(torch.amp, 'autocast') else torch.cuda.amp.autocast()
            with autocast_ctx:
                preds = self.net_g(self.lq)
                if not isinstance(preds, list):
                    preds = [preds]
                self.output = preds[-1]

                # pixel loss
                l_pix = 0.
                for pred in preds:
                    l_pix += self.cri_pix(pred, self.gt)
                loss_dict['l_pix'] = l_pix

                l_total = l_pix
                if self.cri_fft is not None:
                    l_fft = 0.
                    for pred in preds:
                        l_fft += self.cri_fft(pred, self.gt)
                    l_fft = l_fft * fft_warmup
                    loss_dict['l_fft'] = l_fft
                    l_total = l_total + l_fft

                if self.cri_exp is not None:
                    l_exp = 0.
                    for pred in preds:
                        l_exp += self.cri_exp(pred, self.gt)
                    loss_dict['l_exp'] = l_exp
                    l_total = l_total + l_exp

                if self.cri_flat is not None:
                    l_flat = 0.
                    for pred in preds:
                        l_flat += self.cri_flat(pred, self.gt)
                    loss_dict['l_flat'] = l_flat
                    l_total = l_total + l_flat

                if self.cri_curv is not None:
                    l_curv = 0.
                    for pred in preds:
                        l_curv += self.cri_curv(pred, self.gt)
                    loss_dict['l_curv'] = l_curv
                    l_total = l_total + l_curv

                if self.cri_scanline is not None:
                    l_scanline = 0.
                    for pred in preds:
                        l_scanline += self.cri_scanline(pred, self.gt)
                    loss_dict['l_scanline'] = l_scanline
                    l_total = l_total + l_scanline

                if self.cri_chromatic is not None:
                    l_chromatic = 0.
                    for pred in preds:
                        l_chromatic += self.cri_chromatic(pred, self.gt)
                    loss_dict['l_chromatic'] = l_chromatic
                    l_total = l_total + l_chromatic

                if self.accum_iters > 1:
                    l_total = l_total / self.accum_iters

            self.scaler.scale(l_total).backward()

            if current_iter % self.accum_iters == 0:
                if self.opt['train']['use_grad_clip']:
                    self.scaler.unscale_(self.optimizer_g)
                    torch.nn.utils.clip_grad_norm_(self.net_g.parameters(), self.grad_clip_norm)
                self.scaler.step(self.optimizer_g)
                self.scaler.update()

        else:
            preds = self.net_g(self.lq)
            if not isinstance(preds, list):
                preds = [preds]
            self.output = preds[-1]

            # pixel loss
            l_pix = 0.
            for pred in preds:
                l_pix += self.cri_pix(pred, self.gt)
            loss_dict['l_pix'] = l_pix

            l_total = l_pix
            if self.cri_fft is not None:
                l_fft = 0.
                for pred in preds:
                    l_fft += self.cri_fft(pred, self.gt)
                l_fft = l_fft * fft_warmup
                loss_dict['l_fft'] = l_fft
                l_total = l_total + l_fft

            if self.cri_exp is not None:
                l_exp = 0.
                for pred in preds:
                    l_exp += self.cri_exp(pred, self.gt)
                loss_dict['l_exp'] = l_exp
                l_total = l_total + l_exp

            if self.cri_flat is not None:
                l_flat = 0.
                for pred in preds:
                    l_flat += self.cri_flat(pred, self.gt)
                loss_dict['l_flat'] = l_flat
                l_total = l_total + l_flat

            if self.cri_curv is not None:
                l_curv = 0.
                for pred in preds:
                    l_curv += self.cri_curv(pred, self.gt)
                loss_dict['l_curv'] = l_curv
                l_total = l_total + l_curv

            if self.cri_scanline is not None:
                l_scanline = 0.
                for pred in preds:
                    l_scanline += self.cri_scanline(pred, self.gt)
                loss_dict['l_scanline'] = l_scanline
                l_total = l_total + l_scanline

            if self.cri_chromatic is not None:
                l_chromatic = 0.
                for pred in preds:
                    l_chromatic += self.cri_chromatic(pred, self.gt)
                loss_dict['l_chromatic'] = l_chromatic
                l_total = l_total + l_chromatic

            if self.accum_iters > 1:
                l_total = l_total / self.accum_iters

            l_total.backward()

            if current_iter % self.accum_iters == 0:
                if self.opt['train']['use_grad_clip']:
                    torch.nn.utils.clip_grad_norm_(self.net_g.parameters(), self.grad_clip_norm)
                self.optimizer_g.step()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        self.log_dict = self.reduce_loss_dict(loss_dict)

        # Free intermediate tensors immediately to preserve VRAM
        if hasattr(self, 'output'):
            del self.output

        if self.ema_decay > 0 and (current_iter % self.accum_iters == 0):
            self.model_ema(decay=self.ema_decay)

    def pad_test(self, window_size):        
        scale = self.opt.get('scale', 1)
        mod_pad_h, mod_pad_w = 0, 0
        _, _, h, w = self.lq.size()
        if h % window_size != 0:
            mod_pad_h = window_size - h % window_size
        if w % window_size != 0:
            mod_pad_w = window_size - w % window_size
        img = F.pad(self.lq, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        self.nonpad_test(img)
        _, _, h, w = self.output.size()
        self.output = self.output[:, :, 0:h - mod_pad_h * scale, 0:w - mod_pad_w * scale]

    def nonpad_test(self, img=None):
        if img is None:
            img = self.lq      
        if hasattr(self, 'net_g_ema'):
            self.net_g_ema.eval()
            with torch.no_grad():
                pred = self.net_g_ema(img)
            if isinstance(pred, list):
                pred = pred[-1]
            self.output = pred
        else:
            self.net_g.eval()
            with torch.no_grad():
                pred = self.net_g(img)
            if isinstance(pred, list):
                pred = pred[-1]
            self.output = pred
            self.net_g.train()

    def dist_validation(self, dataloader, current_iter, tb_logger, save_img, rgb2bgr, use_image):
        if os.environ['LOCAL_RANK'] == '0':
            return self.nondist_validation(dataloader, current_iter, tb_logger, save_img, rgb2bgr, use_image)
        else:
            return 0.

    def nondist_validation(self, dataloader, current_iter, tb_logger,
                           save_img, rgb2bgr, use_image):
        dataset_name = dataloader.dataset.opt['name']
        with_metrics = self.opt['val'].get('metrics') is not None
        if with_metrics:
            self.metric_results = {
                metric: 0
                for metric in self.opt['val']['metrics'].keys()
            }
        # pbar = tqdm(total=len(dataloader), unit='image')

        window_size = self.opt['val'].get('window_size', 0)

        if window_size:
            test = partial(self.pad_test, window_size)
        else:
            test = self.nonpad_test

        cnt = 0

        for idx, val_data in enumerate(dataloader):
            img_name = osp.splitext(osp.basename(val_data['lq_path'][0]))[0]

            self.feed_data(val_data)
            test()

            visuals = self.get_current_visuals()
            sr_img = tensor2img([visuals['result']], rgb2bgr=rgb2bgr)
            if 'gt' in visuals:
                gt_img = tensor2img([visuals['gt']], rgb2bgr=rgb2bgr)
                del self.gt

            # tentative for out of GPU memory
            del self.lq
            del self.output
            torch.cuda.empty_cache()

            if save_img:
                
                if self.opt['is_train']:
                    
                    save_img_path = osp.join(self.opt['path']['visualization'],
                                             img_name,
                                             f'{img_name}_{current_iter}.png')
                    
                    save_gt_img_path = osp.join(self.opt['path']['visualization'],
                                             img_name,
                                             f'{img_name}_{current_iter}_gt.png')
                else:
                    
                    save_img_path = osp.join(
                        self.opt['path']['visualization'], dataset_name,
                        f'{img_name}.png')
                    save_gt_img_path = osp.join(
                        self.opt['path']['visualization'], dataset_name,
                        f'{img_name}_gt.png')
                    
                imwrite(sr_img, save_img_path)
                imwrite(gt_img, save_gt_img_path)

            if with_metrics:
                # calculate metrics
                opt_metric = deepcopy(self.opt['val']['metrics'])
                if use_image:
                    for name, opt_ in opt_metric.items():
                        metric_type = opt_.pop('type')
                        self.metric_results[name] += getattr(
                            metric_module, metric_type)(sr_img, gt_img, **opt_)
                else:
                    for name, opt_ in opt_metric.items():
                        metric_type = opt_.pop('type')
                        self.metric_results[name] += getattr(
                            metric_module, metric_type)(visuals['result'], visuals['gt'], **opt_)

            cnt += 1

        current_metric = 0.
        if with_metrics:
            for metric in self.metric_results.keys():
                self.metric_results[metric] /= cnt
                current_metric = self.metric_results[metric]

            self._log_validation_metric_values(current_iter, dataset_name,
                                               tb_logger)
        return current_metric


    def _log_validation_metric_values(self, current_iter, dataset_name,
                                      tb_logger):
        log_str = f'Validation {dataset_name},\t'
        for metric, value in self.metric_results.items():
            log_str += f'\t # {metric}: {value:.4f}'
        logger = get_root_logger()
        logger.info(log_str)
        if tb_logger:
            for metric, value in self.metric_results.items():
                tb_logger.add_scalar(f'metrics/{metric}', value, current_iter)

    def get_current_visuals(self):
        out_dict = OrderedDict()
        out_dict['lq'] = self.lq[:, :4, :, :].detach().cpu() if self.lq.shape[1] > 4 else self.lq.detach().cpu()
        out_dict['result'] = self.output.detach().cpu()
        if hasattr(self, 'gt'):
            out_dict['gt'] = self.gt.detach().cpu()
        return out_dict

    def save(self, epoch, current_iter):
        if self.ema_decay > 0:
            self.save_network([self.net_g, self.net_g_ema],
                              'net_g',
                              current_iter,
                              param_key=['params', 'params_ema'])
        else:
            self.save_network(self.net_g, 'net_g', current_iter)
        self.save_training_state(epoch, current_iter)
