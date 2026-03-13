import math
import random
from functools import partial
from collections import namedtuple
import torch
import torch.nn.functional as F
from einops import rearrange, reduce
from torch import einsum, nn
from tqdm.auto import tqdm
from utils.torch_utils import default, identity, unnormalize_to_zero_to_one, \
    normalize_to_neg_one_to_one, FCN, FCN_addSwin, C2f, miniDNA, SoftIoULoss, BCEDiceloss, DNANet, VGGPerceptualLoss
from utils.blind_processing import blind_processing
from modules.FFT_modulation import low_pass_filter_set

ModelResPrediction = namedtuple(
    'ModelResPrediction', ['pred_res', 'pred_noise', 'pred_x_start'])
MaskResPrediction = namedtuple(
    'MaskResPrediction', ['pred_maskres', 'pred_masknoise', 'pred_mask_start'])

def extract(a, t, x_shape):
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


def gen_coefficients(timesteps, schedule="increased", sum_scale=1):
    if schedule == "increased":
        x = torch.linspace(1, timesteps, timesteps, dtype=torch.float64)
        scale = 0.5*timesteps*(timesteps+1)
        alphas = x/scale
    elif schedule == "decreased":
        x = torch.linspace(1, timesteps, timesteps, dtype=torch.float64)
        x = torch.flip(x, dims=[0])
        scale = 0.5*timesteps*(timesteps+1)
        alphas = x/scale
    elif schedule == "average":
        alphas = torch.full([timesteps], 1/timesteps, dtype=torch.float64)
    else:
        alphas = torch.full([timesteps], 1/timesteps, dtype=torch.float64)
    assert alphas.sum()-torch.tensor(1) < torch.tensor(1e-10)

    return alphas*sum_scale


class ResidualDiffusion(nn.Module):
    def __init__(
        self,
        model,
        image_size,
        timesteps=1000,
        sampling_timesteps=None,
        loss_type='l1',
        objective='pred_res_noise',
        ddim_sampling_eta=0.,
        condition=False,
        sum_scale=None,
        input_condition=False,
        input_condition_mask=False
    ):
        super().__init__()
        assert not (
            type(self) == ResidualDiffusion and model.channels != model.out_dim)
        assert not model.random_or_learned_sinusoidal_cond

        self.model = model
        self.channels = self.model.channels
        self.self_condition = self.model.self_condition
        self.image_size = image_size
        self.objective = objective
        self.condition = condition
        self.input_condition = input_condition
        self.input_condition_mask = input_condition_mask

        # cutoff_freq = image_size // 32
        self.cutoff_freq = 8
        # self.cutoff_freq = torch.tensor(cutoff_freq, dtype=torch.float32)
        self.scale_factor = 0.5
        self.blind_kernel = 11

        # self.nb_filter = [8, 16, 32, 64, 128]
        # self.num_blocks = [1, 1, 1, 1]

        self.nb_filter = [16, 32, 64, 128, 256]
        self.num_blocks = [2, 2, 2, 2]

        self.miniDNA = miniDNA(1, (self.cutoff_freq + 1) * 3, self.num_blocks, self.nb_filter)
        # self.miniDNA = DNANet(1, (self.cutoff_freq + 1) * 3, self.num_blocks, self.nb_filter)
        self.low_pass_downdim = nn.Conv2d(self.cutoff_freq * 3, self.cutoff_freq, kernel_size=1)

        self.max_pool = nn.MaxPool2d(kernel_size=7, stride=1, padding=3)
        self.blind_processing = blind_processing(self.channels, self.blind_kernel)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.down = nn.Upsample(scale_factor=0.5, mode='bilinear', align_corners=True)
        self.up_process = nn.Conv2d(self.channels, self.channels, kernel_size=3, stride=1, padding=1)
        self.perceptual = VGGPerceptualLoss('cuda')

        if self.condition:
            self.sum_scale = sum_scale if sum_scale else 0.01
            ddim_sampling_eta = 0.
        else:
            self.sum_scale = sum_scale if sum_scale else 1.

        alphas = gen_coefficients(timesteps, schedule="decreased")
        # alphas = gen_coefficients(timesteps, schedule="increased")
        alphas_cumsum = alphas.cumsum(dim=0).clip(0, 1)
        alphas_cumsum_prev = F.pad(alphas_cumsum[:-1], (1, 0), value=1.)
        betas2 = gen_coefficients(
            timesteps, schedule="increased", sum_scale=self.sum_scale)
        betas2_cumsum = betas2.cumsum(dim=0).clip(0, 1)
        betas_cumsum = torch.sqrt(betas2_cumsum)
        betas2_cumsum_prev = F.pad(betas2_cumsum[:-1], (1, 0), value=1.)
        posterior_variance = betas2*betas2_cumsum_prev/betas2_cumsum
        posterior_variance[0] = 0

        timesteps, = alphas.shape
        self.num_timesteps = int(timesteps)
        self.loss_type = loss_type

        # sampling related parameters
        # default num sampling timesteps to number of timesteps at training
        self.sampling_timesteps = default(sampling_timesteps, timesteps)

        assert self.sampling_timesteps <= timesteps
        self.is_ddim_sampling = self.sampling_timesteps < timesteps
        self.ddim_sampling_eta = ddim_sampling_eta

        def register_buffer(name, val): return self.register_buffer(
            name, val.to(torch.float32))

        register_buffer('alphas', alphas)
        register_buffer('alphas_cumsum', alphas_cumsum)
        register_buffer('one_minus_alphas_cumsum', 1-alphas_cumsum)
        register_buffer('betas2', betas2)
        register_buffer('betas', torch.sqrt(betas2))
        register_buffer('betas2_cumsum', betas2_cumsum)
        register_buffer('betas_cumsum', betas_cumsum)
        register_buffer('posterior_mean_coef1',
                        betas2_cumsum_prev/betas2_cumsum)
        register_buffer('posterior_mean_coef2', (betas2 *
                        alphas_cumsum_prev-betas2_cumsum_prev*alphas)/betas2_cumsum)
        register_buffer('posterior_mean_coef3', betas2/betas2_cumsum)
        register_buffer('posterior_variance', posterior_variance)
        register_buffer('posterior_log_variance_clipped',
                        torch.log(posterior_variance.clamp(min=1e-20)))

        self.posterior_mean_coef1[0] = 0
        self.posterior_mean_coef2[0] = 0
        self.posterior_mean_coef3[0] = 1
        self.one_minus_alphas_cumsum[-1] = 1e-6

    def predict_noise_from_res(self, x_t, t, x_input, pred_res):
        return (
            (x_t-x_input-(extract(self.alphas_cumsum, t, x_t.shape)-1)
             * pred_res)/extract(self.betas_cumsum, t, x_t.shape)
        )

    def predict_start_from_xinput_noise(self, x_t, t, x_input, noise):
        return (
            (x_t-extract(self.alphas_cumsum, t, x_t.shape)*x_input -
             extract(self.betas_cumsum, t, x_t.shape) * noise)/extract(self.one_minus_alphas_cumsum, t, x_t.shape)
        )

    def predict_start_from_res_noise(self, x_t, t, x_res, noise):
        return (
            x_t-extract(self.alphas_cumsum, t, x_t.shape) * x_res -
            extract(self.betas_cumsum, t, x_t.shape) * noise
        )

    def q_posterior_from_res_noise(self, x_res, noise, x_t, t):
        return (x_t-extract(self.alphas, t, x_t.shape) * x_res -
                (extract(self.betas2, t, x_t.shape)/extract(self.betas_cumsum, t, x_t.shape)) * noise)

    def q_posterior(self, pred_res, x_start, x_t, t):
        posterior_mean = (
            extract(self.posterior_mean_coef1, t, x_t.shape) * x_t +
            extract(self.posterior_mean_coef2, t, x_t.shape) * pred_res +
            extract(self.posterior_mean_coef3, t, x_t.shape) * x_start
        )
        posterior_variance = extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = extract(
            self.posterior_log_variance_clipped, t, x_t.shape)
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def model_predictions(self, x_input, x, t, x_self_cond=None, clip_denoised=True):

        x_in = torch.cat((x, x_input), dim=1)
        # x_in = torch.cat((x, x_input), dim=1)

        model_output = self.model(x_in,
                                  t,
                                  x_self_cond)
        maybe_clip = partial(torch.clamp, min=-1.,
                             max=1.) if clip_denoised else identity

        if self.objective == 'pred_res_noise':
            pred_res = model_output[0]
            pred_noise = model_output[1]
            # pred_res = maybe_clip(pred_res)
            x_start = self.predict_start_from_res_noise(
                x, t, pred_res, pred_noise)
            x_start = maybe_clip(x_start)
        elif self.objective == 'pred_res_add_noise':
            pred_res = model_output[0]
            pred_noise = model_output[1] - model_output[0]
            pred_res = maybe_clip(pred_res)
            x_start = self.predict_start_from_res_noise(
                x, t, pred_res, pred_noise)
            x_start = maybe_clip(x_start)
        elif self.objective == 'pred_x0_noise':
            pred_res = x_input-model_output[0]
            pred_noise = model_output[1]
            pred_res = maybe_clip(pred_res)
            x_start = maybe_clip(model_output[0])
        elif self.objective == 'pred_x0_add_noise':
            x_start = model_output[0]
            pred_noise = model_output[1] - model_output[0]
            pred_res = x_input-x_start
            pred_res = maybe_clip(pred_res)
            x_start = maybe_clip(model_output[0])
        elif self.objective == "pred_noise":
            pred_noise = model_output[0]
            x_start = self.predict_start_from_xinput_noise(
                x, t, x_input, pred_noise)
            x_start = maybe_clip(x_start)
            pred_res = x_input - x_start
            pred_res = maybe_clip(pred_res)
        elif self.objective == "pred_res":
            pred_res = model_output[0]
            pred_res = maybe_clip(pred_res)
            pred_noise = self.predict_noise_from_res(x, t, x_input, pred_res)
            x_start = x_input - pred_res
            x_start = maybe_clip(x_start)

        return ModelResPrediction(pred_res, pred_noise, x_start)

    def mask_predictions(self, x_input, mask, t, x_input_condition=0, x_self_cond=None, clip_denoised=True):

        mask_in = torch.cat((mask, x_input, x_input_condition), dim=1)

        maskmodel_out = self.mask_model(mask_in,
                                        t,
                                        x_self_cond)
        pred_maskres = maskmodel_out[0]
        pred_masknoise = maskmodel_out[1]

        mask_start = self.predict_start_from_res_noise(
            mask, t, pred_maskres, pred_masknoise)

        mask_start = torch.clamp(mask_start, -1., 1.)

        return MaskResPrediction(pred_maskres, pred_masknoise, mask_start)

    def p_mean_variance(self, x_input, x, mask, t, x_low_pass=0, x_self_cond=None):
        preds = self.model_predictions(
            x_input, x, mask, t, x_low_pass, x_self_cond)
        pred_res = preds.pred_res
        x_start = preds.pred_x_start

        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(
            pred_res=pred_res, x_start=x_start, x_t=x, t=t)
        return model_mean, posterior_variance, posterior_log_variance, x_start

    def p_mean_variance_mask(self, x_input, mask, t, x_input_condition=0, x_self_cond=None):
        preds = self.mask_predictions(
            x_input, mask, t, x_input_condition, x_self_cond)
        pred_maskres = preds.pred_maskres
        mask_start = preds.pred_mask_start

        model_mask_mean, posterior_mask_variance, posterior_mask_log_variance = self.q_posterior(
            pred_res=pred_maskres, x_start=mask_start, x_t=mask, t=t)
        return model_mask_mean, posterior_mask_variance, posterior_mask_log_variance, mask_start

    @torch.no_grad()
    def p_sample(self, x_input, x, mask, t: int, x_low_pass=0, x_self_cond=None):
        b, *_, device = *x.shape, x.device
        batched_times = torch.full(
            (x.shape[0],), t, device=x.device, dtype=torch.long)
        model_mean, _, model_log_variance, x_start = self.p_mean_variance(x_input, x=x, mask=mask,
            t=batched_times, x_low_pass=x_low_pass, x_self_cond=x_self_cond)
        noise = torch.randn_like(x) if t > 0 else 0.  # no noise if t == 0
        pred_img = model_mean + (0.5 * model_log_variance).exp() * noise
        return pred_img, x_start

    @torch.no_grad()
    def p_sample_mask(self, x_input, mask, t: int, x_input_condition=0, x_self_cond=None):
        b, *_, device = *x_input.shape, x_input.device
        batched_times = torch.full(
            (x_input.shape[0],), t, device=x_input.device, dtype=torch.long)

        model_mask_mean, _, model_mask_log_variance, mask_start = self.p_mean_variance_mask(x_input, mask=mask,
            t=batched_times, x_input_condition=x_input_condition, x_self_cond=x_self_cond)
        noise = torch.randn_like(x_input) if t > 0 else 0.  # no noise if t == 0
        pred_mask = model_mask_mean + (0.5 * model_mask_log_variance).exp() * noise
        return pred_mask, mask_start

    @torch.no_grad()
    def p_sample_loop(self, x_input, shape, last=True, eval=True):
        x_input = x_input[0]
        b, c, h, w = x_input.shape

        batch, device = shape[0], self.betas.device

        mask = torch.zeros(shape, device=device) + math.sqrt(self.sum_scale) * \
               torch.randn(shape, device=device)
        mask_ori = mask

        x_start = None
        ##
        x_low_pass_set = low_pass_filter_set(x_input, cutoff_freq_num=self.cutoff_freq, scale_factor=self.scale_factor)
        ##

        mask_dna, x_input_condition = self.miniDNA(torch.cat([x_low_pass_set, x_input], dim=1))
        x_low_pass_set = self.low_pass_downdim(x_low_pass_set)

        if not last:
            img_list = []
            mask_list = []

        for t in tqdm(reversed(range(0, self.num_timesteps)), desc='sampling loop time step', total=self.num_timesteps):

            self_cond = x_start if self.self_condition else None
            mask, mask_start = self.p_sample_mask(
                x_input, mask, t, x_input_condition, self_cond)

            if not last:
                mask_list.append(mask)

        mask = torch.clamp(mask, -1., 1.)
        x_input_blind = self.blind_processing(x_input)
        mask_predict = (mask + 1) / 2
        mask_predict = self.max_pool(mask_predict)
        mask_predict = torch.where(mask_predict > 0.5, torch.tensor(1.), torch.tensor(0.))

        #################
        if not eval:
            lth = 3
            random_pre = torch.zeros_like(mask_predict)
            x_r = torch.randint(lth, h - lth, (10,))
            y_r = torch.randint(lth, w - lth, (10,))
            for i in range(10):
                random_pre[:, :, x_r[i] - lth:x_r[i] + lth, y_r[i] - lth:y_r[i] + lth] = 1.

            mask_predict = mask_predict + random_pre
        ###################

        x_input_blind = (x_input_blind * (1. - mask_predict)) + (-1. * torch.ones_like(x_input) * mask_predict)

        if self.condition:
            img = x_input_blind + math.sqrt(self.sum_scale) * \
                  torch.randn(shape, device=device)
            input_add_noise = img
        else:
            img = torch.randn(shape, device=device)

        for t in tqdm(reversed(range(0, self.num_timesteps)), desc='sampling loop time step', total=self.num_timesteps):

            self_cond = x_start if self.self_condition else None
            # img, x_start = self.p_sample(
            #     x_input, img, mask, t, x_low_pass, self_cond)
            img, x_start = self.p_sample(
                x_input_blind, img, mask_predict, t, x_low_pass_set, self_cond)

            if not last:
                img_list.append(img)

        if self.condition:
            if not last:
                img_list = [input_add_noise]+img_list
                mask_list = [mask_ori]+mask_list
            else:
                img_list = [input_add_noise, img]
                mask_list = [mask_ori, mask]
            return unnormalize_to_zero_to_one(img_list), unnormalize_to_zero_to_one(mask_list)
        else:
            if not last:
                img_list = img_list
            else:
                img_list = [img]
            return unnormalize_to_zero_to_one(img_list)

    @torch.no_grad()
    def ddim_sample(self, x_input, shape, last=True, eval=True):
        if isinstance(x_input, list):
            x_input = x_input[1]


        batch, device, total_timesteps, sampling_timesteps, eta, objective = shape[
            0], self.betas.device, self.num_timesteps, self.sampling_timesteps, self.ddim_sampling_eta, self.objective

        # [-1, 0, 1, 2, ..., T-1] when sampling_timesteps == total_timesteps
        times = torch.linspace(-1, total_timesteps - 1,
                               steps=sampling_timesteps + 1)
        times = list(reversed(times.int().tolist()))
        # [(T-1, T-2), (T-2, T-3), ..., (1, 0), (0, -1)]
        time_pairs = list(zip(times[:-1], times[1:]))

        x_start = None
        type = "use_pred_noise"

        b, c, h, w = x_input.shape
        ##
        x_low_pass_set = low_pass_filter_set(x_input, cutoff_freq_num=self.cutoff_freq, scale_factor=self.scale_factor)
        ##

        mask_predict, x_input_condition = self.miniDNA(torch.cat([x_low_pass_set, x_input], dim=1))
        # mask_dna, x_input_condition = self.miniDNA(x_input)
        mask = mask_predict * 2 - 1

        if not last:
            img_list = []
            mask_list = []

        # x_input_blind = self.blind_processing(x_input)
        x_input_blind = self.up(self.blind_processing(self.down(x_input)))
        x_input_blind = self.up_process(x_input_blind)
        x_ori = x_input_blind
        mask_predict = self.max_pool(mask_predict)
        mask_predict = torch.where(mask_predict > 0.5, torch.tensor(1.), torch.tensor(0.))

        #################
        if not eval:
            lth = 3
            random_pre = torch.zeros_like(mask_predict)
            x_r = torch.randint(lth, h - lth, (10,))
            y_r = torch.randint(lth, w - lth, (10,))
            for i in range(10):
                random_pre[:, :, x_r[i]-lth:x_r[i]+lth, y_r[i]-lth:y_r[i]+lth] = 1.

            mask_predict = mask_predict + random_pre
        ###################

        x_input_blind = (x_input_blind * (1. - mask_predict)) + (-1. * torch.ones_like(x_input) * mask_predict)

        if self.condition:
            img = x_input_blind+math.sqrt(self.sum_scale) * \
                torch.randn(shape, device=device)
            input_add_noise = img
        else:
            img = torch.randn(shape, device=device)

        # for time, time_next in tqdm(time_pairs, desc='sampling loop time step'):
        for time, time_next in time_pairs:
            time_cond = torch.full(
                (batch,), time, device=device, dtype=torch.long)
            self_cond = x_start if self.self_condition else None

            # preds = self.model_predictions(
            #     x_input, img, mask, time_cond, x_low_pass, self_cond)
            preds = self.model_predictions(
                x_input_blind, img, time_cond, self_cond)

            pred_res = preds.pred_res
            pred_noise = preds.pred_noise
            x_start = preds.pred_x_start

            if time_next < 0:
                img = x_start
                if not last:
                    mask_list.append(mask)
                continue

            alpha_cumsum = self.alphas_cumsum[time]
            alpha_cumsum_next = self.alphas_cumsum[time_next]
            alpha = alpha_cumsum-alpha_cumsum_next

            betas2_cumsum = self.betas2_cumsum[time]
            betas2_cumsum_next = self.betas2_cumsum[time_next]
            betas2 = betas2_cumsum-betas2_cumsum_next
            betas = betas2.sqrt()
            betas_cumsum = self.betas_cumsum[time]
            betas_cumsum_next = self.betas_cumsum[time_next]
            sigma2 = eta * (betas2*betas2_cumsum_next/betas2_cumsum)
            sqrt_betas2_cumsum_next_minus_sigma2_divided_betas_cumsum = (
                betas2_cumsum_next-sigma2).sqrt()/betas_cumsum

            if eta == 0:
                noise = 0
            else:
                noise = torch.randn_like(img)

            if type == "use_pred_noise":
                img = img - alpha*pred_res - \
                    (betas_cumsum-(betas2_cumsum_next-sigma2).sqrt()) * \
                    pred_noise + sigma2.sqrt()*noise
            elif type == "use_x_start":
                img = sqrt_betas2_cumsum_next_minus_sigma2_divided_betas_cumsum*img + \
                    (1-sqrt_betas2_cumsum_next_minus_sigma2_divided_betas_cumsum)*x_start + \
                    (alpha_cumsum_next-alpha_cumsum*sqrt_betas2_cumsum_next_minus_sigma2_divided_betas_cumsum)*pred_res + \
                    sigma2.sqrt()*noise
            elif type == "special_eta_0":
                img = img - alpha*pred_res - \
                    (betas_cumsum-betas_cumsum_next)*pred_noise
            elif type == "special_eta_1":
                img = img - alpha*pred_res - betas2/betas_cumsum*pred_noise + \
                    betas*betas2_cumsum_next.sqrt()/betas_cumsum*noise

            if not last:
                img_list.append(img)
                # img_list.append(x_ori)

        if self.condition:
            if not last:
                # img_list = [input_add_noise]+img_list
                img_list = [x_ori] + img_list
                mask_list = [mask]+mask_list
            else:
                # img_list = [input_add_noise, img]
                img_list = [x_ori, img]
                mask_list = [mask, mask]
                # img_list = [input_add_noise, x_ori]
                # mask_list = [mask_ori, mask_start]
            return unnormalize_to_zero_to_one(img_list), unnormalize_to_zero_to_one(mask_list)
        else:
            if not last:
                img_list = img_list
            else:
                img_list = [img]
            return unnormalize_to_zero_to_one(img_list)

    @torch.no_grad()
    def sample(self, x_input=0, batch_size=16, last=True, eval=True):
        image_size, channels = self.image_size, self.channels
        sample_fn = self.p_sample_loop if not self.is_ddim_sampling else self.ddim_sample
        if self.condition:
            if self.input_condition and self.input_condition_mask:
                x_input[0] = normalize_to_neg_one_to_one(x_input[0])
            else:
                x_input = normalize_to_neg_one_to_one(x_input)
            batch_size, channels, h, w = x_input[0].shape
            size = (batch_size, channels, h, w)
        else:
            size = (batch_size, channels, image_size, image_size)
        return sample_fn(x_input, size, last=last, eval=eval)

    @torch.no_grad()
    def sample_GDM(self, x_input=0, last=True, eval=True):
        image_size, channels = self.image_size, self.channels
        sample_fn = self.p_sample_loop if not self.is_ddim_sampling else self.ddim_sample
        x_input = normalize_to_neg_one_to_one(x_input)
        batch_size, channels, h, w = x_input.shape
        size = (batch_size, channels, h, w)

        return sample_fn(x_input, size, last=last, eval=eval)

    def q_sample(self, x_start, x_res, t, noise=None):
        noise = default(noise, lambda: torch.randn_like(x_start))

        return (
            x_start+extract(self.alphas_cumsum, t, x_start.shape) * x_res +
            extract(self.betas_cumsum, t, x_start.shape) * noise
        )

    @property
    def loss_fn(self):
        if self.loss_type == 'l1':
            return F.l1_loss
        elif self.loss_type == 'l2':
            return F.mse_loss
        else:
            raise ValueError(f'invalid loss type {self.loss_type}')

    def p_losses(self, imgs, t, noise=None, mask_input=None, mask_noise=None):
        if isinstance(imgs, list):  # Condition
            x_input = imgs[1]
            x_start = imgs[0]  # gt = imgs[0], input = imgs[1]
            mask_start = imgs[2]
        else:  # Generation
            x_input = 0
            x_start = imgs
            mask_start = 0

        b, c, h, w = x_start.shape
        x_self_cond = None
        ##
        x_low_pass_set = low_pass_filter_set(x_input, cutoff_freq_num=self.cutoff_freq, scale_factor=self.scale_factor)
        ##

        mask_predict_ori, _ = self.miniDNA(torch.cat([x_low_pass_set, x_input], dim=1))

        x_input_blind_ori = self.up(self.blind_processing(self.down(x_input)))
        x_input_blind_ori = self.up_process(x_input_blind_ori)

        mask_predict = self.max_pool(mask_predict_ori)
        mask_predict = torch.where(mask_predict > 0.5, torch.tensor(1.), torch.tensor(0.))

        #################
        lth = 3
        random_pre = torch.zeros_like(mask_predict)
        x_r = torch.randint(lth, h - lth, (10,))
        y_r = torch.randint(lth, w - lth, (10,))
        for i in range(10):
            random_pre[:, :, x_r[i]-lth:x_r[i]+lth, y_r[i]-lth:y_r[i]+lth] = 1.

        mask_predict = mask_predict + random_pre
        ###################

        x_input_blind = (x_input_blind_ori * (1. - mask_predict)) + (-1. * torch.ones_like(x_input) * mask_predict)

        noise = default(noise, lambda: torch.randn_like(x_start))
        x_res = x_input_blind - x_start
        x = self.q_sample(x_start, x_res, t, noise=noise)

        x_in = torch.cat((x, x_input_blind), dim=1)
        model_out = self.model(x_in,
                               t,
                               x_self_cond)

        target = []
        if self.objective == 'pred_res_noise':
            target.append(x_res)
            target.append(noise)

            pred_res = model_out[0]
            pred_noise = model_out[1]
        elif self.objective == 'pred_res_add_noise':
            target.append(x_res)
            target.append(x_res+noise)

            pred_res = model_out[0]
            pred_noise = model_out[1]-model_out[0]
        elif self.objective == 'pred_x0_noise':
            target.append(x_start)
            target.append(noise)

            pred_res = x_input-model_out[0]
            pred_noise = model_out[1]
        elif self.objective == 'pred_x0_add_noise':
            target.append(x_start)
            target.append(x_start+noise)

            pred_res = x_input-model_out[0]
            pred_noise = model_out[1] - model_out[0]
        elif self.objective == "pred_noise":
            target.append(noise)

            pred_noise = model_out[0]

        elif self.objective == "pred_res":
            target.append(x_res)

            pred_res = model_out[0]

        else:
            raise ValueError(f'unknown objective {self.objective}')

        u_loss = False
        if u_loss:
            x_u = self.q_posterior_from_res_noise(pred_res, pred_noise, x, t)
            u_gt = self.q_posterior_from_res_noise(x_res, noise, x, t)
            loss = 10000*self.loss_fn(x_u, u_gt, reduction='none')
        else:
            loss = 0

            for i in range(len(model_out)):
                loss = loss + \
                    self.loss_fn(model_out[i], target[i], reduction='none')

            # loss = loss + \
            #        self.perceptual(x_input_blind_ori, x_start)[0]
            loss = loss + \
                   self.loss_fn(x_input_blind_ori, x_start)

            ##
            loss = loss + SoftIoULoss(mask_predict_ori, (mask_start + 1) / 2)

        loss = reduce(loss, 'b ... -> b (...)', 'mean')
        return loss.mean()

    def forward(self, img, *args, **kwargs):
        if isinstance(img, list):
            b, c, h, w, device, img_size, = * \
                img[0].shape, img[0].device, self.image_size
        else:
            b, c, h, w, device, img_size, = *img.shape, img.device, self.image_size
        # assert h == img_size and w == img_size, f'height and width of image must be {img_size}'
        t = torch.randint(0, self.num_timesteps, (b,), device=device).long()

        img = normalize_to_neg_one_to_one(img)

        return self.p_losses(img, t, *args, **kwargs)
