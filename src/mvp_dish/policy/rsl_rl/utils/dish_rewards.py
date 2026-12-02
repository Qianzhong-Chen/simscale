"""Shared two-part reward and supervised warmup utilities."""
import torch


def masked_mse(prediction, target, valid):
    mask = valid[..., None].to(prediction.dtype)
    return ((prediction-target).square()*mask).sum() / (mask.sum().clamp_min(1)*prediction.shape[-1])


def tracking_weight(train_step, config):
    fraction = min(max(train_step / config['anneal_updates'], 0.), 1.)
    return config['initial_weight'] + fraction*(config['final_weight']-config['initial_weight'])


def chunk_return(tracking, success, valid, weight, gamma, chunk_size):
    discounts = gamma ** torch.arange(chunk_size, device=tracking.device)
    return ((weight*tracking/chunk_size+success)*valid*discounts).sum(-1)
