import torch
import numpy as np

from rfcutils2.utils import get_demod_soi
import utils.data_transforms as data_transforms 

SOI_TYPE_ID_TO_NAME = {
    0: "bpsk",
    1: "qpsk",
}


def cut_to_sync_offset(x, offsets, ber_sync):
    # x has shape [B, s] of complex values.
    # starting pos of x[i] in original signal from the dataset is offsets[i]
    # to compute BER, we need ber_sync to divide starting pos and length
    # so we cut off prefix and suffix to satisfy that
    new_len = x.shape[1] - ber_sync
    start_pos = ber_sync - torch.remainder(offsets, ber_sync)
    slice_idx = start_pos[:, None] + torch.arange(new_len, device=x.device)
    return torch.take_along_dim(x, slice_idx, dim=1)


def _demod_bits(waveform, soi_type):
    demod_soi = get_demod_soi(soi_type)
    bits, _ = demod_soi(waveform.cpu().numpy())
    return bits.numpy()


def compute_ber_complex(pred, target, offsets, ber_sync, soi_type, soi_type_id=None):
    """Compute sample-averaged BER for homogeneous or mixed-modulation batches."""

    if ber_sync != 1:
        pred = cut_to_sync_offset(pred, offsets, ber_sync)
        target = cut_to_sync_offset(target, offsets, ber_sync)

    if soi_type_id is None:
        bit_est = _demod_bits(pred, soi_type)
        bit_gt = _demod_bits(target, soi_type)
        return float(np.mean(bit_est != bit_gt))

    soi_type_id = soi_type_id.detach().cpu().numpy().reshape(-1)
    sample_bers = []
    for cur_type_id in np.unique(soi_type_id):
        cur_soi_type = SOI_TYPE_ID_TO_NAME[int(cur_type_id)]
        mask = np.flatnonzero(soi_type_id == cur_type_id)
        mask_tensor = torch.as_tensor(mask, device=pred.device)
        bit_est = _demod_bits(pred[mask_tensor], cur_soi_type)
        bit_gt = _demod_bits(target[mask_tensor], cur_soi_type)
        sample_bers.append(np.mean(bit_est != bit_gt, axis=1))
    return float(np.concatenate(sample_bers).mean())


def compute_ber(pred, target, offsets, ber_sync, soi_type, soi_type_id=None):
    pred = data_transforms.stacked_to_complex(pred)
    target = data_transforms.stacked_to_complex(target)
    return compute_ber_complex(pred, target, offsets, ber_sync, soi_type, soi_type_id)
