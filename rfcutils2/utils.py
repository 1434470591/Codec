from rfcutils2.bpsk_helper_fn import bpsk_matched_filter_demod as bpsk_soi_demod
from rfcutils2.qpsk_helper_fn import qpsk_matched_filter_demod as old_soi_demod
from rfcutils2.qpsk_icassp_helper_fn import qpsk_matched_filter_demod as icassp_soi_demod


def get_demod_soi(soi_type):
    if soi_type in ("old", "qpsk"):
        return old_soi_demod
    elif soi_type == "icassp":
        return icassp_soi_demod
    elif soi_type == "bpsk":
        return bpsk_soi_demod
    else:
        raise ValueError("Unknown soi type")
