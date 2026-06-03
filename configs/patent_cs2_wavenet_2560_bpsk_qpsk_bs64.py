from configs.patent_wavenet_2560_bpsk_qpsk_bs64_base import get_config as get_base_config


def get_config():
    config = get_base_config()

    config.dataset_config[1]["interference"] = "$DATASETS/cs2/interference"
    config.val_dataset[1]["mixtures"] = "$DATASETS/patent/bpsk_qpsk_50_50/separation_cs2_2560/mix_val_2560"
    config.test_datasets[0]["dataset_path"] = "$DATASETS/patent/bpsk_qpsk_50_50/separation_cs2_2560/test_bpsk_2560"
    config.test_datasets[1]["dataset_path"] = "$DATASETS/patent/bpsk_qpsk_50_50/separation_cs2_2560/test_qpsk_2560"
    config.trainer_config.model_dir = "$CKPTS/patent_cs2_wavenet_2560_bpsk_qpsk_bs64_fp16"

    return config
