import configs.base_configs as base_configs
from configs.base_configs import ModelType
import ml_collections


def get_config():
    config = base_configs.get_config()

    config.model_type = ModelType.WAVENET
    config.dataset_config = [
        "RFDataset",
        dict(
            soi="$DATASETS/patent/bpsk_qpsk_50_50/train",
            interference="$DATASETS/cs5g1/interference",
            sinr_lo=-33.0,
            sinr_hi=3.0,
            signal_length=2560,
            load_to_ram=False,
        ),
    ]
    config.val_dataset = [
        "DeterministicDataset",
        dict(
            mixtures="$DATASETS/patent/bpsk_qpsk_50_50/separation_cs5g1_2560/mix_val_2560",
            signal_length=2560,
            load_to_ram=False,
        ),
    ]
    config.test_datasets = [
        {
            "label": "patent_bpsk",
            "dataset_path": "$DATASETS/patent/bpsk_qpsk_50_50/separation_cs5g1_2560/test_bpsk_2560",
            "expansion": "id",
            "batch_size": 64,
        },
        {
            "label": "patent_qpsk",
            "dataset_path": "$DATASETS/patent/bpsk_qpsk_50_50/separation_cs5g1_2560/test_qpsk_2560",
            "expansion": "id",
            "batch_size": 64,
        },
    ]
    config.test_every_epochs = 10

    config.model_config = [
        "WaveNet",
        ml_collections.ConfigDict(
            dict(
                input_channels=2,
                residual_channels=128,
                dilation_cycle_length=10,
                residual_layers=30,
                is_causal=False,
                lookahead_tokens=0,
            )
        ),
    ]
    config.optimizer_config = [
        "AdamW",
        ml_collections.ConfigDict(
            dict(
                lr=1e-4,
                weight_decay=0.01,
            )
        ),
    ]
    config.lr_scheduler_config = [
        "ReduceLROnPlateau",
        ml_collections.ConfigDict(),
    ]
    config.trainer_config.model_dir = "$CKPTS/patent_cs5g1_wavenet_2560_bpsk_qpsk_bs64_fp16"
    config.trainer_config.batch_size = 64
    config.trainer_config.distributed = False
    config.trainer_config.world_size = 1
    config.trainer_config.fp16 = True
    config.trainer_config.save_every = 1000000000
    config.soi_type = "qpsk"

    return config
