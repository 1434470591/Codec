import configs.base_configs as base_configs
from configs.base_configs import ModelType
import ml_collections


def get_config():
    config = base_configs.get_config()

    config.model_type = ModelType.QUANTIZED_LLM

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
    config.test_every_epochs = 1

    config.model_config = [
        "QuantOutputTransformer",
        ml_collections.ConfigDict(
            dict(
                tokenizer_path="/workspace/rf_iclr/runs/cycle_switchcodec_bpsk_qpsk_patent_bs256_cosine_lr1e-4_to1e-6/best_val.ckpt",
                tokenizer_config=dict(
                    patch_channels=8,
                    channels=[128, 256, 256],
                    resnet_count=3,
                    signal_length=2560,
                    num_experts=2,
                    fsq_bits=6,
                    residual_fsq_levels=[3, 3, 3],
                    is_causal=False,
                    num_transformer_blocks=4,
                    lookahead_tokens=0,
                    use_rope=False,
                    samples_per_symbol=16,
                ),
                transformer_config=dict(
                    n_encoder_layers=14,
                    n_decoder_layers=14,
                    embed_dim=768,
                    n_head=12,
                    bias=True,
                    dropout=0.0,
                    block_size=160,
                    encoder_causality=(None, None),
                    decoder_causality=(None, 0),
                    cross_causality=(None, None),
                    max_seq_len=160,
                    quantized_io=True,
                    input_vocab_size=3888,
                    cond_dim=96,
                ),
                llm_style=True,
                tokenize_input=False,
                tokenizer_type="cycle_switchcodec",
            )
        ),
    ]

    config.optimizer_config = [
        "AdamW",
        ml_collections.ConfigDict(
            dict(
                lr=0.0001,
                weight_decay=0.01,
            )
        ),
    ]

    config.lr_scheduler_config = [
        "ReduceLROnPlateau",
        ml_collections.ConfigDict(),
    ]

    config.trainer_config.model_dir = "$CKPTS/patent_cs5g1_qllm_2560_cycle_switchcodec_bs128_2gpu_fp16"
    config.trainer_config.batch_size = 128
    config.trainer_config.fp16 = True
    config.trainer_config.distributed = True
    config.trainer_config.world_size = 2
    config.trainer_config.save_every = 100000
    config.window_size = 16
    config.context_size = (16, 16)
    config.soi_type = "qpsk"

    return config
