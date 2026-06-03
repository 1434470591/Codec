from configs.cs5g1_qllm_2560_codec_quant_ch256_512_512_tfb1 import get_config as get_base_config


def get_config():
    config = get_base_config()
    config.trainer_config.batch_size = 128
    config.trainer_config.distributed = False
    config.trainer_config.world_size = 1
    config.trainer_config.model_dir = "$CKPTS/cs5g1_qllm_2560_codec_quant_ch256_512_512_tfb1_bs128_fp16"
    return config
