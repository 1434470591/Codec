from configs.patent_cs3_qllm_2560_cycle_switchcodec_bs128_2gpu import get_config as get_base_config


def get_config():
    config = get_base_config()

    config.trainer_config.resume_from = (
        "$CKPTS/patent_cs3_qllm_2560_cycle_switchcodec_bs128_2gpu_fp16/model_last.pt"
    )
    config.trainer_config.resume_model_only = True
    config.trainer_config.save_every = 1000000000
    config.optimizer_config[1].lr = 1e-5

    return config
