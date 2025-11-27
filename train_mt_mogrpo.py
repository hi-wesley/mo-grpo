from config import MTMOGRPOConfig
from trainer import MachineTranslationMOGRPOTrainer


def main():
    # Use whatever defaults you defined in config.py
    # (model_name, dataset_name, dataset_config, source_lang, target_lang, etc.)
    cfg = MTMOGRPOConfig()

    trainer = MachineTranslationMOGRPOTrainer(cfg, device="cuda")
    trainer.train()


if __name__ == "__main__":
    main()
