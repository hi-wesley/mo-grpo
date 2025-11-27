from config import MTMOGRPOConfig
from trainer import MachineTranslationMOGRPOTrainer


def main():
    cfg = MTMOGRPOConfig(
        # override here if you want
        model_name="meta-llama/Llama-3.2-3B-Instruct",
        dataset_name="wmt14",
        dataset_config="de-en",  # or "en-ja", "en-zh" etc.
        source_lang="en",
        target_lang="ja",
        max_train_steps=3000,
    )

    trainer = MachineTranslationMOGRPOTrainer(cfg, device="cuda")
    trainer.train()


if __name__ == "__main__":
    main()
