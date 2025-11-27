import torch
from typing import Literal
from transformers import AutoTokenizer, AutoModelForCausalLM


class MTTranslator:
    def __init__(self, ckpt_dir: str, device: str = "cuda"):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.model = AutoModelForCausalLM.from_pretrained(ckpt_dir).to(device)
        self.model.eval()

    @torch.no_grad()
    def translate(
        self,
        text: str,
        src_lang: str = "en",
        tgt_lang: str = "ja",
        mode: Literal["default", "high_readability", "literal"] = "default",
        max_new_tokens: int = 128,
    ) -> str:
        # Prompt variants
        if mode == "high_readability":
            instr = (
                f"Translate the following {src_lang} text into {tgt_lang} that is "
                "very easy to read for children and non-native speakers.\n"
            )
        elif mode == "literal":
            instr = (
                f"Translate the following {src_lang} text into {tgt_lang} as literally "
                "and faithfully as possible, keeping sentence structure close.\n"
            )
        else:
            instr = (
                f"Translate the following {src_lang} text into high-quality, "
                f"easily readable {tgt_lang}.\n"
            )

        prompt = instr + text.strip()

        enc = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        input_ids = enc["input_ids"].to(self.device)
        attn = enc["attention_mask"].to(self.device)

        # Greedy generation; force at least a few new tokens
        gen = self.model.generate(
            input_ids=input_ids,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            min_new_tokens=5,
            do_sample=False,
            num_beams=1,
            pad_token_id=self.tokenizer.pad_token_id,
        )

        # Just decode EVERYTHING so we can see what the model is doing
        full_text = self.tokenizer.decode(gen[0], skip_special_tokens=True).strip()
        return full_text


if __name__ == "__main__":
    translator = MTTranslator("checkpoints/mt-mogrpo/step-20")

    while True:
        text = input("EN: ").strip()
        if not text:
            break

        print("JA (default):", translator.translate(text, src_lang="en", tgt_lang="ja", mode="default"))
        print("JA (high_readability):", translator.translate(text, src_lang="en", tgt_lang="ja", mode="high_readability"))
        print()
