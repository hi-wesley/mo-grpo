from typing import Literal

import torch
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
        # Simple prompt variations for different "modes"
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

        gen = self.model.generate(
            input_ids=input_ids,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            top_p=0.9,
            temperature=0.7,
            pad_token_id=self.tokenizer.pad_token_id,
        )

        # decode only new tokens
        prompt_len = input_ids.shape[1]
        resp_ids = gen[0, prompt_len:]
        return self.tokenizer.decode(resp_ids, skip_special_tokens=True).strip()


if __name__ == "__main__":
    translator = MTTranslator("checkpoints/mt-mogrpo/step-3000")
    src = "Over the past decade, our lives have changed through technology, with many working from home..."
    print(translator.translate(src, mode="high_readability"))
