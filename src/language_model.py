import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


class LanguageModel:
    def __init__(self, model_name, dtype=torch.float16, device_map="auto"):
        print(f"Loading model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, use_fast=True, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map=device_map,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        self.model.eval()
        self.supports_system = self._detect_system_support()
        print(f"Model loaded. system-role supported: {self.supports_system}")

    def _detect_system_support(self):
        try:
            self.tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": "x"},
                    {"role": "user", "content": "y"},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            return True
        except Exception:
            return False

    def _format(self, user_text, system_text):
        if system_text is not None and self.supports_system:
            messages = [
                {"role": "system", "content": system_text},
                {"role": "user", "content": user_text},
            ]
        elif system_text is not None:
            messages = [{"role": "user", "content": f"{system_text}\n\n{user_text}"}]
        else:
            messages = [{"role": "user", "content": user_text}]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def generate(
        self,
        user_text,
        system_text=None,
        max_new_tokens=256,
        temperature=0.0,
        top_p=0.95,
        max_input_tokens=None,
    ):
        formatted = self._format(user_text, system_text)
        tok_kwargs = {"return_tensors": "pt"}
        if max_input_tokens is not None:
            tok_kwargs.update(truncation=True, max_length=max_input_tokens)
        inputs = self.tokenizer(formatted, **tok_kwargs).to(self.model.device)

        gen_kwargs = dict(
            **inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        if temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
        else:
            gen_kwargs.update(do_sample=False)

        with torch.no_grad():
            out = self.model.generate(**gen_kwargs)
        return self.tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()