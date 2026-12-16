"""Model wrapper shared by the Gradio demo and the AI2-THOR runner.

``Model(path, backend)(scene, instruction, feedback=None)`` returns the raw text
the model generated for one prompt (thinking off, greedy decoding).
"""

from __future__ import annotations

from aadesh_sim.prompt import format_messages

DEFAULT_MODEL = "prabhsurat/aadesh-qwen3.5-4b"


class Model:
    def __init__(self, path: str = DEFAULT_MODEL, backend: str = "hf", gpu_memory_utilization: float = 0.85):
        self.backend = backend
        if backend == "vllm":
            from vllm import LLM, SamplingParams
            self.llm = LLM(model=path, max_model_len=12288, limit_mm_per_prompt={"image": 0, "video": 0},
                           gpu_memory_utilization=gpu_memory_utilization)
            self.params = SamplingParams(temperature=0.0, max_tokens=512)
            self.wm_params = SamplingParams(temperature=0.0, max_tokens=1200)
        else:
            import torch
            import transformers
            from transformers import AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(path)
            self.model, last = None, None
            for cls_name in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
                try:
                    cls = getattr(transformers, cls_name)
                    self.model = cls.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="auto")
                    break
                except Exception as e:  # try the next class
                    last = e
            if self.model is None:
                raise last
            self.model.eval()

    def __call__(self, scene, instruction, feedback=None) -> str:
        return self._generate(format_messages(scene, instruction, feedback), 512)

    def imagine(self, scene, instruction, plan) -> str:
        """World-model mode (v5+): predict what each step of ``plan`` will do."""
        from aadesh_sim.imagine import wm_rollout_row
        from aadesh_sim.worldmodel import format_wm_messages
        row = {"scene": scene, "instruction": instruction}
        return self._generate(format_wm_messages(wm_rollout_row(row, plan)), 1200)

    def _generate(self, messages, max_tokens: int) -> str:
        if self.backend == "vllm":
            params = self.params if max_tokens <= 512 else self.wm_params
            out = self.llm.chat([messages], params, use_tqdm=False,
                                chat_template_kwargs={"enable_thinking": False})
            return out[0].outputs[0].text
        import torch
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)
        ids = self.tok(text, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            gen = self.model.generate(**ids, max_new_tokens=max_tokens, do_sample=False)
        return self.tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
