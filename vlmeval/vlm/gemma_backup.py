from PIL import Image
import torch
import torch.nn as nn

from .base import BaseModel
from ..smp import *

from io import BytesIO
import base64
from mimetypes import guess_type

import os
import csv
import logging
from collections import defaultdict

try:
    import bitsandbytes as bnb
except ImportError:
    bnb = None

# ==========================================
# 1. Quantization Helpers (For PaliGemma)
# ==========================================
def linear_to_bnb8bit_cpu(linear: nn.Linear, threshold: float = 6.0, compute_dtype=torch.bfloat16) -> bnb.nn.Linear8bitLt:
    new = bnb.nn.Linear8bitLt(
        linear.in_features, linear.out_features, bias=(linear.bias is not None),
        has_fp16_weights=False, threshold=threshold, device="cpu",
    )
    with torch.no_grad():
        new.weight.data.copy_(linear.weight.detach().to("cpu", compute_dtype).contiguous())
        if linear.bias is not None:
            new.bias.data.copy_(linear.bias.detach().to("cpu", compute_dtype).contiguous())
    new.requires_grad_(False)
    return new

def replace_linear_with_bnb8bit_inplace(root: nn.Module, threshold: float = 6.0, compute_dtype=torch.bfloat16):
    for name, child in list(root.named_children()):
        if isinstance(child, nn.Linear):
            setattr(root, name, linear_to_bnb8bit_cpu(child, threshold=threshold, compute_dtype=compute_dtype))
        else:
            replace_linear_with_bnb8bit_inplace(child, threshold=threshold, compute_dtype=compute_dtype)

def linear_to_bnb4bit_cpu(linear: nn.Linear, quant_type="nf4", compute_dtype=torch.bfloat16) -> bnb.nn.Linear4bit:
    new = bnb.nn.Linear4bit(
        linear.in_features, linear.out_features, bias=(linear.bias is not None),
        compute_dtype=compute_dtype, quant_type=quant_type, compress_statistics=True, device="cpu"
    )
    with torch.no_grad():
        new.weight.data.copy_(linear.weight.detach().to("cpu", compute_dtype).contiguous())
        if linear.bias is not None:
            new.bias.data.copy_(linear.bias.detach().to("cpu", compute_dtype).contiguous())
    new.requires_grad_(False)
    return new

def replace_linear_with_bnb4bit_inplace(root: nn.Module, quant_type="nf4", compute_dtype=torch.bfloat16):
    for name, child in list(root.named_children()):
        if isinstance(child, nn.Linear):
            setattr(root, name, linear_to_bnb4bit_cpu(child, quant_type=quant_type, compute_dtype=compute_dtype))
        else:
            replace_linear_with_bnb4bit_inplace(child, quant_type=quant_type, compute_dtype=compute_dtype)

# Accessors
def get_vision_tower(model):
    if hasattr(model, "vision_tower"): return model.vision_tower
    if hasattr(model, "model") and hasattr(model.model, "vision_tower"): return model.model.vision_tower
    return None

def get_projector(model):
    if hasattr(model, "multi_modal_projector"): return model.multi_modal_projector
    if hasattr(model, "model") and hasattr(model.model, "multi_modal_projector"): return model.model.multi_modal_projector
    return None

def get_llm(model):
    if hasattr(model, "language_model"): return model.language_model
    if hasattr(model, "model") and hasattr(model.model, "language_model"): return model.model.language_model
    return None

def quantize_vision_int8_cpu(model, threshold: float = 6.0, compute_dtype=torch.bfloat16):
    vt = get_vision_tower(model)
    if vt is None: return
    layers = None
    if hasattr(vt, "vision_model") and hasattr(vt.vision_model, "encoder"): layers = vt.vision_model.encoder.layers
    elif hasattr(vt, "layers"): layers = vt.layers
    if layers:
        for layer in layers:
            replace_linear_with_bnb8bit_inplace(layer, threshold=threshold, compute_dtype=compute_dtype)

def quantize_projector_int8_cpu(model, threshold: float = 6.0, compute_dtype=torch.bfloat16):
    proj = get_projector(model)
    if proj: replace_linear_with_bnb8bit_inplace(proj, threshold=threshold, compute_dtype=compute_dtype)

def quantize_llm_int4_cpu(model, compute_dtype=torch.bfloat16):
    llm = get_llm(model)
    if llm: replace_linear_with_bnb4bit_inplace(llm, compute_dtype=compute_dtype)


# ==========================================
# 2. Timer Profiler
# ==========================================
class SubmoduleTimer:
    def __init__(self, model):
        self.model = model
        self.handles = []
        self.events = []
        self.llm_forward_count = 0

    def attach_hook(self, module, name):
        def pre_hook(mod, inp):
            start_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            if not hasattr(mod, "start_events"): mod.start_events = []
            mod.start_events.append(start_ev)

        def post_hook(mod, inp, out):
            end_ev = torch.cuda.Event(enable_timing=True)
            end_ev.record()
            if hasattr(mod, "start_events") and len(mod.start_events) > 0:
                start_ev = mod.start_events.pop()
                if name == "LLM":
                    if self.llm_forward_count == 0: self.events.append(("LLM_TTFT", start_ev, end_ev))
                    else: self.events.append(("LLM_Decode", start_ev, end_ev))
                    self.llm_forward_count += 1
                else:
                    self.events.append((name, start_ev, end_ev))

        self.handles.append(module.register_forward_pre_hook(pre_hook))
        self.handles.append(module.register_forward_hook(post_hook))

    def start(self):
        self.events = []
        self.llm_forward_count = 0
        
        # 1. Vision Tower Timer
        vt = get_vision_tower(self.model)
        if vt is not None:
            self.attach_hook(vt, "Vision_Total")
            if hasattr(vt, "vision_model") and hasattr(vt.vision_model, "embeddings"):
                embed = vt.vision_model.embeddings
                if hasattr(embed, "patch_embedding"): self.attach_hook(embed.patch_embedding, "Vision_patch_embed")
            
            layers = None
            if hasattr(vt, "vision_model") and hasattr(vt.vision_model, "encoder"): layers = vt.vision_model.encoder.layers
            elif hasattr(vt, "layers"): layers = vt.layers
            if layers:
                for i, blk in enumerate(layers):
                    self.attach_hook(blk, f"Vision_layer_{i:02d}")
        
        # 2. Projector Timer
        proj = get_projector(self.model)
        if proj:
            self.attach_hook(proj, "Projector_Total")
            
        # 3. LLM Timer
        llm = get_llm(self.model)
        if llm:
            self.attach_hook(llm, "LLM")

    def stop_and_summary(self):
        for h in self.handles: h.remove()
        self.handles = []
        
        torch.cuda.synchronize()
        times = defaultdict(float)
        for name, start_ev, end_ev in self.events:
            times[name] += start_ev.elapsed_time(end_ev)
            
        self.events = []
        summary = {}

        if "Vision_Total" in times: summary["Vision_Total_ms"] = round(times.pop("Vision_Total"), 2)
        if "Projector_Total" in times: summary["Projector_Total_ms"] = round(times.pop("Projector_Total"), 2)
        
        vision_layers = {}
        if "Vision_patch_embed" in times: vision_layers["patch_embed"] = round(times.pop("Vision_patch_embed"), 2)
        for k in sorted(list(times.keys())):
            if k.startswith("Vision_layer_"):
                layer_idx = k.split("_")[-1]
                vision_layers[f"layer_{layer_idx}"] = round(times.pop(k), 2)
        if vision_layers: summary["Vision_Layers_ms"] = vision_layers

        if "LLM_TTFT" in times: summary["LLM_TTFT_ms"] = round(times.pop("LLM_TTFT"), 2)
        if "LLM_Decode" in times:
            decode_steps = self.llm_forward_count - 1
            tpot = times.pop("LLM_Decode") / decode_steps if decode_steps > 0 else 0
            summary["LLM_TPOT_ms"] = round(tpot, 2)
        elif self.llm_forward_count > 0:
            summary["LLM_TPOT_ms"] = 0.0

        return summary


class PaliGemma(BaseModel):
    INSTALL_REQ = False
    INTERLEAVE = False

    def __init__(self, model_path='google/paligemma-3b-mix-448', **kwargs):
        super().__init__()
        try:
            from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
        except Exception as e:
            logging.critical('Please install the latest version transformers.')
            raise e

        self.model_path = model_path
        self.kwargs = kwargs
        self.quant_mode = kwargs.get('quant_mode', None)

        # 🚀 하드웨어 지원 여부에 따른 데이터 타입 자동 결정
        if torch.cuda.is_bf16_supported():
            self.compute_dtype = torch.bfloat16
        else:
            self.compute_dtype = torch.float16
            logging.warning("해당 기기에서 bfloat16을 지원하지 않아 float16으로 폴백(Fallback)합니다. Gemma 모델은 float16 환경에서 NaN 에러가 발생할 수 있습니다.")

        # 양자화 시 CPU에 먼저 로드
        if self.quant_mode:
            device_map = {'': 'cpu'}
        else:
            device_map = 'auto'

        logging.info(f"Loading PaliGemma model: {model_path} (quant_mode={self.quant_mode}, dtype={self.compute_dtype})")
        
        model = PaliGemmaForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=self.compute_dtype,
            device_map=device_map,
        ).eval()

        # CPU 상태에서 양자화 (In-place) 적용
        if self.quant_mode:
            if bnb is None:
                raise ImportError("bitsandbytes is not installed.")
            
            logging.info(f"Applying Custom Quantization: {self.quant_mode}")
            
            if self.quant_mode == 'llm_int4':
                quantize_llm_int4_cpu(model, self.compute_dtype)
            elif self.quant_mode == 'proj_int8':
                quantize_projector_int8_cpu(model, threshold=6.0, compute_dtype=self.compute_dtype)
            elif self.quant_mode == 'proj_int8_llm_int4':
                quantize_projector_int8_cpu(model, threshold=6.0, compute_dtype=self.compute_dtype)
                quantize_llm_int4_cpu(model, self.compute_dtype)
            elif self.quant_mode == 'vision_int8':
                quantize_vision_int8_cpu(model, threshold=6.0, compute_dtype=self.compute_dtype)
            elif self.quant_mode == 'vision_int8_llm_int4':
                quantize_vision_int8_cpu(model, threshold=6.0, compute_dtype=self.compute_dtype)
                quantize_llm_int4_cpu(model, self.compute_dtype)
            
            self.model = model.cuda()
        else:
            self.model = model.cuda()
            
        self.processor = AutoProcessor.from_pretrained(model_path)

    def _save_profiling_results(self, prompt, dataset, timing_summary, peak_mem_gb):
        """CSV에 프로파일링 결과를 저장하는 헬퍼 함수"""
        flat_data = {
            'Dataset': dataset or 'Unknown',
            'Prompt_Preview': prompt[:50] + ('...' if len(prompt) > 50 else ''),
            'Peak_VRAM_GB': round(peak_mem_gb, 3),
            'Vision_Total_ms': timing_summary.get('Vision_Total_ms', 0),
            'Projector_Total_ms': timing_summary.get('Projector_Total_ms', 0),
            'LLM_TTFT_ms': timing_summary.get('LLM_TTFT_ms', 0),
            'LLM_TPOT_ms': timing_summary.get('LLM_TPOT_ms', 0),
        }
        if "Vision_Layers_ms" in timing_summary:
            for k, v in timing_summary["Vision_Layers_ms"].items():
                flat_data[f"Vision_{k}"] = v
                
        os.makedirs(f'profiling_results/{self.model_path.split("/")[-1]}', exist_ok=True)
        csv_filename = f'profiling_results/{self.model_path.split("/")[-1]}/profiling_{dataset or "unknown"}_{self.quant_mode}.csv'
        
        file_exists = os.path.isfile(csv_filename)
        fieldnames = list(flat_data.keys())
        
        with open(csv_filename, mode='a', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow(flat_data)

    def generate_inner(self, message, dataset=None):
        prompt, image_path = self.message_to_promptimg(message, dataset=dataset)
        image = Image.open(image_path).convert('RGB')

        # <image> 경고문 관련 해결
        if "<image>" not in prompt:
            prompt = "<image>" + prompt

        model_inputs = self.processor(
            text=prompt, images=image, return_tensors='pt'
        ).to('cuda')
        
        # 모델의 데이터 타입에 맞게 입력 텐서 캐스팅 (bfloat16 또는 float16)
        for k, v in model_inputs.items():
            if torch.is_tensor(v) and v.dtype in [torch.float32, torch.float16, torch.bfloat16]:
                model_inputs[k] = v.to(self.model.dtype)
                
        input_len = model_inputs['input_ids'].shape[-1]

        # ⏱️ 타이머 시작 및 VRAM 추적
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        timer = SubmoduleTimer(self.model)
        timer.start()

        with torch.inference_mode():
            # max_new_tokens가 kwargs에 있다면 사용하고 없으면 기본값 512 적용
            max_new_tokens = self.kwargs.get('max_new_tokens', 512)
            generation = self.model.generate(
                **model_inputs, max_new_tokens=max_new_tokens, do_sample=False
            )
            
        # ⏱️ 타이머 종료 및 기록
        timing_summary = timer.stop_and_summary()
        peak_mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        self._save_profiling_results(prompt, dataset, timing_summary, peak_mem_gb)

        generation = generation[0][input_len:]
        res = self.processor.decode(generation, skip_special_tokens=True)
        return res


class Gemma3(BaseModel):

    INSTALL_REQ = False
    INTERLEAVE = True

    def __init__(self, model_path='google/gemma-3-4b-it', **kwargs):
        logging.info(
            "Please install transformers via \n"
            "pip install git+https://github.com/huggingface/transformers@v4.49.0-Gemma-3"
        )
        try:
            from transformers import AutoProcessor, Gemma3ForConditionalGeneration
            import torch
        except Exception as e:
            logging.critical('Please install torch and transformers')
            raise e

        self.use_vllm = kwargs.get('use_vllm', False)
        self.limit_mm_per_prompt = 24
        if self.use_vllm:
            from vllm import LLM, SamplingParams
            # Set tensor_parallel_size [8, 4, 2, 1] based on the number of available GPUs
            gpu_count = torch.cuda.device_count()
            if gpu_count >= 8:
                tp_size = 8
            elif gpu_count >= 4:
                tp_size = 4
            elif gpu_count >= 2:
                tp_size = 2
            else:
                tp_size = 1
            logging.info(
                f'Using vLLM for Llama4 inference with {tp_size} GPUs (available: {gpu_count})'
            )
            import os
            if os.environ.get('VLLM_WORKER_MULTIPROC_METHOD') != 'spawn':
                logging.warning(
                    'VLLM_WORKER_MULTIPROC_METHOD is not set to spawn.'
                    'Use \'export VLLM_WORKER_MULTIPROC_METHOD=spawn\' to avoid potential multi-process issues'
                )
            self.llm = LLM(
                model=model_path,
                max_num_seqs=4,
                max_model_len=16384,
                limit_mm_per_prompt={"image": self.limit_mm_per_prompt},
                tensor_parallel_size=tp_size,
                gpu_memory_utilization=kwargs.get("gpu_utils", 0.9),
            )
            # export VLLM_WORKER_MULTIPROC_METHOD=spawn
        else:
            self.model = Gemma3ForConditionalGeneration.from_pretrained(
                model_path, device_map="cuda", attn_implementation="flash_attention_2", torch_dtype=torch.bfloat16
            ).eval()
            self.device = self.model.device

        self.processor = AutoProcessor.from_pretrained(model_path)
        self.system_prompt = kwargs.pop('system_prompt', 'You are a helpful assistant. ')
        default_kwargs = {
            'do_sample': False,
            'max_new_tokens': 4096
        }
        default_kwargs.update(kwargs)
        self.kwargs = default_kwargs

    def message2pipeline(self, message):
        ret = []
        if hasattr(self, 'system_prompt') and self.system_prompt is not None:
            ret = [
                dict(role='system', content=[dict(type='text', text=self.system_prompt)])
            ]
        content = []
        for m in message:
            if m['type'] == 'text':
                content.append(dict(type='text', text=m['value']))
            elif m['type'] == 'image':
                content.append(dict(type='image', url=m['value']))
        ret.append(dict(role='user', content=content))
        return ret

    def encode_image(self, image_path):
        mime_type, _ = guess_type(image_path)
        if mime_type is None:
            mime_type = "image/jpeg"
        image_format = mime_type.split("/")[-1].upper() if mime_type else "JPEG"
        image = Image.open(image_path)
        # Handle the alpha channel
        if image.mode == "RGBA":
            image = self._rgba_to_rgb(image)

        encoded_image = self._encode_image(image, image_format)

        return encoded_image

    def _encode_image(self, image, image_format):
        with BytesIO() as output:
            image.convert("RGB").save(output, format=image_format)
            base64_encoded_data = base64.b64encode(output.getvalue()).decode("utf-8")
        return base64_encoded_data

    @staticmethod
    def _rgba_to_rgb(image):
        background = Image.new("RGBA", image.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, image).convert("RGB")

    def message_to_promptimg_vllm(self, message, dataset=None):
        processed_message = []
        images = []
        num_images = 0
        for item in message:
            if item['type'] == 'text':
                processed_message.append({
                    "type": "text",
                    "text": item['value']
                })
            elif item['type'] == 'image':
                if num_images < self.limit_mm_per_prompt:
                    image_path = item['value']
                    encoded_image = self.encode_image(image_path)
                    image = Image.open(BytesIO(base64.b64decode(encoded_image)))
                    image.load()
                    processed_message.append({
                        "type": "image",
                        "image": "",
                    })
                    images.append(image)
                    num_images += 1
        if num_images >= self.limit_mm_per_prompt:
            logging.warning(
                f"Number of images exceeds the limit of {self.limit_mm_per_prompt}."
                f"Only the first {self.limit_mm_per_prompt} images will be used."
            )
        return processed_message, images

    def generate_inner_transformers(self, message, dataset=None):
        messages = self.message2pipeline(message)
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        ).to(self.device, dtype=torch.bfloat16)

        input_len = inputs['input_ids'].shape[-1]

        with torch.inference_mode():
            generation = self.model.generate(**inputs, **self.kwargs)
            generation = generation[0][input_len:]

        decoded = self.processor.decode(generation, skip_special_tokens=True)
        return decoded

    def generate_inner_vllm(self, message, dataset=None):
        from vllm import LLM, SamplingParams
        prompt, images = self.message_to_promptimg_vllm(message, dataset=dataset)
        messages = [
            {'role': 'user', 'content': prompt}
        ]
        prompt = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        sampling_params = SamplingParams(temperature=0.0,
                                         max_tokens=self.kwargs['max_new_tokens'])
        outputs = self.llm.generate(
            {
                "prompt": prompt,
                "multi_modal_data": {
                    "image": images
                },
            },
            sampling_params=sampling_params
        )
        for o in outputs:
            generated_text = o.outputs[0].text
        return generated_text

    def generate_inner(self, message, dataset=None):
        if self.use_vllm:
            return self.generate_inner_vllm(message, dataset=dataset)
        else:
            return self.generate_inner_transformers(message, dataset=dataset)
