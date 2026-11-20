import sys
import os
import csv
import logging
from collections import defaultdict
from PIL import Image

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM
import warnings

try:
    import bitsandbytes as bnb
except ImportError:
    bnb = None

from .base import BaseModel
from ..smp import *


# ==========================================
# 1. Quantization Helpers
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

# ==========================================
# 2. Accessors (For DeepSeek-VL2)
# ==========================================
def get_vision_tower(model):
    if hasattr(model, "vision"): return model.vision
    if hasattr(model, "vision_model"): return model.vision_model
    if hasattr(model, "model") and hasattr(model.model, "vision"): return model.model.vision
    return None

def get_projector(model):
    if hasattr(model, "projector"): return model.projector
    if hasattr(model, "aligner"): return model.aligner
    if hasattr(model, "model") and hasattr(model.model, "projector"): return model.model.projector
    return None

def get_llm(model):
    if hasattr(model, "language"): return model.language
    if hasattr(model, "language_model"): return model.language_model
    if hasattr(model, "model") and hasattr(model.model, "language"): return model.model.language
    return None

def quantize_vision_int8_cpu(model, threshold: float = 6.0, compute_dtype=torch.bfloat16):
    vt = get_vision_tower(model)
    if vt is None: return
    layers = None
    if hasattr(vt, "blocks"): layers = vt.blocks
    elif hasattr(vt, "layers"): layers = vt.layers
    elif hasattr(vt, "encoder") and hasattr(vt.encoder, "layers"): layers = vt.encoder.layers
    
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
# 3. Timer Profiler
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
        
        vt = get_vision_tower(self.model)
        if vt is not None:
            self.attach_hook(vt, "Vision_Total")
            if hasattr(vt, "patch_embed"): self.attach_hook(vt.patch_embed, "Vision_patch_embed")
            elif hasattr(vt, "embeddings"): self.attach_hook(vt.embeddings, "Vision_patch_embed")
            
            layers = None
            if hasattr(vt, "blocks"): layers = vt.blocks
            elif hasattr(vt, "layers"): layers = vt.layers
            elif hasattr(vt, "encoder") and hasattr(vt.encoder, "layers"): layers = vt.encoder.layers
            
            if layers:
                for i, blk in enumerate(layers):
                    self.attach_hook(blk, f"Vision_layer_{i:02d}")
        
        proj = get_projector(self.model)
        if proj: self.attach_hook(proj, "Projector_Total")
            
        llm = get_llm(self.model)
        if llm: self.attach_hook(llm, "LLM")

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


# ==========================================
# 4. Main DeepSeek-VL2 Class
# ==========================================
class DeepSeekVL2(BaseModel):

    INSTALL_REQ = True
    INTERLEAVE = True

    def check_install(self):
        try:
            import deepseek_vl2
        except Exception as e:
            logging.critical(
                'Please first install deepseek_vl2 from source codes in: https://github.com/deepseek-ai/DeepSeek-VL2')
            raise e

    def __init__(self, model_path='deepseek-ai/deepseek-vl2-tiny', **kwargs):
        self.check_install()
        assert model_path is not None
        self.model_path = model_path
        self.kwargs = kwargs
        self.quant_mode = kwargs.get('quant_mode', None)

        from deepseek_vl2.models import DeepseekVLV2Processor, DeepseekVLV2ForCausalLM
        self.vl_chat_processor = DeepseekVLV2Processor.from_pretrained(model_path)
        self.tokenizer = self.vl_chat_processor.tokenizer

        # 하드웨어에 따른 dtype 선택
        if torch.cuda.is_bf16_supported():
            self.compute_dtype = torch.bfloat16
        else:
            self.compute_dtype = torch.float16
            logging.warning("기기에서 bfloat16을 지원하지 않아 float16으로 폴백합니다.")

        # 양자화가 설정되어 있으면 메모리 아끼기 위해 우선 CPU에 로드
        device_map = {'': 'cpu'} if self.quant_mode else 'auto'

        logging.info(f"Loading DeepSeek-VL2 model: {model_path} (quant_mode={self.quant_mode}, dtype={self.compute_dtype})")
        model: DeepseekVLV2ForCausalLM = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=self.compute_dtype,
            device_map=device_map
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

        torch.cuda.empty_cache()
        default_kwargs = dict(max_new_tokens=2048, do_sample=False, use_cache=True)
        default_kwargs.update(kwargs)
        # remove quant_mode from kwargs so it doesn't break generation
        default_kwargs.pop('quant_mode', None)
        self.kwargs = default_kwargs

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
                
        os.makedirs('profiling_results', exist_ok=True)
        mode_str = self.quant_mode if self.quant_mode else "base"
        csv_filename = f'profiling_results/profiling_deepseek_vl2_{dataset or "unknown"}_{mode_str}.csv'
        
        file_exists = os.path.isfile(csv_filename)
        fieldnames = list(flat_data.keys())
        
        with open(csv_filename, mode='a', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow(flat_data)

    def generate_inner(self, message, dataset=None):
        content, images = "", []
        for msg in message:
            if msg['type'] == 'text':
                content += msg['value']
            elif msg['type'] == 'image':
                img_path = msg['value'].replace('file://', '')
                # 가로, 세로 해상도 계산을 위한 image.size 속성 참조
                # images 리스트 안에는 문자열이 아닌 PIL.Image 객체가 들어가야 함
                images.append(Image.open(img_path).convert("RGB"))
                content += "<image>\n"

        conversation = [
            {
                "role": "<|User|>",
                "content": content,
                "images": images,
            },
            {"role": "<|Assistant|>", "content": ""},
        ]

        prepare_inputs = self.vl_chat_processor(
            conversations=conversation,
            images=images,
            force_batchify=True,
            system_prompt=""
        ).to(self.model.device)

        # BatchCollateOutput 객체 반환하기에, .items() 활용 불가능
        if hasattr(prepare_inputs, "images") and prepare_inputs.images is not None:
            if prepare_inputs.images.is_floating_point():
                prepare_inputs.images = prepare_inputs.images.to(self.model.dtype)

        # ⏱️ 타이머 시작 및 VRAM 추적
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        timer = SubmoduleTimer(self.model)
        timer.start()

        with torch.inference_mode():
            inputs_embeds = self.model.prepare_inputs_embeds(**prepare_inputs)

            # DeepSeek-VL2 특유의 사전 채우기(prefilling) 최적화
            inputs_embeds, past_key_values = self.model.incremental_prefilling(
                input_ids=prepare_inputs.input_ids,
                images=prepare_inputs.images,
                images_seq_mask=prepare_inputs.images_seq_mask,
                images_spatial_crop=prepare_inputs.images_spatial_crop,
                attention_mask=prepare_inputs.attention_mask,
                chunk_size=512
            )

            # 토큰 생성
            outputs = self.model.generate(
                inputs_embeds=inputs_embeds,
                input_ids=prepare_inputs.input_ids,
                images=prepare_inputs.images,
                images_seq_mask=prepare_inputs.images_seq_mask,
                images_spatial_crop=prepare_inputs.images_spatial_crop,
                attention_mask=prepare_inputs.attention_mask,
                past_key_values=past_key_values,
                pad_token_id=self.tokenizer.eos_token_id,
                bos_token_id=self.tokenizer.bos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                **self.kwargs
            )
            
        # ⏱️ 타이머 종료 및 기록
        timing_summary = timer.stop_and_summary()
        peak_mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        
        # 로깅을 위한 프롬프트 텍스트 정제
        prompt_text = content.replace('<image>\n', '').replace('\n', ' ')
        self._save_profiling_results(prompt_text, dataset, timing_summary, peak_mem_gb)

        answer = self.tokenizer.decode(
            outputs[0][len(prepare_inputs.input_ids[0]):].cpu().tolist(),
            skip_special_tokens=True
        )
        answer = answer.replace("<|User|>", "").replace("<|Assistant|>", "")
        return answer