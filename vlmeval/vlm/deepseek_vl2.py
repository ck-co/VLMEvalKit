import sys
import os
import csv
import logging
import time
import shutil
import threading
import subprocess
import re
from collections import defaultdict
from PIL import Image

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM
import warnings
import gc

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

def linear_to_bnb4bit_cpu(linear: nn.Linear, quant_type="nf4", compute_dtype=torch.float16) -> bnb.nn.Linear4bit:
    new = bnb.nn.Linear4bit(
        linear.in_features, linear.out_features, bias=(linear.bias is not None),
        compute_dtype=compute_dtype, quant_type=quant_type, compress_statistics=True, device="cpu"
    )
    with torch.no_grad():
        new.weight.data.copy_(linear.weight.detach().to("cpu", torch.float16).contiguous())
        if linear.bias is not None:
            new.bias.data.copy_(linear.bias.detach().to("cpu", torch.float16).contiguous())
    new.requires_grad_(False)
    return new

def replace_linear_with_bnb4bit_inplace(root: nn.Module, quant_type="nf4", compute_dtype=torch.float16):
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

def get_llm_timer_target(model):
    llm = get_llm(model)
    if llm is None:
        return None
    # DeepSeek-VL2 calls `self.language.forward(...)` directly, which bypasses
    # forward hooks on the outer CausalLM module. Hook the inner decoder module
    # instead so LLM TTFT/TPOT events are actually recorded.
    if hasattr(llm, "model"):
        return llm.model
    return llm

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

def quantize_llm_int4_cpu(model, compute_dtype=torch.float16):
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
            
        llm = get_llm_timer_target(self.model)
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


class GPUPowerMonitor:
    def __init__(self, device_index, interval_sec=0.05):
        self.device_index = device_index
        self.interval_sec = interval_sec
        self.samples = []
        self._stop_event = threading.Event()
        self._thread = None
        self._backend = None
        self._tegrastats_proc = None
        self._start_time = None
        self._stop_time = None

    def _record_sample(self, power):
        self.samples.append((time.perf_counter(), power))

    def _read_power_nvidia_smi(self):
        if shutil.which("nvidia-smi") is None or self.device_index is None:
            return None
        cmd = [
            "nvidia-smi",
            f"--id={self.device_index}",
            "--query-gpu=power.draw",
            "--format=csv,noheader,nounits",
        ]
        try:
            output = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True)
            return float(output.strip().splitlines()[0].strip())
        except Exception:
            return None

    def _parse_tegrastats_line(self, line):
        for rail in ["VDD_IN", "VDD_CPU_GPU_CV", "VDD_GPU_SOC", "VDD_SOC"]:
            match = re.search(rf"{rail}\s+(\d+)mW(?:/(\d+)mW)?", line)
            if match:
                return float(match.group(1)) / 1000.0
        return None

    def _run_tegrastats(self):
        interval_ms = max(50, int(self.interval_sec * 1000))
        try:
            self._tegrastats_proc = subprocess.Popen(
                ["tegrastats", "--interval", str(interval_ms)],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
        except Exception:
            self._tegrastats_proc = None
            return

        try:
            while not self._stop_event.is_set():
                line = self._tegrastats_proc.stdout.readline()
                if not line:
                    break
                power = self._parse_tegrastats_line(line)
                if power is not None:
                    self._record_sample(power)
        finally:
            if self._tegrastats_proc is not None and self._tegrastats_proc.poll() is None:
                self._tegrastats_proc.terminate()
                try:
                    self._tegrastats_proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    self._tegrastats_proc.kill()
            self._tegrastats_proc = None

    def _run(self):
        if self._backend == "tegrastats":
            self._run_tegrastats()
            return
        while not self._stop_event.is_set():
            power = self._read_power_nvidia_smi()
            if power is not None:
                self._record_sample(power)
            self._stop_event.wait(self.interval_sec)

    def start(self):
        self.samples = []
        self._stop_event.clear()
        self._start_time = time.perf_counter()
        self._stop_time = None
        first_power = self._read_power_nvidia_smi()
        if first_power is not None:
            self._backend = "nvidia-smi"
            self._record_sample(first_power)
        elif shutil.which("tegrastats") is not None:
            self._backend = "tegrastats"
        else:
            self._backend = None

        if self._backend is None:
            return

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_time = time.perf_counter()
        if self._thread is not None:
            self._stop_event.set()
            self._thread.join(timeout=max(1.0, self.interval_sec * 4))
            self._thread = None
        self._backend = None

    def average_power(self):
        if self._start_time is None:
            return None
        end_time = self._stop_time if self._stop_time is not None else time.perf_counter()
        duration = max(0.0, end_time - self._start_time)
        if duration == 0:
            return None
        energy = self.energy_j()
        if energy is None:
            return None
        return round(energy / duration, 3)

    def peak_power(self):
        if not self.samples:
            return None
        return round(max(power for _, power in self.samples), 3)

    def energy_j(self):
        if not self.samples or self._start_time is None:
            return None
        end_time = self._stop_time if self._stop_time is not None else time.perf_counter()
        energy = 0.0
        prev_time = self._start_time
        prev_power = self.samples[0][1]
        for sample_time, power in self.samples:
            dt = max(0.0, sample_time - prev_time)
            energy += prev_power * dt
            prev_time = sample_time
            prev_power = power
        energy += prev_power * max(0.0, end_time - prev_time)
        return round(energy, 3)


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

        self.llm_int4_compute_dtype = torch.float16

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
                quantize_llm_int4_cpu(model, self.llm_int4_compute_dtype)
            elif self.quant_mode == 'proj_int8':
                quantize_projector_int8_cpu(model, threshold=6.0, compute_dtype=self.compute_dtype)
            elif self.quant_mode == 'proj_int8_llm_int4':
                quantize_projector_int8_cpu(model, threshold=6.0, compute_dtype=self.compute_dtype)
                quantize_llm_int4_cpu(model, self.llm_int4_compute_dtype)
            elif self.quant_mode == 'vision_int8':
                quantize_vision_int8_cpu(model, threshold=6.0, compute_dtype=self.compute_dtype)
            elif self.quant_mode == 'vision_int8_llm_int4':
                quantize_vision_int8_cpu(model, threshold=6.0, compute_dtype=self.compute_dtype)
                quantize_llm_int4_cpu(model, self.llm_int4_compute_dtype)

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            self.model = model.cuda()
        else:
            self.model = model.cuda()

        torch.cuda.empty_cache()
        default_kwargs = dict(max_new_tokens=2048, do_sample=False, use_cache=True)
        default_kwargs.update(kwargs)
        # remove quant_mode from kwargs so it doesn't break generation
        default_kwargs.pop('quant_mode', None)
        self.kwargs = default_kwargs

    def _save_profiling_results(self, prompt, dataset, timing_summary, peak_mem_gb, total_latency_ms, avg_power_w, peak_power_w, energy_j):
        """CSV에 프로파일링 결과를 저장하는 헬퍼 함수"""
        energy_j = None if avg_power_w is None else round(avg_power_w * (total_latency_ms / 1000.0), 3)
        flat_data = {
            'Dataset': dataset or 'Unknown',
            'Prompt_Preview': prompt[:50] + ('...' if len(prompt) > 50 else ''),
            'Peak_VRAM_GB': round(peak_mem_gb, 3),
            'Total_Latency_ms': round(total_latency_ms, 2),
            'Avg_Power_W': avg_power_w if avg_power_w is not None else '',
            'Peak_Power_W': peak_power_w if peak_power_w is not None else '',
            'Energy_J': energy_j if energy_j is not None else '',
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
        device_index = self.model.device.index if self.model.device.index is not None else torch.cuda.current_device()
        power_monitor = GPUPowerMonitor(device_index)
        timer = SubmoduleTimer(self.model)
        timer.start()
        power_monitor.start()
        total_start = time.perf_counter()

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
        torch.cuda.synchronize()
        total_latency_ms = (time.perf_counter() - total_start) * 1000.0
        power_monitor.stop()
        timing_summary = timer.stop_and_summary()
        peak_mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        
        # 로깅을 위한 프롬프트 텍스트 정제
        prompt_text = content.replace('<image>\n', '').replace('\n', ' ')
        self._save_profiling_results(
            prompt_text, dataset, timing_summary, peak_mem_gb, total_latency_ms,
            power_monitor.average_power(), power_monitor.peak_power(), power_monitor.energy_j()
        )

        answer = self.tokenizer.decode(
            outputs[0][len(prepare_inputs.input_ids[0]):].cpu().tolist(),
            skip_special_tokens=True
        )
        answer = answer.replace("<|User|>", "").replace("<|Assistant|>", "")
        return answer
