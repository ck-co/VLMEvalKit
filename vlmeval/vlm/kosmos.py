import os
import csv
import logging
import time
import shutil
import threading
import subprocess
import re
from collections import defaultdict
import string
import pandas as pd
from PIL import Image
import warnings

import torch
import torch.nn as nn

try:
    import bitsandbytes as bnb
except ImportError:
    bnb = None

from .base import BaseModel
from ..smp import *
from ..dataset import DATASET_TYPE

# =============================================================================
# 1. Quantization Helpers (From kosmos-2.5_quant.py)
# =============================================================================
def require_bnb():
    if bnb is None:
        raise ImportError("bitsandbytes is not installed. Install it to use quantization modes.")

def linear_to_bnb8bit_cpu(linear: nn.Linear, threshold: float = 6.0) -> "bnb.nn.Linear8bitLt":
    new = bnb.nn.Linear8bitLt(
        linear.in_features, linear.out_features, bias=(linear.bias is not None),
        has_fp16_weights=False, threshold=threshold, device="cpu",
    )
    with torch.no_grad():
        new.weight.data.copy_(linear.weight.detach().to("cpu", torch.float16).contiguous())
        if linear.bias is not None:
            new.bias.data.copy_(linear.bias.detach().to("cpu", torch.float16).contiguous())
    new.requires_grad_(False)
    return new

def replace_linear_with_bnb8bit_inplace(root: nn.Module, threshold: float = 6.0):
    for name, child in list(root.named_children()):
        if isinstance(child, nn.Linear):
            setattr(root, name, linear_to_bnb8bit_cpu(child, threshold=threshold))
        else:
            replace_linear_with_bnb8bit_inplace(child, threshold=threshold)

def linear_to_bnb4bit_cpu(linear: nn.Linear, quant_type="nf4", compute_dtype=torch.bfloat16) -> "bnb.nn.Linear4bit":
    new = bnb.nn.Linear4bit(
        linear.in_features, linear.out_features, bias=(linear.bias is not None),
        compute_dtype=compute_dtype, quant_type=quant_type, compress_statistics=True, device="cpu",
    )
    with torch.no_grad():
        new.weight.data.copy_(linear.weight.detach().to("cpu", torch.float16).contiguous())
        if linear.bias is not None:
            new.bias.data.copy_(linear.bias.detach().to("cpu", torch.float16).contiguous())
    new.requires_grad_(False)
    return new

def replace_linear_with_bnb4bit_inplace(root: nn.Module, quant_type="nf4", compute_dtype=torch.bfloat16):
    for name, child in list(root.named_children()):
        if isinstance(child, nn.Linear):
            setattr(root, name, linear_to_bnb4bit_cpu(child, quant_type=quant_type, compute_dtype=compute_dtype))
        else:
            replace_linear_with_bnb4bit_inplace(child, quant_type=quant_type, compute_dtype=compute_dtype)

# =============================================================================
# 2. Accessors (From kosmos-2.5_quant.py)
# =============================================================================
def resolve_attr_chain(obj, chain: str):
    cur = obj
    for part in chain.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur

def resolve_any(model: nn.Module, candidates):
    for c in candidates:
        m = resolve_attr_chain(model, c)
        if m is not None:
            return m, c
    return None, None

VISION_CANDIDATES = [
    "vision_tower", "vision_model", "vision_encoder", "vision",
    "model.vision_tower", "model.vision_model", "model.vision_encoder", "model.vision",
]
PROJECTOR_CANDIDATES = [
    "image_to_text_projection", "model.image_to_text_projection",
    "multi_modal_projector", "mm_projector", "projector", "vision_projector", "merger",
]
LLM_CANDIDATES = [
    "language_model", "text_model", "lm", "model.language_model", "model.text_model", "model.lm",
    "decoder", "model.decoder", "transformer", "model.transformer",
]

def get_vision(model): return resolve_any(model, VISION_CANDIDATES)
def get_projector(model): return resolve_any(model, PROJECTOR_CANDIDATES)
def get_llm(model): return resolve_any(model, LLM_CANDIDATES)

def get_vision_layers(vision: nn.Module):
    if hasattr(vision, "encoder") and hasattr(vision.encoder, "layer"):
        layers = vision.encoder.layer
        if isinstance(layers, (nn.ModuleList, list, tuple)):
            return layers
    return None

def quantize_vision_int8(model: nn.Module, threshold: float = 6.0):
    require_bnb()
    vision, _ = get_vision(model)
    if vision is None: raise AttributeError("Vision subtree not found")
    layers = get_vision_layers(vision)
    if layers is None: raise AttributeError("Vision layers not found")
    for blk in layers: replace_linear_with_bnb8bit_inplace(blk, threshold=threshold)

def quantize_projector_int8(model: nn.Module, threshold: float = 6.0):
    require_bnb()
    proj, _ = get_projector(model)
    if proj is None: raise AttributeError("Projector subtree not found")
    replace_linear_with_bnb8bit_inplace(proj, threshold=threshold)

def quantize_llm_int4(model: nn.Module, compute_dtype: torch.dtype):
    require_bnb()
    llm, _ = get_llm(model)
    if llm is None: raise AttributeError("LLM subtree not found")
    replace_linear_with_bnb4bit_inplace(llm, compute_dtype=compute_dtype)

# =============================================================================
# 3. Timer Profiler
# =============================================================================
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
        
        vision, _ = get_vision(self.model)
        if vision is not None:
            self.attach_hook(vision, "Vision_Total")
            if hasattr(vision, "patch_embed"):
                self.attach_hook(vision.patch_embed, "Vision_patch_embed")
            elif hasattr(vision, "embeddings") and hasattr(vision.embeddings, "patch_embedding"):
                self.attach_hook(vision.embeddings.patch_embedding, "Vision_patch_embed")
            
            layers = get_vision_layers(vision)
            if layers is not None:
                for i, blk in enumerate(layers):
                    self.attach_hook(blk, f"Vision_layer_{i:02d}")
        
        proj, _ = get_projector(self.model)
        if proj is not None: self.attach_hook(proj, "Projector_Total")
            
        llm, _ = get_llm(self.model)
        if llm is not None: self.attach_hook(llm, "LLM")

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

# =============================================================================
# 4. Main Kosmos-2.5 Class (Integrated)
# =============================================================================
class Kosmos2(BaseModel):
    INSTALL_REQ = True
    INTERLEAVE = True

    def __init__(self, model_path='microsoft/kosmos-2.5-chat', **kwargs):
        try:
            from transformers import AutoProcessor, Kosmos2_5ForConditionalGeneration
        except Exception as e:
            logging.critical("Please install Transformers version 4.45.1.")
            raise e

        self.model_path = model_path
        self.quant_mode = kwargs.get('quant_mode', None)

        if torch.cuda.is_bf16_supported():
            self.compute_dtype = torch.bfloat16
        else:
            self.compute_dtype = torch.float16

        device_map = {'': 'cpu'} if self.quant_mode else 'auto'

        logging.info(f"Loading Kosmos-2.5 model: {model_path} (quant_mode={self.quant_mode}, dtype={self.compute_dtype})")
        
        model = Kosmos2_5ForConditionalGeneration.from_pretrained(
            model_path, 
            torch_dtype=self.compute_dtype,
            device_map=device_map,
            attn_implementation="eager"
        ).eval()

        self.processor = AutoProcessor.from_pretrained(model_path, use_fast=False)

        # CPU 상태에서 양자화 (In-place) 적용
        if self.quant_mode:
            logging.info(f"Applying Custom Quantization: {self.quant_mode}")
            if self.quant_mode == 'llm_int4':
                quantize_llm_int4(model, self.compute_dtype)
            elif self.quant_mode == 'proj_int8':
                quantize_projector_int8(model, threshold=6.0)
            elif self.quant_mode == 'proj_int8_llm_int4':
                quantize_projector_int8(model, threshold=6.0)
                quantize_llm_int4(model, self.compute_dtype)
            elif self.quant_mode == 'vision_int8':
                quantize_vision_int8(model, threshold=6.0)
            elif self.quant_mode == 'vision_int8_llm_int4':
                quantize_vision_int8(model, threshold=6.0)
                quantize_llm_int4(model, self.compute_dtype)
            
            self.model = model.cuda()
        else:
            self.model = model.cuda()

        default_kwargs = dict(
            max_new_tokens=1024,
            use_cache=True
        )
        default_kwargs.update(kwargs)
        default_kwargs.pop('quant_mode', None)
        self.kwargs = default_kwargs
        torch.cuda.empty_cache()

    def _save_profiling_results(self, prompt, dataset, timing_summary, peak_mem_gb, total_latency_ms, avg_power_w, peak_power_w, energy_j):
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
        csv_filename = f'profiling_results/profiling_kosmos2.5_{dataset or "unknown"}_{mode_str}.csv'
        
        file_exists = os.path.isfile(csv_filename)
        fieldnames = list(flat_data.keys())
        
        with open(csv_filename, mode='a', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow(flat_data)

    def use_custom_prompt(self, dataset):
        assert dataset is not None
        if listinstr(['MMMU'], dataset):
            return False
        if DATASET_TYPE(dataset) == 'MCQ' or dataset == 'MMVet':
            return True
        return False

    def build_prompt(self, line, dataset=None):
        assert dataset is None or isinstance(dataset, str)
        assert self.use_custom_prompt(dataset)
        tgt_path = self.dump_image(line, dataset)
        question = line['question']
        if dataset == 'MMVet':
            prompt = question + '\nAnswer the question directly. '
        elif DATASET_TYPE(dataset) == 'MCQ':
            options = {
                cand: line[cand] for cand in string.ascii_uppercase if cand in line and not pd.isna(line[cand])
            }
            options_prompt = ''
            for key, item in options.items():
                options_prompt += f'{key}. {item}\n'

            hint = line['hint'] if ('hint' in line and not pd.isna(line['hint'])) else None
            prompt = f'Hint: {hint}\n' if hint is not None else ''
            prompt += f'{question}\n'
            prompt += (
                f'{options_prompt}\nAnswer with the option’s letter from the given choices directly. '
                if len(options) else 'Answer the question directly. '
            )
        else:
            raise NotImplementedError

        message = [dict(type='text', value=prompt)]
        message.extend([dict(type='image', value=s) for s in tgt_path])
        return message

    def generate_inner(self, message, dataset=None):
        text, image = "", None
        for msg in message:
            if msg['type'] == 'text':
                text += msg['value']
            elif msg['type'] == 'image' and image is None:
                img_path = msg['value'].replace('file://', '')
                image = Image.open(img_path).convert('RGB')
                
        # 🚀 kosmos-2.5_quant.py의 프롬프트 구조 완벽히 차용
        template = (
            "<md>A chat between a curious user and an artificial intelligence assistant. "
            "The assistant gives helpful, detailed, and polite answers to the user's questions. "
            "USER: {} ASSISTANT:"
        )
        prompt = template.format(text.strip())
        
        inputs = self.processor(text=prompt, images=image, return_tensors="pt")
        
        # 🚀 kosmos-2.5_quant.py의 입력 전처리 로직 완벽히 차용
        if "height" in inputs: inputs.pop("height")
        if "width" in inputs: inputs.pop("width")
        
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                inputs[k] = v.to(self.model.device)
                if v.is_floating_point():
                    inputs[k] = inputs[k].to(self.model.dtype)

        if "flattened_patches" in inputs and isinstance(inputs["flattened_patches"], torch.Tensor):
            inputs["flattened_patches"] = inputs["flattened_patches"].to(self.model.dtype)

        # 토큰 길이 기록 (슬라이싱 용도)
        input_len = inputs["input_ids"].shape[-1] if "input_ids" in inputs else 0

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        device_index = self.model.device.index if self.model.device.index is not None else torch.cuda.current_device()
        power_monitor = GPUPowerMonitor(device_index)
        timer = SubmoduleTimer(self.model)
        timer.start()
        power_monitor.start()
        total_start = time.perf_counter()

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs, **self.kwargs
            )

        torch.cuda.synchronize()
        total_latency_ms = (time.perf_counter() - total_start) * 1000.0
        power_monitor.stop()
        timing_summary = timer.stop_and_summary()
        peak_mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        self._save_profiling_results(
            text, dataset, timing_summary, peak_mem_gb, total_latency_ms,
            power_monitor.average_power(), power_monitor.peak_power(), power_monitor.energy_j()
        )

        # 🚀 kosmos-2.5_quant.py의 디코딩 로직 완벽히 차용 (문자열 파싱 없이 깔끔한 토큰 슬라이싱)
        if "input_ids" in inputs and isinstance(inputs["input_ids"], torch.Tensor):
            gen_ids = generated_ids[0, input_len:]
            decoded = self.processor.decode(gen_ids, skip_special_tokens=True).strip()
        else:
            decoded = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

        return decoded
