from __future__ import annotations

import logging
import os
import warnings
import csv
import time
import shutil
import threading
import subprocess
import re
from collections import defaultdict, Counter
import json

import torch
import torch.nn as nn

try:
    import bitsandbytes as bnb
except ImportError:
    bnb = None

from ..base import BaseModel
from .prompt import Qwen3VLPromptMixin
from ...smp import get_gpu_memory, listinstr


# ==========================================
# Optional memory diagnostics (QWEN_MEM_DEBUG=1)
# Enabled only for troubleshooting. Does not modify quantization or attention.
# ==========================================
def _qwen_mem_snapshot(stage: str, **metadata):
    if os.environ.get('QWEN_MEM_DEBUG', '0').lower() not in ('1', 'true', 'yes', 'on'):
        return

    info = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'stage': stage,
        'pid': os.getpid(),
    }
    info.update(metadata)

    try:
        meminfo = {}
        with open('/proc/meminfo', 'r', encoding='utf-8') as f:
            for line in f:
                key, _, value = line.partition(':')
                if key in ('MemTotal', 'MemAvailable', 'MemFree', 'AnonPages', 'Cached', 'Slab', 'SUnreclaim', 'Shmem'):
                    meminfo[key] = int(value.strip().split()[0]) / 1024.0  # KiB -> MiB
        for key, value in meminfo.items():
            info['sys_' + key + '_MiB'] = round(value, 1)
    except Exception as exc:
        info['meminfo_error'] = str(exc)

    try:
        with open('/proc/self/status', 'r', encoding='utf-8') as f:
            for line in f:
                if line.startswith(('VmRSS:', 'VmSize:')):
                    key, value = line.split(':', 1)
                    info[key + '_MiB'] = round(int(value.strip().split()[0]) / 1024.0, 1)
    except Exception as exc:
        info['process_status_error'] = str(exc)

    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
            cuda_free, cuda_total = torch.cuda.mem_get_info()
            gb = float(1024 ** 3)
            info.update({
                'cuda_allocated_GiB': round(torch.cuda.memory_allocated() / gb, 3),
                'cuda_reserved_GiB': round(torch.cuda.memory_reserved() / gb, 3),
                'cuda_peak_allocated_GiB': round(torch.cuda.max_memory_allocated() / gb, 3),
                'cuda_driver_free_GiB': round(cuda_free / gb, 3),
                'cuda_driver_total_GiB': round(cuda_total / gb, 3),
            })
        except Exception as exc:
            info['cuda_snapshot_error'] = repr(exc)

    line = '[QWEN_MEM] ' + json.dumps(info, ensure_ascii=False, default=str)
    print(line, flush=True)
    path = os.environ.get('QWEN_MEM_DEBUG_FILE', 'profiling_results/qwen3vl_mem_debug.log')
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')
            f.flush()
            os.fsync(f.fileno())  # Better chance of preserving the last stage on sudden reboot.
    except Exception as exc:
        print(f'[QWEN_MEM] log_write_error={exc!r}', flush=True)


def _qwen_batch_shape_info(inputs):
    info = {}
    for name in ('pixel_values', 'pixel_values_videos', 'input_ids', 'image_grid_thw'):
        value = inputs.get(name) if hasattr(inputs, 'get') else None
        if value is not None and hasattr(value, 'shape'):
            info[name + '_shape'] = list(value.shape)
            if name == 'image_grid_thw':
                # Tiny tensor, safe to log actual patch grid information.
                try:
                    info['image_grid_thw'] = value.detach().cpu().tolist()[:8]
                except Exception:
                    pass
    return info


# ==========================================
# Quantization Helpers
# ==========================================
def resolve_subtree(model: nn.Module, attr: str):
    if hasattr(model, attr):
        return getattr(model, attr), attr
    if hasattr(model, "model") and hasattr(model.model, attr):
        return getattr(model.model, attr), f"model.{attr}"
    return None, None

def linear_to_bnb8bit_cpu(linear: nn.Linear, threshold: float = 6.0) -> bnb.nn.Linear8bitLt:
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

def quantize_projector_int8_cpu(model: nn.Module, threshold: float=6.0):
    visual, _ = resolve_subtree(model, "visual")
    if visual is None:
        return
    if hasattr(visual, "merger") and isinstance(visual.merger, nn.Module):
        replace_linear_with_bnb8bit_inplace(visual.merger, threshold=threshold)
    if hasattr(visual, "deepstack_merger_list"):
        dml = visual.deepstack_merger_list
        if isinstance(dml, nn.ModuleList) or isinstance(dml, nn.Module):
            if isinstance(dml, nn.ModuleList):
                for m in dml:
                    replace_linear_with_bnb8bit_inplace(m, threshold=threshold)
            else:
                replace_linear_with_bnb8bit_inplace(dml, threshold=threshold)

def quantize_vision_blocks_int8_weightonly_cpu(model: nn.Module, threshold: float = 6.0):
    visual, _ = resolve_subtree(model, "visual")
    if visual is None or not hasattr(visual, "blocks"):
        return
    blocks = visual.blocks
    for blk in blocks:
        replace_linear_with_bnb8bit_inplace(blk, threshold=threshold)


# ==========================================
# Timer Profiler (Advanced: Layer-wise & TTFT/TPOT)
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
            if not hasattr(mod, "start_events"):
                mod.start_events = []
            mod.start_events.append(start_ev)

        def post_hook(mod, inp, out):
            end_ev = torch.cuda.Event(enable_timing=True)
            end_ev.record()
            if hasattr(mod, "start_events") and len(mod.start_events) > 0:
                start_ev = mod.start_events.pop()
                
                if name == "LLM":
                    if self.llm_forward_count == 0:
                        self.events.append(("LLM_TTFT", start_ev, end_ev))
                    else:
                        self.events.append(("LLM_Decode", start_ev, end_ev))
                    self.llm_forward_count += 1
                else:
                    self.events.append((name, start_ev, end_ev))

        self.handles.append(module.register_forward_pre_hook(pre_hook))
        self.handles.append(module.register_forward_hook(post_hook))

    def start(self):
        self.events = []
        self.llm_forward_count = 0
        
        visual, _ = resolve_subtree(self.model, "visual")
        if visual is not None:
            self.attach_hook(visual, "Vision_Total")
            
            if hasattr(visual, "patch_embed"):
                self.attach_hook(visual.patch_embed, "Vision_patch_embed")
            if hasattr(visual, "blocks"):
                for i, blk in enumerate(visual.blocks):
                    self.attach_hook(blk, f"Vision_layer_{i:02d}")
            
            if hasattr(visual, "merger"):
                self.attach_hook(visual.merger, "Projector_merger")
            if hasattr(visual, "deepstack_merger_list"):
                self.attach_hook(visual.deepstack_merger_list, "Projector_deepstack")
        
        llm, _ = resolve_subtree(self.model, "language_model")
        if llm is not None:
            self.attach_hook(llm, "LLM")
        elif hasattr(self.model, "model"):
            self.attach_hook(self.model.model, "LLM")

    def stop_and_summary(self):
        for h in self.handles:
            h.remove()
        self.handles = []
        
        torch.cuda.synchronize()
        times = defaultdict(float)
        for name, start_ev, end_ev in self.events:
            times[name] += start_ev.elapsed_time(end_ev)
            
        self.events = []
        summary = {}

        if "Vision_Total" in times:
            summary["Vision_Total_ms"] = round(times.pop("Vision_Total"), 2)

        vision_layers = {}
        if "Vision_patch_embed" in times:
            vision_layers["patch_embed"] = round(times.pop("Vision_patch_embed"), 2)
        for k in sorted(list(times.keys())):
            if k.startswith("Vision_layer_"):
                layer_idx = k.split("_")[-1]
                vision_layers[f"layer_{layer_idx}"] = round(times.pop(k), 2)
        if vision_layers:
            summary["Vision_Layers_ms"] = vision_layers

        proj_time = sum(times.pop(k) for k in list(times.keys()) if k.startswith("Projector_"))
        if proj_time > 0:
            summary["Projector_Total_ms"] = round(proj_time, 2)

        if "LLM_TTFT" in times:
            summary["LLM_TTFT_ms"] = round(times.pop("LLM_TTFT"), 2)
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


VLLM_MAX_IMAGE_INPUT_NUM = 24

def is_moe_model(model_path: str) -> bool:
    path_parts = model_path.split('/')
    non_moe_patterns = ['2B','4B','8B','32B']
    for part in path_parts:
        if any(pattern in part for pattern in non_moe_patterns):
            return False
    return True

def ensure_image_url(image: str) -> str:
    prefixes = ['http://', 'https://', 'file://', 'data:image']
    if any(image.startswith(prefix) for prefix in prefixes):
        return image
    if os.path.exists(image):
        return 'file://' + image
    raise ValueError(f'Invalid image: {image}')

def ensure_video_url(video: str) -> str:
    prefixes = ['http://', 'https://', 'file://', 'data:video']
    if any(video.startswith(prefix) for prefix in prefixes):
        return video
    if os.path.exists(video):
        return 'file://' + video
    raise ValueError(f'Invalid video: {video}')


class Qwen3VLChat(Qwen3VLPromptMixin, BaseModel):
    INSTALL_REQ = False
    INTERLEAVE = True
    VIDEO_LLM = True

    def __init__(
        self,
        model_path: str,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        total_pixels: int | None = None,
        max_new_tokens: int = 32768,
        top_p: float = 0.8,
        top_k: int = 20,
        temperature: float = 0.01,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 1.5,
        use_custom_prompt: bool = True,
        system_prompt: str | None = None,
        post_process: bool = False,
        verbose: bool = False,
        use_audio_in_video: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(use_custom_prompt=use_custom_prompt)
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.total_pixels = total_pixels
        self.max_new_tokens = max_new_tokens
        self.top_k = top_k
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.presence_penalty = presence_penalty
        self.temperature = temperature
        if self.total_pixels and self.total_pixels > 24576 * 32 * 32:
            print('The total number of video tokens might too large, resulting in an overly long input sequence.')
        self.generate_kwargs = dict(
            max_new_tokens=self.max_new_tokens,
            #top_p=top_p,
            #top_k=top_k,
            #temperature=temperature,
            #repetition_penalty=repetition_penalty,
            do_sample=False
        )
        self.system_prompt = system_prompt
        self.verbose = verbose
        self.post_process = post_process
        self.fps = kwargs.pop('fps', 2)
        self.nframe = kwargs.pop('nframe', 128)
        self.FRAME_FACTOR = 2
        self.use_audio_in_video = use_audio_in_video

        assert model_path is not None
        self.model_path = model_path
        from transformers import AutoProcessor, AutoModelForImageTextToText
        
        if listinstr(['omni'], model_path.lower()):
            try:
                from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
            except Exception as err:
                logging.critical("pip install git+https://github.com/huggingface/transformers")
                raise err
            self.processor = Qwen3OmniMoeProcessor.from_pretrained(model_path)
        else:
            self.processor = AutoProcessor.from_pretrained(model_path)

        _qwen_mem_snapshot('AFTER_PROCESSOR_LOAD', model_path=str(model_path), quant_mode=kwargs.get('quant_mode'))

        #gpu_mems = get_gpu_memory()
        #max_gpu_mem = max(gpu_mems) if gpu_mems != [] else -1
        #assert max_gpu_mem > 0

        free, total = torch.cuda.mem_get_info(0)
        max_gpu_mem = int(total / (1024 ** 3))
        assert max_gpu_mem > 0

        self.use_vllm = kwargs.get('use_vllm', False)
        self.use_lmdeploy = kwargs.get('use_lmdeploy', False)
        self.quant_mode = kwargs.get('quant_mode', None)
        self.awq_debug = kwargs.get('awq_debug', False)
        
        self.limit_mm_per_prompt = VLLM_MAX_IMAGE_INPUT_NUM
        os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
        assert self.use_vllm + self.use_lmdeploy <= 1, "You can only set one flag `use_vllm` to True"
        
        if self.use_vllm:
            if listinstr(['omni'], self.model_path.lower()):
                os.environ['VLLM_USE_V1'] = '0'
            from vllm import LLM
            gpu_count = torch.cuda.device_count()
            tp_size = gpu_count if gpu_count > 0 else 1
            logging.info(
                f'Using vLLM for {self.model_path} inference with {tp_size} GPUs (available: {gpu_count})'
            )
            enable_expert_parallel = is_moe_model(self.model_path)
            if listinstr(['omni'], self.model_path.lower()):
                limit_mm = {"image": 3, "video": 3, "audio": 3}
            else:
                limit_mm = {"image": self.limit_mm_per_prompt}
            self.llm = LLM(
                model=self.model_path,
                max_num_seqs=8,
                limit_mm_per_prompt=limit_mm,
                tensor_parallel_size=tp_size,
                enable_expert_parallel=enable_expert_parallel,
                seed=0,
                gpu_memory_utilization=kwargs.get("gpu_utils", 0.9),
                trust_remote_code=True,
            )
        else:
            if self.quant_mode:
                device_map = {'': 'cpu'}
                torch_dtype = torch.float16
            else:
                device_map = 'auto'
                torch_dtype = 'auto'

            _qwen_mem_snapshot('BEFORE_MODEL_LOAD', quant_mode=self.quant_mode)
            if listinstr(['omni'], model_path.lower()):
                self.model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
                    model_path, dtype=torch_dtype, device_map=device_map, attn_implementation='flash_attention_2'
                )
            else:
                self.model = AutoModelForImageTextToText.from_pretrained(
                    model_path, torch_dtype=torch_dtype, device_map=device_map, attn_implementation='sdpa'
                )
            
            if self.quant_mode:
                if bnb is None:
                    raise ImportError("bitsandbytes is not installed.")
                logging.info(f"Applying Custom Quantization: {self.quant_mode}")
                if self.quant_mode == 'llm_int4':
                    llm, _ = resolve_subtree(self.model, "language_model")
                    replace_linear_with_bnb4bit_inplace(llm)
                elif self.quant_mode == 'proj_int8':
                    quantize_projector_int8_cpu(self.model)
                elif self.quant_mode == 'proj_int8_llm_int4':
                    quantize_projector_int8_cpu(self.model)
                    llm, _ = resolve_subtree(self.model, "language_model")
                    replace_linear_with_bnb4bit_inplace(llm)
                elif self.quant_mode == 'vision_int8':
                    quantize_vision_blocks_int8_weightonly_cpu(self.model)
                elif self.quant_mode == 'vision_int8_llm_int4':
                    quantize_vision_blocks_int8_weightonly_cpu(self.model)
                    llm, _ = resolve_subtree(self.model, "language_model")
                    replace_linear_with_bnb4bit_inplace(llm)
                
                self.model = self.model.to('cuda')
            self.model.eval()
            _qwen_mem_snapshot('AFTER_MODEL_LOAD', quant_mode=self.quant_mode)

            # ==========================================
            # AWQ / compressed-tensors sanity check
            # Run once after model loading, not per sample.
            # ==========================================
            self.model_load_allocated_gb = None
            self.model_load_reserved_gb = None
            self.model_quantization_method = ""
            self.model_quantization_status = ""
            self.model_quantized_module_summary = ""

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                self.model_load_allocated_gb = round(torch.cuda.memory_allocated() / (1024 ** 3), 3)
                self.model_load_reserved_gb = round(torch.cuda.memory_reserved() / (1024 ** 3), 3)

            qcfg = getattr(self.model.config, "quantization_config", None)
            if qcfg is not None:
                # qcfg may be dict-like or an object depending on transformers version.
                if isinstance(qcfg, dict):
                    self.model_quantization_method = str(qcfg.get("quant_method", ""))
                    self.model_quantization_status = str(qcfg.get("quantization_status", ""))
                else:
                    self.model_quantization_method = str(getattr(qcfg, "quant_method", ""))
                    self.model_quantization_status = str(getattr(qcfg, "quantization_status", ""))

                class_counts = Counter(type(m).__name__ for _, m in self.model.named_modules())
                top_classes = class_counts.most_common(50)
                self.model_quantized_module_summary = "; ".join(
                    f"{name}:{count}" for name, count in top_classes
                )

                if self.awq_debug:
                    logging.info("Detected quantization_config: %s", qcfg)
                    logging.info("Model load allocated GB: %s", self.model_load_allocated_gb)
                    logging.info("Model load reserved GB: %s", self.model_load_reserved_gb)
                    logging.info("Top module classes: %s", top_classes)

                    os.makedirs("profiling_results", exist_ok=True)
                    debug_path = os.path.join(
                        "profiling_results",
                        f"qwen_awq_debug_{os.path.basename(str(self.model_path).rstrip('/'))}.json",
                    )
                    with open(debug_path, "w", encoding="utf-8") as f:
                        json.dump(
                            {
                                "model_path": self.model_path,
                                "quantization_config": qcfg if isinstance(qcfg, dict) else str(qcfg),
                                "model_load_allocated_gb": self.model_load_allocated_gb,
                                "model_load_reserved_gb": self.model_load_reserved_gb,
                                "top_module_classes": top_classes,
                            },
                            f,
                            ensure_ascii=False,
                            indent=2,
                        )

        torch.cuda.empty_cache()

    def _prepare_content(self, inputs: list[dict[str, str]], dataset: str | None = None) -> list[dict[str, str]]:
        content = []
        for s in inputs:
            if s['type'] == 'image':
                item = {'type': 'image', 'image': ensure_image_url(s['value'])}
                if dataset == 'OCRBench':
                    item['min_pixels'] = 10 * 10 * 32 * 32
                    if self.max_pixels is not None:
                        item['max_pixels'] = self.max_pixels
                else:
                    if self.min_pixels is not None:
                        item['min_pixels'] = self.min_pixels
                    if self.max_pixels is not None:
                        item['max_pixels'] = self.max_pixels
                if self.total_pixels is not None:
                    item['total_pixels'] = self.total_pixels
                for key in ['min_pixels', 'max_pixels', 'total_pixels', 'resized_height', 'resized_width']:
                    if key in s and s[key] is not None:
                        item[key] = s[key]
            elif s['type'] == 'video':
                value = s['value']
                if isinstance(value, list):
                    item = {'type': 'video', 'video': [ensure_image_url(v) for v in value]}
                else:
                    item = {'type': 'video', 'video': ensure_video_url(value)}
                for key in ['resized_height', 'resized_width', 'fps', 'nframes', 'sample_fps']:
                    if key in s and s[key] is not None:
                        item[key] = s[key]
                if not isinstance(value, list):
                    if self.fps is not None and 'fps' not in item:
                        item['fps'] = self.fps
            elif s['type'] == 'text':
                item = {'type': 'text', 'text': s['value']}
            content.append(item)
        return content

    def generate_inner_transformers(self, message, dataset=None):
        self._qwen_mem_sample_num = getattr(self, '_qwen_mem_sample_num', 0) + 1
        sample_no = self._qwen_mem_sample_num
        image_paths = [str(s.get('value', ''))[:180] for s in message if s.get('type') == 'image']
        _qwen_mem_snapshot('SAMPLE_BEGIN', sample_no=sample_no, dataset=dataset,
                           images=image_paths[:3], max_pixels=self.max_pixels)
        is_omni = listinstr(['omni'], self.model_path.lower())
        if is_omni:
            from qwen_omni_utils import process_mm_info
        else:
            from qwen_vl_utils import process_vision_info

        messages = []
        if self.system_prompt is not None:
            messages.append({'role': 'system', 'content': self.system_prompt})
        messages.append({'role': 'user', 'content': self._prepare_content(message, dataset=dataset)})
        
        if self.verbose:
            print(f'\033[31m{messages}\033[0m')

        if is_omni:
            text = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            audios, images, videos = process_mm_info(messages, use_audio_in_video=self.use_audio_in_video)
            inputs = self.processor(
                text=text, audio=audios, images=images, videos=videos,
                return_tensors='pt', padding=True, use_audio_in_video=self.use_audio_in_video,
            )
        else:
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            images, videos, video_kwargs = process_vision_info(
                messages, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True,
            )
            _qwen_mem_snapshot('AFTER_VISION_DECODE', sample_no=sample_no)
            video_metadatas = None
            if videos is not None:
                videos, video_metadatas = zip(*videos)
                videos, video_metadatas = list(videos), list(video_metadatas)

            inputs = self.processor(
                text=text, images=images, videos=videos, video_metadata=video_metadatas,
                do_resize=False, return_tensors='pt', **(video_kwargs or {}),
            )
        _qwen_mem_snapshot('AFTER_CPU_PROCESSOR', sample_no=sample_no,
                           **_qwen_batch_shape_info(inputs))
        try:
            inputs = inputs.to(self.model.device)
            if hasattr(self.model, 'dtype'):
                inputs = inputs.to(self.model.dtype)
        except Exception:
            inputs = inputs.to('cuda')
        _qwen_mem_snapshot('AFTER_GPU_TRANSFER', sample_no=sample_no,
                           **_qwen_batch_shape_info(inputs))

        # ==================================
        # 타이머 시작
        # ==================================
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats() # 이전까지의 메모리 peak 기록 초기화
        device_index = self.model.device.index if self.model.device.index is not None else torch.cuda.current_device()
        power_monitor = GPUPowerMonitor(device_index)

        timer = SubmoduleTimer(self.model)
        timer.start()
        power_monitor.start()
        total_start = time.perf_counter()
        _qwen_mem_snapshot('BEFORE_GENERATE', sample_no=sample_no)

        if is_omni:
            try:
                text_ids, _ = self.model.generate(
                    **inputs, return_audio=False, thinker_return_dict_in_generate=True, use_audio_in_video=self.use_audio_in_video,
                )
            except TypeError:
                text_ids, _ = self.model.generate(
                    **inputs, return_audio=False, use_audio_in_video=self.use_audio_in_video,
                )
            _qwen_mem_snapshot('AFTER_GENERATE', sample_no=sample_no)
            response = self.processor.batch_decode(
                text_ids.sequences[:, inputs["input_ids"].shape[1]:],
                skip_special_tokens=True, clean_up_tokenization_spaces=False,
            )[0]
        else:
            print(self.generate_kwargs)
            print(self.model.generation_config.do_sample)

            try:
                generated_ids = self.model.generate(
                    **inputs,
                    **self.generate_kwargs,
                )
            except Exception as exc:
                _qwen_mem_snapshot('GENERATE_EXCEPTION', sample_no=sample_no, error=repr(exc))
                raise
            _qwen_mem_snapshot('AFTER_GENERATE', sample_no=sample_no)
            generated_ids = [
                output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
            ]
            out = self.processor.tokenizer.batch_decode(
                generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            response = out[0]
            
        # ==================================
        # 타이머 종료 및 엑셀 호환 CSV 저장
        # ==================================
        torch.cuda.synchronize()
        total_latency_ms = (time.perf_counter() - total_start) * 1000.0
        power_monitor.stop()
        timing_summary = timer.stop_and_summary()

        peak_mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        
        # 어떤 질문(Prompt)이었는지 구분을 위해 텍스트 추출 (최대 50자)
        text_prompt = ""
        for s in message:
            if s['type'] == 'text':
                text_prompt = s['value'].replace('\n', ' ')
                break
        
        # 엑셀의 가로 열(Column)로 들어가도록 Flatten 처리
        avg_power_w = power_monitor.average_power()
        peak_power_w = power_monitor.peak_power()
        energy_j = power_monitor.energy_j()
        flat_data = {
            'Dataset': dataset or 'Unknown',
            'Prompt_Preview': text_prompt[:50] + ('...' if len(text_prompt) > 50 else ''),
            'Peak_VRAM_GB': round(peak_mem_gb, 3),
            'Model_Load_Allocated_GB': self.model_load_allocated_gb if self.model_load_allocated_gb is not None else '',
            'Model_Load_Reserved_GB': self.model_load_reserved_gb if self.model_load_reserved_gb is not None else '',
            'Quant_Method': self.model_quantization_method,
            'Quant_Status': self.model_quantization_status,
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
                
        # profiling_results 폴더에 파일 저장
        os.makedirs(f'profiling_results/{self.model_path.split("/")[-1]}', exist_ok=True)
        csv_filename = f'profiling_results/{self.model_path.split("/")[-1]}/profiling_{dataset or "unknown"}_{self.quant_mode}.csv'
        
        file_exists = os.path.isfile(csv_filename)
        fieldnames = list(flat_data.keys())
        
        # 엑셀에서 한글이나 특수문자가 깨지지 않도록 utf-8-sig 인코딩 사용
        with open(csv_filename, mode='a', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()  # 파일이 처음 생성될 때만 첫 줄(헤더) 추가
            writer.writerow(flat_data)


        if self.post_process:
            resp = response.split('\\boxed{')[-1]
            lt = len(resp)
            counter, end = 1, None
            for i in range(lt):
                if resp[i] == '{': counter += 1
                elif resp[i] == '}': counter -= 1
                if counter == 0:
                    end = i
                    break
                elif i == lt - 1:
                    end = lt
                    break
            if end is not None:
                response = resp[:end]

        if self.verbose:
            print(f'\033[32m{response}\033[0m')
        _qwen_mem_snapshot('SAMPLE_END', sample_no=sample_no)
        return response

    def generate_inner_vllm(self, message, dataset=None):
        from vllm import SamplingParams
        is_omni = listinstr(['omni'], self.model_path.lower())
        if is_omni:
            from qwen_omni_utils import process_mm_info
        else:
            from qwen_vl_utils import process_vision_info

        messages = []
        if self.system_prompt is not None:
            messages.append({'role': 'system', 'content': self.system_prompt})
        messages.append({'role': 'user', 'content': self._prepare_content(message, dataset=dataset)})
        
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if is_omni:
            audios, image_inputs, video_inputs = process_mm_info(messages, use_audio_in_video=self.use_audio_in_video)
        else:
            image_inputs, video_inputs, video_kwargs = process_vision_info(
                messages, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True,
            )

        sampling_params = SamplingParams(
            temperature=self.temperature, max_tokens=self.max_new_tokens,
            top_p=self.top_p, top_k=self.top_k,
            repetition_penalty=self.repetition_penalty, presence_penalty=self.presence_penalty,
            stop_token_ids=None
        )
        mm_data = {}
        if image_inputs is not None: mm_data['image'] = image_inputs
        if video_inputs is not None: mm_data['video'] = video_inputs

        req = {'prompt': text}
        if mm_data: req['multi_modal_data'] = mm_data
        if is_omni: req['mm_processor_kwargs'] = {"use_audio_in_video": self.use_audio_in_video}
        elif video_kwargs is not None: req['mm_processor_kwargs'] = video_kwargs

        outputs = self.llm.generate([req], sampling_params=sampling_params)
        for o in outputs:
            generated_text = o.outputs[0].text

        return generated_text

    def generate_inner(self, message, dataset=None):
        if self.use_vllm:
            return self.generate_inner_vllm(message, dataset=dataset)
        else:
            return self.generate_inner_transformers(message, dataset=dataset)
