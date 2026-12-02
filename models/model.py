# Standalone A4 inference release; extracted from the verified implementation.

import torch, weakref
from torch import nn
from peft import LoraConfig, inject_adapter_in_model
from gear.lighting import CHANNELS, pack_recipe
from models.adapter import ConditionAdapter, TemporalInjector, MultiLayerConditionInjector
from models.wan.runtime import WanRuntime

class RelightModel(nn.Module):
    def __init__(self, cfg, device):
        super().__init__()
        self.pipe = WanRuntime(cfg['model_root'],True)
        self.pipe_VAE_T5_CLIP = WanRuntime(cfg['model_root'],False)
        denoiser = self.pipe.dit
        inject_adapter_in_model(LoraConfig(r=128,lora_alpha=128,init_lora_weights=True,
            target_modules=['q','k','v','o','ffn.0','ffn.2']),denoiser)
        for p in denoiser.parameters():
            if p.requires_grad: p.data = p.data.float()
        self.remove_condition_adapter = ConditionAdapter()
        self.condition_injector = TemporalInjector(1536,3,.05)
        self.condition_injector._temporal_owner = weakref.ref(self.remove_condition_adapter)
        self.photo_injector = MultiLayerConditionInjector(1536,4,.05)
        for stage, i in enumerate((0,10,20)):
            denoiser.blocks[i].register_forward_pre_hook(self._make_condition_hook(stage))
        for stage, i in enumerate((5,10,15,20)):
            denoiser.blocks[i].register_forward_pre_hook(self._make_photo_hook(stage))
        denoiser.blocks[5].register_forward_pre_hook(self._make_clean_reference_hook())
        self._prompt_emb_cache = {}
        self.to(device)
        self.eval()

    @property
    def device(self): return next(self.pipe.parameters()).device

    def prepare_source_endpoint(self, clean, noise_strength=0.):
        if noise_strength != 0: raise ValueError('This release uses the deterministic clean endpoint')
        strength = clean.new_zeros(clean.shape[0])
        self.remove_condition_adapter.set_clean_reference(clean,strength)
        return clean

    def _encode_prompt_cached(self, captions):
        encoder = self.pipe_VAE_T5_CLIP.text_encoder
        for caption in dict.fromkeys(captions):
            if caption not in self._prompt_emb_cache:
                encoder.to(self.device)
                self.pipe_VAE_T5_CLIP.device = self.device
                self._prompt_emb_cache[caption] = {k:v.detach().cpu() for k,v in self.pipe_VAE_T5_CLIP.encode_prompt([caption]).items()}
                encoder.to('cpu')
        return {k:torch.cat([self._prompt_emb_cache[c][k] for c in captions]).to(self.device)
                for k in self._prompt_emb_cache[captions[0]]}

    def clear_runtime(self):
        adapter = self.remove_condition_adapter
        for k in list(vars(adapter)):
            if k.startswith('last_') or k.startswith('_pending_'):
                setattr(adapter,k,None)
        adapter.temporal_light.track = None

    def _make_condition_hook(self, stage: int):
        def inject(_module, inputs):
            spatial = self.remove_condition_adapter.last_spatial_residual
            if spatial is None:
                raise RuntimeError("V9 Wan block reached before spatial fusion was prepared")
            tokens = inputs[0]
            expected_tokens = spatial.shape[2] * spatial.shape[3] * spatial.shape[4]
            if tokens.shape[1] != expected_tokens:
                raise RuntimeError(
                    f"V9 spatial token mismatch: Wan={tokens.shape[1]}, control={expected_tokens}"
                )
            return (self.condition_injector(tokens, spatial, stage), *inputs[1:])

        return inject

    def _make_photo_hook(self, stage: int):
        def inject(_module, inputs):
            photo = self.remove_condition_adapter.last_photo_residual
            if photo is None:
                raise RuntimeError("V9 Wan block reached before photo fusion was prepared")
            tokens = inputs[0]
            expected_tokens = photo.shape[2] * photo.shape[3] * photo.shape[4]
            if tokens.shape[1] != expected_tokens:
                raise RuntimeError(
                    f"V9 photo token mismatch: Wan={tokens.shape[1]}, control={expected_tokens}"
                )
            return (self.photo_injector(tokens, photo, stage), *inputs[1:])

        return inject

    def _make_clean_reference_hook(self):
        def inject(_module, inputs):
            residual = self.remove_condition_adapter.last_clean_mid_residual
            if residual is None:
                raise RuntimeError("V9 Wan block reached before clean fusion was prepared")
            tokens = inputs[0]
            residual_tokens = residual.permute(0, 2, 3, 4, 1).reshape_as(tokens)
            return (tokens + residual_tokens.to(tokens.dtype), *inputs[1:])

        return inject

def build_fresh(config,prompt_cache,device):
    torch.manual_seed(config['seed'])
    return RelightModel(config,device)

def load_weights(model,state):
    parameters = {k:v for k,v in model.named_parameters() if v.requires_grad}
    if parameters.keys()!=state.keys():
        raise ValueError(f'Checkpoint mismatch: missing={sorted(parameters.keys()-state.keys())}, extra={sorted(state.keys()-parameters.keys())}')
    with torch.no_grad():
        for name,p in parameters.items():
            value=state[name]
            if value.shape!=p.shape or not torch.isfinite(value).all():
                raise ValueError('Bad checkpoint tensor '+name)
            p.copy_(value.to(p))
    print(f'Loaded all {len(parameters)} checkpoint tensors',flush=True)
    model.requires_grad_(False)
def arm(model, sample, blend, *, condition_override=None):
    fields = sample["anchor_condition"]
    if fields.ndim != 3 or fields.shape[0] != len(CHANNELS) or not torch.isfinite(fields).all():
        raise ValueError("expected finite eight-channel anchor")
    adapter = model.remove_condition_adapter
    if adapter._static_anchor is not None:
        raise RuntimeError("unconsumed static anchor")
    if not 0 <= blend <= 1:
        raise ValueError("blend must be between zero and one")
    if condition_override is not None and model.training:
        raise ValueError('Teacher/constant sequence overrides are diagnostic-only')
    if condition_override is not None:
        if condition_override.ndim != 4 or condition_override.shape[1:] != fields.shape:
            raise ValueError('Invalid diagnostic condition sequence')
        if not torch.isfinite(condition_override).all() or not torch.equal(condition_override[0], fields):
            raise ValueError('Diagnostic sequence must retain the exact first anchor')
    packed = pack_recipe(sample['recipe'])[None].to(model.device)
    motion = (sample['condition_backward'][None].to(model.device),
              sample['condition_confidence'][None].to(model.device))
    adapter.temporal_light.track = sample.get('track')
    adapter._dynamic_blend = blend
    adapter._static_anchor = fields[None].to(model.device)
    adapter._condition_override = None if condition_override is None else condition_override[None].to(model.device)
    adapter._source_motion = motion
    adapter._light_recipe = packed
    adapter.set_photometric_control(sample["photometric_control"][None].to(model.device))
    model.pipe_VAE_T5_CLIP.device = model.pipe.device = model.device

def velocity(model, sample, endpoint, checkpointing):
    t = torch.tensor([1000.], device=model.device, dtype=endpoint.dtype)
    output, _ = model.pipe.denoising_model()(
        model.remove_condition_adapter(endpoint), timestep=t,
        **model._encode_prompt_cached([sample["caption_relight"]]),
        **model.pipe.prepare_extra_input(None),
        use_gradient_checkpointing=checkpointing, use_gradient_checkpointing_offload=False, task="remove")
    return output, t

@torch.inference_mode()
def predict(model, sample, blend=1.):
    if sample["target_loaded"] or "observed_gbuffer" in sample:
        raise ValueError("evaluation Source reader must not load Target")
    arm(model, sample, blend)
    tiler = dict(tiled=True, tile_size=(34, 34), tile_stride=(18, 16))
    with torch.autocast(model.device.type, dtype=torch.bfloat16):
        clean = model.pipe_VAE_T5_CLIP.encode_video(sample["video_source"][None].to(model.device, torch.bfloat16), **tiler)
        endpoint = model.prepare_source_endpoint(clean.to(model.device, torch.bfloat16), 0.)
        pred, t = velocity(model, sample, endpoint, False)
        latent = model.pipe.scheduler.get_original_sample(pred, t, endpoint)
        video = model.pipe_VAE_T5_CLIP.decode_video(latent, **tiler)[0]
    if video.shape != sample["video_source"].shape or not torch.isfinite(video).all():
        raise ValueError("invalid generated video")
    return video.float().cpu()
