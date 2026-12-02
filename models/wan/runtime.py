# Standalone A4 inference release; extracted from the verified implementation.

import torch
from torch import nn
from pathlib import Path
from contextlib import contextmanager
from safetensors.torch import load_file
from models.wan.dit import WanModel
from models.wan.vae import WanVideoVAE
from models.wan.text_encoder import WanTextEncoder
from models.wan.prompt import WanPrompter
from models.wan.scheduler import FlowMatchScheduler
@contextmanager
def init_weights_on_device(device = torch.device("meta"), include_buffers :bool = False):

    old_register_parameter = torch.nn.Module.register_parameter
    if include_buffers:
        old_register_buffer = torch.nn.Module.register_buffer

    def register_empty_parameter(module, name, param):
        old_register_parameter(module, name, param)
        if param is not None:
            param_cls = type(module._parameters[name])
            kwargs = module._parameters[name].__dict__
            kwargs["requires_grad"] = param.requires_grad
            module._parameters[name] = param_cls(module._parameters[name].to(device), **kwargs)

    def register_empty_buffer(module, name, buffer, persistent=True):
        old_register_buffer(module, name, buffer, persistent=persistent)
        if buffer is not None:
            module._buffers[name] = module._buffers[name].to(device)

    def patch_tensor_constructor(fn):
        def wrapper(*args, **kwargs):
            kwargs["device"] = device
            return fn(*args, **kwargs)

        return wrapper

    if include_buffers:
        tensor_constructors_to_patch = {
            torch_function_name: getattr(torch, torch_function_name)
            for torch_function_name in ["empty", "zeros", "ones", "full"]
        }
    else:
        tensor_constructors_to_patch = {}

    try:
        torch.nn.Module.register_parameter = register_empty_parameter
        if include_buffers:
            torch.nn.Module.register_buffer = register_empty_buffer
        for torch_function_name in tensor_constructors_to_patch.keys():
            setattr(torch, torch_function_name, patch_tensor_constructor(getattr(torch, torch_function_name)))
        yield
    finally:
        torch.nn.Module.register_parameter = old_register_parameter
        if include_buffers:
            torch.nn.Module.register_buffer = old_register_buffer
        for torch_function_name, old_torch_function in tensor_constructors_to_patch.items():
            setattr(torch, torch_function_name, old_torch_function)

def load_base(cls, state, **kwargs):
    with init_weights_on_device():
        module = cls(**kwargs)
    module.eval()
    module.load_state_dict(state, strict=True, assign=True)
    return module.to(device='cpu', dtype=torch.bfloat16).requires_grad_(False)

class WanRuntime(nn.Module):
    def __init__(self, root, denoiser):
        super().__init__()
        self.device = torch.device('cpu')
        root = Path(root)
        if denoiser:
            state = load_file(str(root/'diffusion_pytorch_model.safetensors'),device='cpu')
            self.dit = load_base(WanModel, {k:v for k,v in state.items() if not k.startswith('vace')},
                dim=1536,in_dim=16,ffn_dim=8960,out_dim=16,text_dim=4096,freq_dim=256,eps=1e-6,
                patch_size=[1,2,2],num_heads=12,num_layers=30,has_image_input=False)
            self.scheduler = FlowMatchScheduler(shift=5,sigma_min=0.,extra_one_step=True)
            self.scheduler.set_timesteps(1000,training=True)
        else:
            state = torch.load(root/'Wan2.1_VAE.pth',map_location='cpu',weights_only=True)
            self.vae = load_base(WanVideoVAE,{'model.'+k:v for k,v in state.get('model_state',state).items()})
            del state
            state = torch.load(root/'models_t5_umt5-xxl-enc-bf16.pth',map_location='cpu',weights_only=True)
            self.text_encoder = load_base(WanTextEncoder,state)
            self.prompter = WanPrompter(str(root/'google/umt5-xxl'))
            self.prompter.fetch_models(self.text_encoder)

    def denoising_model(self): return self.dit
    def prepare_extra_input(self, latents=None): return {}
    def encode_prompt(self, prompt, positive=True):
        return {'context':self.prompter.encode_prompt(prompt,positive=positive,device=self.device)}
    def encode_video(self, input_video, **tiler):
        return self.vae.encode(input_video, device=self.device, **tiler)
    def decode_video(self, latents, **tiler):
        return self.vae.decode(latents, device=self.device, **tiler)
