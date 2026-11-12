import torch
import basicsr
from basicsr.models.archs.restormer_arch import Restormer

print(f"BasicSR source: {basicsr.__file__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"Active Device:  {torch.cuda.get_device_name(0)}")

model = Restormer(
    inp_channels=3,
    out_channels=3,
    dim=48,
    num_blocks=[2, 2, 2, 2],
    heads=[1, 2, 4, 8],
    ffn_expansion_factor=2.66,
    bias=False,
    LayerNorm_type='WithBias',
    dual_pixel_task=False
).cuda()

dummy_input = torch.randn(1, 3, 64, 64, device='cuda')
with torch.no_grad():
    output = model(dummy_input)

print(f"Forward pass completed. Output tensor: {output.shape}")
