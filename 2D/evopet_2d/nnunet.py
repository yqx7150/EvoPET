"""nnU-Net v2 PlainConvUNet configured for 2D PET state regression."""
import json
import math
from pathlib import Path
import torch
from torch import nn


class NNUNetPETStateEncoder2D(nn.Module):
    def __init__(self, widths, bias_init=None, plans_file=None, configuration='2d'):
        super().__init__()
        from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
        widths = [int(w) for w in widths]
        n = len(widths)
        if n < 3 or min(widths) < 8:
            raise ValueError('Use at least three nnU-Net stages of width >= 8.')
        architecture = {
            'network_class_name': 'dynamic_network_architectures.architectures.unet.PlainConvUNet',
            'arch_kwargs': {'n_stages': n, 'features_per_stage': widths,
             'conv_op': 'torch.nn.Conv2d', 'kernel_sizes': [[3, 3]] * n,
             'strides': [[1, 1]] + [[2, 2]] * (n - 1), 'n_conv_per_stage': [2] * n,
             'n_conv_per_stage_decoder': [2] * (n - 1), 'conv_bias': True,
             'norm_op': 'torch.nn.InstanceNorm2d', 'norm_op_kwargs': {'eps': 1e-5, 'affine': True},
             'dropout_op': None, 'dropout_op_kwargs': None,
             'nonlin': 'torch.nn.LeakyReLU', 'nonlin_kwargs': {'inplace': True}},
            '_kw_requires_import': ['conv_op', 'norm_op', 'dropout_op', 'nonlin']}
        if plans_file:
            plans = json.loads(Path(plans_file).read_text(encoding='utf-8'))
            selected = plans['configurations'][configuration]
            if selected.get('patch_size') != [128, 128] or 'architecture' not in selected:
                raise ValueError('Supply a resolved nnU-Net v2 2d plans configuration for patch_size [128,128].')
            architecture = selected['architecture']
        kwargs = architecture['arch_kwargs']
        if (architecture['network_class_name'] != 'dynamic_network_architectures.architectures.unet.PlainConvUNet'
                or not kwargs['conv_op'].endswith('.Conv2d') or any(len(s) != 2 for s in kwargs['strides'])):
            raise ValueError('This PET adapter requires the official 2D PlainConvUNet architecture.')
        self.architecture = architecture
        self.divisors = [math.prod(s[i] for s in kwargs['strides']) for i in range(2)]
        self.network = get_network_from_plans(
            architecture['network_class_name'], kwargs, architecture['_kw_requires_import'],
            input_channels=3, output_channels=6, allow_init=True, deep_supervision=False)
        if bias_init is not None:
            if len(bias_init) != 6:
                raise ValueError('Expected six kinetic/density logit biases.')
            with torch.no_grad():
                for head in self.network.decoder.seg_layers:
                    head.bias.copy_(torch.tensor(bias_init, dtype=head.bias.dtype))

    def forward(self, image, time):
        if image.ndim != 4 or image.shape[:2] != (1, 1) or time.shape != (2,):
            raise ValueError('Expected one 2D image [1,1,Y,X] and time [2].')
        if any(n % d for n, d in zip(image.shape[-2:], self.divisors)):
            raise ValueError('Image dimensions must be divisible by nnU-Net stride product.')
        timing = time.to(image).reshape(1, 2, 1, 1).expand(1, 2, *image.shape[-2:])
        return self.network(torch.cat([image, timing], 1))
