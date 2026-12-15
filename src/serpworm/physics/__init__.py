"""Device-resident beam/tendon/wheel physics core, parametric topology, fused CUDA, and safety certificates."""
from __future__ import annotations

from serpworm.physics.fused_cuda import get_extension as get_fused_extension, is_available as is_fused_cuda_available
from serpworm.physics.gpu_core import GPUCore, matrix
from serpworm.physics.rom_core import RomCore
from serpworm.physics.rom_cuda import get_extension as get_rom_extension, is_available as is_rom_cuda_available
from serpworm.physics.rom_hyper import RomHyperCore, is_hyper_available
from serpworm.physics.rom_nvrtc import is_nvrtc_available
from serpworm.physics.rom_rust_core import RomRustCore
from serpworm.physics.rom_torch import RomTorchCore, load_steel_rom_from_rust_json
from serpworm.physics.steel_rom import SteelStripROM, fit_steel_strip_rom
from serpworm.physics.topology import build_topology
from serpworm.physics.wheel_envelope import active_pair_indices, certified_clearance
from serpworm.physics.wheel_stiction import contact as implicit_wheel_contact

__all__ = [
    'GPUCore',
    'RomCore',
    'RomHyperCore',
    'RomRustCore',
    'RomTorchCore',
    'SteelStripROM',
    'fit_steel_strip_rom',
    'load_steel_rom_from_rust_json',
    'matrix',
    'build_topology',
    'active_pair_indices',
    'certified_clearance',
    'implicit_wheel_contact',
    'is_fused_cuda_available',
    'get_fused_extension',
    'is_rom_cuda_available',
    'is_hyper_available',
    'is_nvrtc_available',
    'get_rom_extension',
]
