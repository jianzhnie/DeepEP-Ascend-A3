import os

import torch

# Set some default environment provided at setup
try:
    # noinspection PyUnresolvedReferences
    from .envs import persistent_envs
    for key, value in persistent_envs.items():
        if key not in os.environ:
            os.environ[key] = value
except ImportError:
    pass

# noinspection PyUnresolvedReferences
from ._C import init_jit as _init_jit


def init_jit():
    """Initialize the JIT compilation runtime."""
    _init_jit(os.path.dirname(os.path.abspath(__file__)))


init_jit()

# Public API
from . import comm
from .comm import (ErrorStatus, RECOVERABLE_MASK, get_logical_domain_size,
                   get_physical_domain_size)
from .buffers.allocator import BufferAllocator
from .buffers.base import BufferBase
from .buffers.ep import EPHandle
from .buffers.engram import EngramBuffer
from .buffers.bucket import BucketBuffer, BucketSession
from .buffers.pp import PPBuffer
# noinspection PyUnresolvedReferences
from ._C import get_num_allocation_alignment, get_num_rdma_alignment, get_num_tma_alignment, topk_idx_t
# noinspection PyUnresolvedReferences
from .utils.event import EventOverlap, EventHandle
from .utils.envs import init_seed, get_local_seed, get_global_seed, dist_print, init_dist
from .utils.testing import KernelProfile, bench_msprof

# Select the EP implementation before exposing it; the other buffers retain the native backend.
_ep_backend = os.environ.get('DEEP_EP_PORT_A3', '').strip().lower()
if _ep_backend in ('fused', 'shmem'):
    from .buffers.ep_a3_fused import EPBufferA3Fused as EPBuffer
elif _ep_backend == 'window':
    from .buffers.ep_a3_window import EPBufferA3Window as EPBuffer
elif _ep_backend in ('1', 'hccl'):
    from .buffers.ep_a3 import EPBufferA3 as EPBuffer
elif _ep_backend in ('', '0'):
    from . import _C
    if not hasattr(_C, 'EPBuffer'):
        raise RuntimeError(
            'This CANN 9.1 build contains the A3 backend only; set '
            'DEEP_EP_PORT_A3=hccl or DEEP_EP_PORT_A3=fused before importing deep_ep')
    from .buffers.ep import EPBuffer
else:
    raise ValueError('DEEP_EP_PORT_A3 must be 0, 1, hccl, window, shmem, or fused')

__version__ = '1.1.0'
