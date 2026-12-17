from typing import Any, Optional, Tuple

import torch.distributed as dist

# noinspection PyUnresolvedReferences
import deep_ep._C as _C


def get_physical_domain_size(group_or_buffer: Any) -> Tuple[int, int]:
    """Return (scale-out, direct UBMEM) domain sizes for a group or buffer.

    All group members must participate in the first topology discovery, through this
    query or buffer initialization. Later queries for that group and all buffer queries are local.
    """
    from ..buffers.ep_a3 import EPBufferA3
    if isinstance(group_or_buffer, EPBufferA3):
        return group_or_buffer.get_physical_domain_size()
    if isinstance(group_or_buffer, dist.ProcessGroup) and _uses_a3_ep():
        return group_or_buffer.size(), 1
    context = getattr(group_or_buffer, 'context', None)
    if context is not None:
        return context.get_physical_domain_size()
    return _C.get_physical_domain_size(group_or_buffer)


def get_logical_domain_size(group_or_buffer: Any,
                            allow_hybrid_mode: Optional[bool] = None) -> Tuple[int, int]:
    """Return the logical domain sizes supported by the Ascend backend.

    Group queries share the first collective discovery and cache with get_physical_domain_size.
    """
    from ..buffers.ep_a3 import EPBufferA3
    if isinstance(group_or_buffer, EPBufferA3):
        return group_or_buffer.get_logical_domain_size(allow_hybrid_mode)
    if isinstance(group_or_buffer, dist.ProcessGroup) and _uses_a3_ep():
        return 1, group_or_buffer.size()
    context = getattr(group_or_buffer, 'context', None)
    if context is not None:
        return context.get_logical_domain_size()
    return _C.get_logical_domain_size(
        group_or_buffer, True if allow_hybrid_mode is None else allow_hybrid_mode)


def _uses_a3_ep() -> bool:
    from .. import EPBuffer
    from ..buffers.ep_a3 import EPBufferA3
    return issubclass(EPBuffer, EPBufferA3)
