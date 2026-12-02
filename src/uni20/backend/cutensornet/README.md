# cuTensorNet provider

`execution.hpp` exposes `handle_pool` for a CUDA device and the operations on a
leased handle. `execution.cpp` creates the native handle, queries tensor
descriptors and releases provider resources. `owner_thread.hpp` runs those
calls on the thread that created the handle and returns results and exceptions
to the caller.

For build options, lease acquisition and shutdown ordering, see the
[cuTensorNet handle lifecycle](../../../../docs/backends/cuda/cutensornet.md).
