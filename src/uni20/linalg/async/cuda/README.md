# CUDA coroutine dispatch

`kernel_admission.hpp` binds a prepared submission to its operand device and
awaits a stream or provider execution lease. `matrix_work.hpp` allocates
destructive solver workspace on the input device and copies through the
tensor's selected backend. The copy and solver each acquire their own lease.

The [kernel authoring guide](../../../../../docs/async/kernel_authoring.md#cuda-kernel-admission)
describes preparation, ownership and completion.
