#include "trace.hpp"

namespace tracer
{
template void DebugCheckCall<>(char const*, char const*, char const*, int);
template void DebugPreconditionCall<>(char const*, char const*, char const*, int);
} // namespace tracer
