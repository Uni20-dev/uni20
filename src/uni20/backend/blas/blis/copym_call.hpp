#pragma once

#include <blis.h>

namespace uni20::blas::blis
{
// The configure-time representation probe and the BLIS adapter use identical calls.
template <class Routine, class I, class T>
void call_copym(Routine routine, I rows, I cols, T* src, I src_rs, I src_cs, T* dst, I dst_rs, I dst_cs)
{
  routine(0, BLIS_NONUNIT_DIAG, BLIS_DENSE, BLIS_NO_TRANSPOSE, rows, cols, src, src_rs, src_cs, dst, dst_rs, dst_cs);
}
} // namespace uni20::blas::blis
