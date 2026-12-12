// A symmetry specification must still parse, and its factors must still work, in an exit handler
// that runs after the static objects of the first lookup have been destroyed.  This needs a process
// of its own: the handler has to be registered before anything touches the factor registries.

#include <uni20/symmetry/qnum.hpp>

#include <cstdio>
#include <cstdlib>

namespace
{

using namespace uni20;
using namespace uni20::symmetry;

auto lookup_works() -> bool
{
  Symmetry const sym{"N:U(1),Q:Z(3),P:Parity"};
  auto const q = make_qnum(sym, {{"N", 1}, {"Q", Z(3)(2)}, {"P", Parity{-1}}});
  return to_string(sym) == "N:U(1),Q:Z(3),P:Parity" && to_string(q + q) == "N=2,Q=1,P=1" && is_identity(q + dual(q));
}

void late_lookup()
{
  if (!lookup_works())
  {
    std::fputs("a symmetry lookup during static destruction gave a wrong result\n", stderr);
    std::_Exit(EXIT_FAILURE);
  }
}

} // namespace

int main()
{
  if (std::atexit(late_lookup) != 0)
  {
    return EXIT_FAILURE;
  }
  return lookup_works() ? EXIT_SUCCESS : EXIT_FAILURE;
}
