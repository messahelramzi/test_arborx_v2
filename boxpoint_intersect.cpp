#include <ArborX.hpp>

#include <Kokkos_Core.hpp>

#include <array>
#include <iostream>
#include <numeric>

using ExecutionSpace = Kokkos::DefaultExecutionSpace;
using MemorySpace    = ExecutionSpace::memory_space;
using DeviceType     = ExecutionSpace::device_type;

struct ExtractIndex
{
  template <typename Predicate, typename Value, typename OutputFunctor>
  KOKKOS_FUNCTION void operator()(Predicate, Value const &value,
                                  OutputFunctor const &out) const
  {
    out(value.index);
  }
};

int main(int argc, char *argv[])
{
  Kokkos::ScopeGuard guard(argc, argv);

  ExecutionSpace space{};

  const int dim = 2;
  using Box = ArborX::Box<dim, double>;
  using Point = ArborX::Point<dim, double>;

  const int n_values = 4;

  Kokkos::View<Box *, DeviceType> primitives(
      Kokkos::view_alloc(space, Kokkos::WithoutInitializing,"primitives"),
      n_values);

  auto primitives_host = Kokkos::create_mirror_view(Kokkos::HostSpace{}, primitives);
  primitives_host(0) = {{0, 0}, {1, 1}};
  primitives_host(1) = {{1, 0}, {2, 1}};
  primitives_host(2) = {{0, 1}, {1, 2}};
  primitives_host(3) = {{1, 1}, {2, 2}};
  Kokkos::deep_copy(primitives, primitives_host);

  ArborX::BoundingVolumeHierarchy bvh{
      space, ArborX::Experimental::attach_indices(primitives)};

  const int n_queries = 2;

  Kokkos::View<Point *, DeviceType> queries("Example::queries",
                                                             n_queries);
  auto queries_host = Kokkos::create_mirror_view(Kokkos::HostSpace{}, queries);
  queries_host(0) = {0.5,1.5};
  queries_host(1) = {1.5,0.5};
  Kokkos::deep_copy(queries, queries_host);

  Kokkos::View<int *, DeviceType> values("Example::values", 0);
  Kokkos::View<int *, DeviceType> offsets("Example::offsets", 0);

  ArborX::query(bvh, space, ArborX::Experimental::make_intersects(queries), ExtractIndex{}, values, offsets);

  auto values_h =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, values);
  auto offsets_h =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, offsets);

  std::cout << "values.extent(0) = " << values_h.extent(0) << std::endl;
  std::cout << "offsets.extent(0) = " << offsets_h.extent(0) << std::endl;
  std::cout << "values(0) = " << values_h(0) << std::endl;
  std::cout << "values(1) = " << values_h(1) << std::endl;

  return 0;
}
