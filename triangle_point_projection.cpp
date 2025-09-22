#include <ArborX.hpp>
#include <ArborX_Triangle.hpp>

#include <Kokkos_Core.hpp>

#include <array>
#include <iostream>
#include <numeric>

using ExecutionSpace = Kokkos::DefaultExecutionSpace;
using MemorySpace    = ExecutionSpace::memory_space;
using DeviceType     = ExecutionSpace::device_type;

struct PointTriangleProjection
{
  template <typename Predicate, typename Value, typename OutputFunctor>
  KOKKOS_FUNCTION void operator()(Predicate const &predicate,
                                  Value const &value,
                                  OutputFunctor const &out) const
  {
    auto point = ArborX::getGeometry(predicate);
    auto triangle = value.value;

    using PointTag = ArborX::GeometryTraits::PointTag;
    using TriangleTag = ArborX::GeometryTraits::TriangleTag;
    using Point = decltype(point);
    using Triangle = decltype(triangle);

    constexpr int DIM =
        ArborX::GeometryTraits::dimension_v<decltype(point)>;

    static_assert(std::is_same_v<Point, ArborX::Point<DIM,double>>);
    static_assert(std::is_same_v<Triangle, ArborX::Triangle<DIM,double>>);

    ArborX::Details::Dispatch::distance<PointTag, TriangleTag, Point, Triangle> dist{};
    auto projected_point = dist.closest_point(point, triangle.a, triangle.b, triangle.c);
    out(projected_point);
  }
};

int main(int argc, char *argv[])
{
  Kokkos::ScopeGuard guard(argc, argv);

  ExecutionSpace space{};

  const int dim = 3;
  using Point = ArborX::Point<dim, double>;
  using Triangle = ArborX::Triangle<dim, double>;

  const int n_values = 4;

  Kokkos::View<Triangle *, DeviceType> primitives(
       Kokkos::view_alloc(space, Kokkos::WithoutInitializing,"primitives"),
       n_values);

   auto primitives_host = Kokkos::create_mirror_view(Kokkos::HostSpace{}, primitives);
   primitives_host(0) = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
   primitives_host(1) = {{1, 0, 0}, {1, 1, 0}, {0, 1, 0}};
   primitives_host(2) = {{1, 0, 0}, {2, 0, 0}, {1, 1, 0}};
   primitives_host(3) = {{2, 0, 0}, {2, 1, 0}, {1, 1, 0}};
   Kokkos::deep_copy(primitives, primitives_host);

   ArborX::BoundingVolumeHierarchy bvh{
        space, ArborX::Experimental::attach_indices(primitives)};

   const int n_queries = 2;

   Kokkos::View<Point *, DeviceType> queries("Example::queries",
                                                              n_queries);
   auto queries_host = Kokkos::create_mirror_view(Kokkos::HostSpace{}, queries);
   queries_host(0) = {-10.,-10.,-10.};
   queries_host(1) = {1.5,0.75,2.};
   Kokkos::deep_copy(queries, queries_host);

   Kokkos::View<Point *, DeviceType> values("Example::values", 0);
   Kokkos::View<int *, DeviceType> offsets("Example::offsets", 0);

   ArborX::query(bvh, space, ArborX::Experimental::make_nearest(queries,1), PointTriangleProjection{}, values, offsets);

   auto values_h =
       Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, values);
   auto offsets_h =
       Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, offsets);

   std::cout << "values.extent(0) = " << values_h.extent(0) << std::endl;
   std::cout << "offsets.extent(0) = " << offsets_h.extent(0) << std::endl;
   std::cout << "values(0) = " << values_h(0)[0] << " " << values_h(0)[1] << " " << values_h(0)[2] << std::endl;
   std::cout << "values(1) = " << values_h(1)[0] << " " << values_h(1)[1] << " " << values_h(1)[3] << std::endl;

   //===== Outputs
   // values.extent(0) = 2
   // offsets.extent(0) = 3
   // values(0) = 0 0 0
   // values(1) = 1.5 0.75 0

  return 0;
}
