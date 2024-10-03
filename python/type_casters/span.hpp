#ifndef SPAN_HPP
#define SPAN_HPP

#include <pybind11/cast.h>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <type_traits>
#include <span>

// highly primitive and inefficient custom caster for std::span<T> TODO figure out a good way to write load
#define SPAN_TYPE_CASTER(T)                                                              \
namespace pybind11 {                                                                     \
namespace detail {                                                                       \
  template <>                                                                            \
  struct type_caster<std::span<T>> {                                                     \
   public:                                                                               \
    using ValueType = std::remove_const_t<T>;                                            \
    using Span = std::span<T>;                                                           \
    PYBIND11_TYPE_CASTER(Span, _("Span<" #T ">"));                                       \
                                                                                         \
    public:                                                                              \
    bool load(handle src, bool) {                                                        \
      return false;                                                                      \
    }                                                                                    \
                                                                                         \
    static handle cast(const Span& data, return_value_policy policy, handle parent) {    \
      return py::array_t<float>({data.size()}, {sizeof(T)}, data.data()).release();      \
    }                                                                                    \
  };                                                                                     \
}                                                                                        \
}                                                                                        \


// register casters
SPAN_TYPE_CASTER(const float)
SPAN_TYPE_CASTER(float)

#endif
