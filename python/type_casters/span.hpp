#ifndef SPAN_HPP
#define SPAN_HPP

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <span>
#include <iostream>

// highly primitive and inefficient custom caster for std::span<T>
#define SPAN_TYPE_CASTER(T)                                                      \
namespace pybind11 {                                                             \
namespace detail {                                                               \
  template <>                                                                    \
  struct type_caster<std::span<T>> {                                             \
   public:                                                                       \
    using Span = std::span<T>;                                                   \
    PYBIND11_TYPE_CASTER(Span, _("Span<" #T ">"));                               \
                                                                                 \
    bool load(handle src, bool) {                                                \
      if (py::isinstance<py::sequence>(src)) {                                   \
        py::sequence seq = py::cast<py::sequence>(src);                          \
        auto size = seq.size();                                                  \
        if (size == 0) return false;                                             \
        std::vector<T> vec(size);                                                \
        for (size_t i = 0; i < size; ++i) {                                      \
          vec[i] = seq[i].cast<T>();                                             \
        }                                                                        \
        value = Span(vec.data(), vec.size());                                    \
        return true;                                                             \
      }                                                                          \
      return false;                                                              \
    }                                                                            \
                                                                                 \
    static handle cast(Span span, return_value_policy policy, handle parent) {   \
      return py::cast(std::vector<T>(span.begin(), span.end()), policy, parent); \
    }                                                                            \
  };                                                                             \
}                                                                                \
}                                                                                \

// register casters
SPAN_TYPE_CASTER(float)

#endif
