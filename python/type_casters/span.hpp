//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_SPAN_HPP
#define FTCI_SPAN_HPP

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
    PYBIND11_TYPE_CASTER(Span, _("std::span<" #T ">"));                                  \
                                                                                         \
    public:                                                                              \
    bool load(handle, bool) {                                                            \
      throw std::logic_error("no valid cast to std::span<" #T "> detected!");            \
    }                                                                                    \
                                                                                         \
    static handle cast(const Span& data, return_value_policy, handle) {                  \
      if constexpr (std::is_arithmetic_v<T>) {                                           \
        return py::array_t<T>({data.size()}, {sizeof(T)}, data.data()).release();        \
      } else {                                                                           \
        throw std::logic_error("no valid cast from std::span<" #T "> detected!");        \
      }                                                                                  \
    }                                                                                    \
  };                                                                                     \
}                                                                                        \
}                                                                                        \


// register casters
SPAN_TYPE_CASTER(const float)
SPAN_TYPE_CASTER(float)

#endif
