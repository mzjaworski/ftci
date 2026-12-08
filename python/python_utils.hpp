//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_PYTHON_UTILS_HPP
#define FTCI_PYTHON_UTILS_HPP

#include "../include/ftci/utils/range.hpp"

namespace mz::ftci::python {

    void init_utils(pybind11::module& m) {
        auto m_utils = m.def_submodule("utils", "helpers for working with tensor index ranges.");
        auto m_range = m_utils.def_submodule("range",
            "operations on inclusive tensor index bounds.\n"
            "\n"
            "pass each range as a pair (lower_bounds, upper_bounds), with one integer\n"
            "per tensor dimension in each sequence. arithmetic, comparisons, and\n"
            "intersection raise RuntimeError if the bound vectors have different lengths.\n");

        m_range.def("uniform_dimensions", &mz::ftci::utils::range::uniform_dimensions<int64_t>,
            "return whether every bound vector in a nonempty collection has the same length.");
        m_range.def("valid_range", &mz::ftci::utils::range::valid_range<int64_t>,
            "return whether at least one lower bound is at most its upper bound. both vectors must have equal lengths.");

        m_range.def("add", &mz::ftci::utils::range::add<int64_t>,
            "add corresponding lower bounds and corresponding upper bounds.");
        m_range.def("subtract", &mz::ftci::utils::range::subtract<int64_t>,
            "subtract corresponding bounds of the second range from the first and clamp differences at zero.");
        m_range.def("equal", &mz::ftci::utils::range::equal<int64_t>,
            "return whether the corresponding lower and upper bounds match exactly.");

        m_range.def("contained", &mz::ftci::utils::range::contained<int64_t>,
            "return whether the first range encloses the second in every dimension.");
        m_range.def("intersection", &mz::ftci::utils::range::intersection<int64_t>,
            "combine a nonempty collection of ranges.\n"
            "\n"
            "take the largest lower and smallest upper bound in each dimension. raise\n"
            "RuntimeError if the dimensions differ or the result fails valid_range().\n");

        m_range.def("squish_front", &mz::ftci::utils::range::squish_front<int64_t>,
            "return the range with the first dimension removed. both bound vectors need a first entry.");
        m_range.def("full_span", &mz::ftci::utils::range::full_span<int64_t>,
            "return lower bounds of zero and upper bounds of size minus one. the tensor needs at least one dimension.");
        m_range.def("to_slices", &mz::ftci::utils::range::to_slices<int64_t>,
            "convert inclusive bounds to libtorch indices.\n"
            "\n"
            "the current binding raises TypeError when converting its result to Python.\n"
            "use slice(lower, upper + 1) to build the equivalent Python index for each dimension.\n");
    }

}

#endif
