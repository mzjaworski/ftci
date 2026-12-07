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
        auto m_utils = m.def_submodule("utils");
        auto m_range = m_utils.def_submodule("range");

        m_range.def("uniform_dimensions", &mz::ftci::utils::range::uniform_dimensions<int64_t>, "TODO");
        m_range.def("valid_range", &mz::ftci::utils::range::valid_range<int64_t>, "TODO");

        m_range.def("add", &mz::ftci::utils::range::add<int64_t>, "TODO");
        m_range.def("subtract", &mz::ftci::utils::range::subtract<int64_t>, "TODO");
        m_range.def("equal", &mz::ftci::utils::range::equal<int64_t>, "TODO");

        m_range.def("contained", &mz::ftci::utils::range::contained<int64_t>, "TODO");
        m_range.def("intersection", &mz::ftci::utils::range::intersection<int64_t>, "TODO");

        m_range.def("squish_front", &mz::ftci::utils::range::squish_front<int64_t>, "TODO");
        m_range.def("full_span", &mz::ftci::utils::range::full_span<int64_t>, "TODO");
        m_range.def("to_slices", &mz::ftci::utils::range::to_slices<int64_t>, "TODO");
    }

}

#endif
