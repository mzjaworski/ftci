#ifndef PYTHON_UTILS_HPP
#define PYTHON_UTILS_HPP

#include "../include/ftci/msc/counter.hpp"

#include <pybind11/pybind11.h>
#include <torch/extension.h>

namespace mz::ftci::python {

    void init_utils(pybind11::module& m) {
        auto m_utils = m.def_submodule("utils");

        // TODO
    }

}

#endif
