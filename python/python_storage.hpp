#ifndef PYTHON_STORAGE_HPP
#define PYTHON_STORAGE_HPP

#include "../include/ftci/storage/base_registers.hpp"
#include "../include/ftci/storage/general_purpose_registers.hpp"
#include "../include/ftci/storage/input_registers.hpp"
#include "../include/ftci/storage/output_registers.hpp"
#include "../include/ftci/storage/status_registers.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/operators.h>
#include <pybind11/functional.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

namespace mz::ftci::python {

    void init_storage(pybind11::module& m) {
        auto m_storage = m.def_submodule("storage");

        // TODO
    }

}

#endif
