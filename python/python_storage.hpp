#ifndef PYTHON_STORAGE_HPP
#define PYTHON_STORAGE_HPP

#include <pybind11/pybind11.h>
#include <pybind11/operators.h>
#include <pybind11/functional.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

namespace mz::ftci::python {

    void init_storage(pybind11::module &m) { /* TODO */ }

}

#endif
