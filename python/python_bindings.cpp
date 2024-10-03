#include "../libs/pytorch_bindings/workaround.hpp"
#include "type_casters/span.hpp"
#include "python_utils.hpp"
#include "python_exception.hpp"
// #include "python_msc.hpp"
// #include "python_instruction.hpp"
// #include "python_storage.hpp"
// #include "python_interpreter.hpp"

PYBIND11_MODULE(py_ftci, m) {
    // register PyTorch objects
    python_binding::workaround::init_torch_objects(m);

    // register ftci objects
    mz::ftci::python::init_utils(m);
    mz::ftci::python::init_exception(m);
    // mz::ftci::python::init_msc(m);
    // mz::ftci::python::init_instruction(m);
    // mz::ftci::python::init_storage(m);
    // mz::ftci::python::init_interpreter(m);
}
