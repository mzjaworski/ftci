#include "../libs/pytorch_bindings/workaround.hpp"
#include "python_exception.hpp"
#include "python_msc.hpp"
#include "python_instruction.hpp"
#include "python_storage.hpp"
#include "python_interpreter.hpp"

PYBIND11_MODULE(py_ftci, m) {
    // register PyTorch objects
    python_binding::workaround::init_torch_objects(m);

    // define base namespace
    auto m_mz = m.def_submodule("mz");
    auto m_ftci = m_mz.def_submodule("ftci");

    // register ftci objects
    mz::ftci::python::init_exception(m_ftci);
    mz::ftci::python::init_msc(m_ftci);
    mz::ftci::python::init_instruction(m_ftci);
    mz::ftci::python::init_storage(m_ftci);
    mz::ftci::python::init_interpreter(m_ftci);
}
