//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_PYTHON_INSTRUCTION_HPP
#define FTCI_PYTHON_INSTRUCTION_HPP

#include "../include/ftci/instructions.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/operators.h>
#include <pybind11/functional.h>
#include <pybind11/stl.h>
#include <torch/extension.h>


namespace mz::ftci::instruction {

    class py_instruction: public instruction {
        public:
            using instruction::instruction;

            void apply(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override {
                PYBIND11_OVERRIDE(
                    void,
                    mz::ftci::instruction::instruction,
                    apply,
                    ps, opcodes
                );
            }

            std::size_t opcode_budget() const override {
                PYBIND11_OVERRIDE(
                    std::size_t,
                    mz::ftci::instruction::instruction,
                    opcode_budget,
                );
            }

            std::size_t memory_budget() const override {
                PYBIND11_OVERRIDE(
                    std::size_t,
                    mz::ftci::instruction::instruction,
                    memory_budget,
                );
            }

            void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override {
                PYBIND11_OVERRIDE(
                    void,
                    mz::ftci::instruction::instruction,
                    execute,
                    ps, opcodes
                );
            }

            void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override {
                PYBIND11_OVERRIDE(
                    void,
                    mz::ftci::instruction::instruction,
                    update_index_range,
                    ps, opcodes
                );
            }
    };

}

FIX_SHARED_POINTER_REFCOUNTER(mz::ftci::instruction::instruction)

namespace mz::ftci::python {

    void init_instruction(pybind11::module& m) {
        auto m_instruction = m.def_submodule("instruction",
            "operations that read tensors from registers and write their results back.\n"
            "\n"
            "max_in_reg_1 and max_in_reg_2 limit reads from input and working registers.\n"
            "max_out_reg_1 and max_out_reg_2 limit writes to output and working registers.\n"
            "built in instructions add to output registers and replace working values.\n"
            "\n"
            "register built in or custom instructions with context.add_instruction(),\n"
            "then run them with context.interpret().\n");

        constexpr auto range_doc = "update valid index ranges on the selected destination registers.";
        constexpr auto statistics_doc = "record input register reads, output register writes, and parameter values read.";
        constexpr auto memory_budget_doc = "return the data store row size in scalar values for the configured limits.";

        // base classes
        py::class_<mz::ftci::instruction::instruction, mz::ftci::instruction::py_instruction, std::shared_ptr<mz::ftci::instruction::instruction>>(
            m_instruction, "instruction",
            "define your own tensor operation for use in a program.\n"
            "\n"
            "set opcode_budget to the number of values your operation needs per call.\n"
            "override execute(self, state, operands) to read registers with get_data()\n"
            "and write results with set_data(). the interpreter passes that step's\n"
            "operands as a one-dimensional float32 numpy array.\n"
            "\n"
            "example\n"
            "-------\n"
            "scale the first input register by the instruction's single operand.\n"
            "\n"
            ">>> import torch\n"
            ">>> from py_ftci import instruction, interpreter\n"
            ">>> class scale_input(instruction.instruction):\n"
            "...     def __init__(self):\n"
            "...         super().__init__(opcode_budget=1)\n"
            "...     def execute(self, state, operands):\n"
            "...         values = state._ir[0].get_data()\n"
            "...         state._or[0].set_data(values * operands[0])\n"
            ">>> context = interpreter.context(gpr_count=0, or_count=1)\n"
            ">>> _ = context.add_instruction(scale_input())\n"
            ">>> inputs = torch.tensor([[1.0, 2.0]])\n"
            ">>> state = context.interpret([0.0, 3.0], input=inputs)  # selector, factor\n"
            ">>> state._or[0].get_data()\n"
            "tensor([3., 6.])\n")
            .def(py::init<const std::size_t>(), py::arg("opcode_budget") = 3,
                "set the number of operands, excluding the instruction selector.")
            .def("apply", &mz::ftci::instruction::instruction::apply, py::arg("ps"), py::arg("opcodes"),
                "interpreter entry point. update range metadata, execute the operation, then record statistics.")
            .def("opcode_budget", &mz::ftci::instruction::instruction::opcode_budget,
                "return the number of operands consumed by this instruction, excluding its selector.")
            .def("memory_budget", &mz::ftci::instruction::instruction::memory_budget,
                "return the data store budget in scalar values. the base implementation returns zero.")
            .def("execute", &mz::ftci::instruction::instruction::execute, py::arg("ps"), py::arg("opcodes"),
                "override this hook to update the program state using the supplied operands.")
            .def("update_index_range", &mz::ftci::instruction::instruction::update_index_range, py::arg("ps"), py::arg("opcodes"),
                "optional hook called before execute() to record valid ranges on destination registers.");

        py::class_<mz::ftci::instruction::causal_conv1d, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::causal_conv1d>>(
            m_instruction, "causal_conv1d",
            "filter a sequence using the current sample and earlier samples.\n"
            "\n"
            "zeros before the sequence starts keep the output length equal to the\n"
            "input length. weights [1, 1, 1] with dilation 1, zero bias, and no\n"
            "activation give the sum of the three most recent samples.\n"
            "\n"
            "operands\n"
            "--------\n"
            "give the four register counts used by dense, then kernel width,\n"
            "dilation, parameter row, and the same register lists. kernel width\n"
            "wraps modulo max_kernel + 1 and has a minimum of three. dilation\n"
            "wraps modulo the resolved width minus one, is capped by max_dilation,\n"
            "and has a minimum of one.\n"
            "\n"
            "parameter row\n"
            "-------------\n"
            "flatten weights in (destination, source, tap) order and append the\n"
            "biases. tap zero multiplies the oldest sample and the last tap multiplies\n"
            "the current sample.\n")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t,
                     const std::size_t, const std::size_t, const std::string>(),
                py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2,
                py::arg("max_out_reg_1") = 2, py::arg("max_out_reg_2") = 2,
                py::arg("max_kernel") = 100, py::arg("max_dilation") = 10, py::arg("activation_function") = "tanh",
                "set register limits, the kernel width limit, the dilation cap, and the activation.")
            .def("execute", &mz::ftci::instruction::causal_conv1d::execute, py::arg("ps"), py::arg("opcodes"),
                "evaluate the causal filter, bias, and activation for the selected registers.")
            .def("update_index_range", &mz::ftci::instruction::causal_conv1d::update_index_range, py::arg("ps"), py::arg("opcodes"), range_doc)
            .def("update_statistics", &mz::ftci::instruction::causal_conv1d::update_statistics, py::arg("ps"), py::arg("opcodes"), statistics_doc)
            .def("memory_budget", &mz::ftci::instruction::causal_conv1d::memory_budget, memory_budget_doc);

        py::class_<mz::ftci::instruction::dense, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::dense>>(
            m_instruction, "dense",
            "apply a weight matrix, bias, and activation to each sample.\n"
            "\n"
            "for the selected input and working values x, compute\n"
            "activation(weight @ x + bias). results add to output registers or\n"
            "replace the tensors in working registers.\n"
            "\n"
            "max_in_reg_1 and max_in_reg_2 limit input and working register reads.\n"
            "max_out_reg_1 and max_out_reg_2 limit output and working register writes.\n"
            "activation_function accepts \"none\", \"relu\", \"tanh\", \"mish\", or \"prelu\".\n"
            "\n"
            "operands\n"
            "--------\n"
            "after the instruction selector, supply these values in order.\n"
            "\n"
            "    1. input read count, working read count, output write count,\n"
            "       and working write count.\n"
            "    2. parameter row index.\n"
            "    3. four register lists for working destinations, output\n"
            "       destinations, working sources, and input sources.\n"
            "\n"
            "each register list reserves one slot per constructor limit. counts\n"
            "use the integer part of their absolute value modulo the limit plus\n"
            "one. indices use rounded absolute values and wrap within their group.\n"
            "\n"
            "parameter row\n"
            "-------------\n"
            "pack the parameter row as flattened weights followed by biases. the\n"
            "weight matrix has one row per selected destination and one column per\n"
            "selected source. order inputs before working sources and outputs before\n"
            "working destinations.\n"
            "\n"
            "example\n"
            "-------\n"
            "compute 2x + 1 for three samples in a single input register.\n"
            "\n"
            ">>> import torch\n"
            ">>> from py_ftci import instruction, interpreter\n"
            ">>> context = interpreter.context(gpr_count=0, or_count=1)\n"
            ">>> operation = instruction.dense(\n"
            "...     max_in_reg_1=1, max_in_reg_2=0,\n"
            "...     max_out_reg_1=1, max_out_reg_2=0,\n"
            "...     activation_function=\"none\",\n"
            "... )\n"
            ">>> _ = context.add_instruction(operation)\n"
            ">>> opcodes = [\n"
            "...     0.0,                 # instruction selector\n"
            "...     1.0, 0.0, 1.0, 0.0,  # read one input and write one output\n"
            "...     0.0, 0.0, 0.0,       # parameter row, output index, input index\n"
            "... ]\n"
            ">>> inputs = torch.tensor([[1.0, 2.0, 3.0]])\n"
            ">>> parameters = torch.tensor([[2.0, 1.0]])  # weight and bias\n"
            ">>> state = context.interpret(opcodes, input=inputs, data=parameters)\n"
            ">>> state._or[0].get_data()\n"
            "tensor([3., 5., 7.])\n")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::string>(),
                py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2,
                py::arg("max_out_reg_1") = 2, py::arg("max_out_reg_2") = 2, py::arg("activation_function") = "tanh",
                "set the source and destination register limits and the activation.")
            .def("execute", &mz::ftci::instruction::dense::execute, py::arg("ps"), py::arg("opcodes"),
                "evaluate the affine map and activation for the selected registers.")
            .def("update_index_range", &mz::ftci::instruction::dense::update_index_range, py::arg("ps"), py::arg("opcodes"), range_doc)
            .def("update_statistics", &mz::ftci::instruction::dense::update_statistics, py::arg("ps"), py::arg("opcodes"), statistics_doc)
            .def("memory_budget", &mz::ftci::instruction::dense::memory_budget, memory_budget_doc);

        py::class_<mz::ftci::instruction::step_window_dense, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::step_window_dense>>(
            m_instruction, "step_window_dense",
            "apply a windowed affine map with parameters selected by execution count.\n"
            "\n"
            "use a different set of weights for each step of a program. the first\n"
            "step of a fresh run uses parameter row 0. each completed instruction\n"
            "advances the row selection, which wraps at the end of the data store.\n"
            "\n"
            "give the four counts and window length of window_dense, immediately\n"
            "followed by its register lists. pack weights and biases as in\n"
            "window_dense.\n")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t,
                     const std::size_t, const double, const std::string>(),
                py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2,
                py::arg("max_out_reg_1") = 2, py::arg("max_out_reg_2") = 2,
                py::arg("max_window") = 2, py::arg("dropout") = 0.0, py::arg("activation_function") = "tanh",
                "set the register limits, maximum window length, source dropout probability, and activation.")
            .def("execute", &mz::ftci::instruction::step_window_dense::execute, py::arg("ps"), py::arg("opcodes"),
                "evaluate the windowed map with the parameter row selected by execution count.")
            .def("update_index_range", &mz::ftci::instruction::step_window_dense::update_index_range, py::arg("ps"), py::arg("opcodes"), range_doc)
            .def("update_statistics", &mz::ftci::instruction::step_window_dense::update_statistics, py::arg("ps"), py::arg("opcodes"), statistics_doc)
            .def("memory_budget", &mz::ftci::instruction::step_window_dense::memory_budget, memory_budget_doc);

        py::class_<mz::ftci::instruction::split_window_dense, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::split_window_dense>>(
            m_instruction, "split_window_dense",
            "apply a windowed affine map with a separate activation for each destination group.\n"
            "\n"
            "the operands, parameter packing, and execution count selection follow\n"
            "step_window_dense. gpr_activation_function applies to working registers\n"
            "and or_activation_function applies to output registers. use \"relu\"\n"
            "for working values and \"none\" for outputs to keep positive values in\n"
            "the working registers while preserving signed outputs.\n")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t,
                     const std::size_t, const double, const std::string, const std::string>(),
                py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2,
                py::arg("max_out_reg_1") = 2, py::arg("max_out_reg_2") = 2,
                py::arg("max_window") = 2, py::arg("dropout") = 0.0,
                py::arg("gpr_activation_function") = "tanh", py::arg("or_activation_function") = "tanh",
                "set the register limits, window length limit, source dropout probability, and two activations.")
            .def("execute", &mz::ftci::instruction::split_window_dense::execute, py::arg("ps"), py::arg("opcodes"),
                "evaluate the windowed map and apply the activation for each destination group.")
            .def("update_index_range", &mz::ftci::instruction::split_window_dense::update_index_range, py::arg("ps"), py::arg("opcodes"), range_doc)
            .def("update_statistics", &mz::ftci::instruction::split_window_dense::update_statistics, py::arg("ps"), py::arg("opcodes"), statistics_doc)
            .def("memory_budget", &mz::ftci::instruction::split_window_dense::memory_budget, memory_budget_doc);

        py::class_<mz::ftci::instruction::window_dense, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::window_dense>>(
            m_instruction, "window_dense",
            "apply an affine map and activation to a trailing sample window.\n"
            "\n"
            "a window length of 2 uses the current and previous sample. samples\n"
            "before the sequence starts are zero. when enabled, dropout masks\n"
            "samples before forming the windows, so overlaps share the same mask.\n"
            "\n"
            "operands\n"
            "--------\n"
            "give the four register counts of dense, then window length,\n"
            "parameter row, and the same register lists.\n"
            "\n"
            "parameter row\n"
            "-------------\n"
            "pack weights in (destination, source, tap) order, followed by one bias\n"
            "per configured destination. size the weight array using the constructor\n"
            "limits, including max_window. a shorter window uses the first taps for\n"
            "each selected source and destination.\n")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t,
                     const std::size_t, const double, const std::string>(),
                py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2,
                py::arg("max_out_reg_1") = 2, py::arg("max_out_reg_2") = 2,
                py::arg("max_window") = 2, py::arg("dropout") = 0.0, py::arg("activation_function") = "tanh",
                "set the register limits, maximum window length, source dropout probability, and activation.")
            .def("execute", &mz::ftci::instruction::window_dense::execute, py::arg("ps"), py::arg("opcodes"),
                "evaluate the affine map and activation on each trailing window.")
            .def("update_index_range", &mz::ftci::instruction::window_dense::update_index_range, py::arg("ps"), py::arg("opcodes"), range_doc)
            .def("update_statistics", &mz::ftci::instruction::window_dense::update_statistics, py::arg("ps"), py::arg("opcodes"), statistics_doc)
            .def("memory_budget", &mz::ftci::instruction::window_dense::memory_budget, memory_budget_doc);

        py::class_<mz::ftci::instruction::step_dense, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::step_dense>>(
            m_instruction, "step_dense",
            "apply a dense transform with parameters selected by execution count.\n"
            "\n"
            "the first step of a fresh run uses parameter row 0. each completed\n"
            "instruction advances the row selection, which wraps at the end of the\n"
            "data store.\n"
            "\n"
            "give the input, working, and output counts, followed by the output,\n"
            "working, and input register lists. both reads and writes use the same\n"
            "working register list.\n"
            "pack weights and biases as in dense.\n")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::string>(),
                py::arg("max_in_reg") = 2, py::arg("max_gpr_reg") = 2,
                py::arg("max_out_reg") = 2, py::arg("activation_function") = "tanh",
                "set input, working, and output register limits and the activation.")
            .def("execute", &mz::ftci::instruction::step_dense::execute, py::arg("ps"), py::arg("opcodes"),
                "evaluate the affine map with the parameter row selected by execution count.")
            .def("update_index_range", &mz::ftci::instruction::step_dense::update_index_range, py::arg("ps"), py::arg("opcodes"), range_doc)
            .def("update_statistics", &mz::ftci::instruction::step_dense::update_statistics, py::arg("ps"), py::arg("opcodes"), statistics_doc)
            .def("memory_budget", &mz::ftci::instruction::step_dense::memory_budget, memory_budget_doc);

        py::class_<mz::ftci::instruction::range_dense, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::range_dense>>(
            m_instruction, "range_dense",
            "apply a dense transform to consecutive register ranges.\n"
            "\n"
            "use a pair (count, start) for each group. for example, (2, 1) asks\n"
            "for two registers starting at index 1. give the pairs for input\n"
            "reads, working reads, output writes, and working writes, then the\n"
            "parameter row index. counts wrap modulo their constructor limit\n"
            "plus one, and indices wrap at the end of each group.\n"
            "pack weights and biases as in dense.\n")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t, const std::string>(),
                py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2,
                py::arg("max_out_reg_1") = 2, py::arg("max_out_reg_2") = 2, py::arg("activation_function") = "tanh",
                "set the source and destination register limits and the activation.")
            .def("execute", &mz::ftci::instruction::range_dense::execute, py::arg("ps"), py::arg("opcodes"),
                "evaluate the affine map and activation for the selected register ranges.")
            .def("update_index_range", &mz::ftci::instruction::range_dense::update_index_range, py::arg("ps"), py::arg("opcodes"), range_doc)
            .def("update_statistics", &mz::ftci::instruction::range_dense::update_statistics, py::arg("ps"), py::arg("opcodes"), statistics_doc)
            .def("memory_budget", &mz::ftci::instruction::range_dense::memory_budget, memory_budget_doc);

        py::class_<mz::ftci::instruction::window_rnn, mz::ftci::instruction::instruction, std::shared_ptr<mz::ftci::instruction::window_rnn>>(
            m_instruction, "window_rnn",
            "run an elman recurrent network over each trailing history window.\n"
            "\n"
            "a history length of 3 uses the current sample and two earlier ones.\n"
            "pad the start of the sequence with zeros and start each window with\n"
            "zero hidden state. the final state of the last layer supplies the\n"
            "output. the hidden size equals the number of selected destinations.\n"
            "max_batch_size limits how many windows run together. choose \"relu\"\n"
            "or \"tanh\" for activation_function. dropout applies between recurrent\n"
            "layers during execution. it has no effect on a single layer.\n"
            "\n"
            "operands\n"
            "--------\n"
            "give the four register counts of dense, then history length, layer\n"
            "count, parameter row, and the same register lists.\n"
            "\n"
            "parameter row\n"
            "-------------\n"
            "pack each layer's input weights, recurrent weights, input biases,\n"
            "and recurrent biases in that order. flatten each weight matrix in row\n"
            "order.\n")
            .def(py::init<const std::size_t, const std::size_t, const std::size_t, const std::size_t,
                     const std::size_t, const std::size_t, const std::size_t, const double, const std::string>(),
                py::arg("max_in_reg_1") = 2, py::arg("max_in_reg_2") = 2,
                py::arg("max_out_reg_1") = 2, py::arg("max_out_reg_2") = 2,
                py::arg("max_history") = 100, py::arg("max_layers") = 3,
                py::arg("max_batch_size") = 5120, py::arg("dropout") = 0.0, py::arg("activation_function") = "tanh",
                "set register and history limits, layer and batch limits, dropout probability in [0, 1], and activation.")
            .def("execute", &mz::ftci::instruction::window_rnn::execute, py::arg("ps"), py::arg("opcodes"),
                "evaluate the recurrence and write the last state per window.")
            .def("update_index_range", &mz::ftci::instruction::window_rnn::update_index_range, py::arg("ps"), py::arg("opcodes"), range_doc)
            .def("update_statistics", &mz::ftci::instruction::window_rnn::update_statistics, py::arg("ps"), py::arg("opcodes"), statistics_doc)
            .def("memory_budget", &mz::ftci::instruction::window_rnn::memory_budget, memory_budget_doc);

    }

}

#endif
