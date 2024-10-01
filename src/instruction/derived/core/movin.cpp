#include "../../../../include/ftci/instruction/derived/core/movin.hpp"

mz::ftci::instruction::MOVIN::MOVIN(const size_t opcode_cost): instruction(opcode_cost) {}

void mz::ftci::instruction::MOVIN::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];

    // fetch input matrix mapped to the specified index
    const torch::Tensor& input_matrix = ps->_ir[source];
    const auto input_shape = input_matrix.sizes();

    // handle various possible input shapes of the input register
    switch(input_shape.size()) {
        default: {
            // compute correct input line
            const auto size = input_shape[0];
            const long input_line = std::round(std::abs(opcodes[2]));
            ps->_gpr[destination] = input_matrix[input_line % size];
            break;
        }
        case 1: {
            // just store input matrix in the register
            ps->_gpr[destination] = input_matrix;
            break;
        }
    }
}

void mz::ftci::instruction::MOVIN::adjust_input_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    // TODO
}
