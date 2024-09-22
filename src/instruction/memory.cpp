#include "../../include/ftci/instruction/memory.hpp"

mz::ftci::instruction::memory::MOVIN::MOVIN(const size_t opcode_cost): instruction(opcode_cost) {}

void mz::ftci::instruction::memory::MOVIN::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto destination = opcodes[ps->pc++];
    const auto source = opcodes[ps->pc++];

    // fetch input matrix mapped to the specified index
    const torch::Tensor& input_matrix = ps->_ir[source];
    const auto input_shape = input_matrix.sizes();

    // handle various possible input shapes of the input register
    switch(input_shape.size()) {
        default: {
            // compute correct input line
            const auto size = input_shape[0];
            const long input_line = std::round(std::abs(opcodes[ps->pc++]));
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

void mz::ftci::instruction::memory::MOVOUT::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto destination = opcodes[ps->pc++];
    const auto source = opcodes[ps->pc++];
    ps->_or[destination] = ps->_gpr[source];
}

void mz::ftci::instruction::memory::MOVGP::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto destination = opcodes[ps->pc++];
    const auto source = opcodes[ps->pc++];
    ps->_gpr[destination] = ps->_gpr[source];
}

void mz::ftci::instruction::memory::MOVCNS::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto reg = opcodes[ps->pc++];
    const auto value = opcodes[ps->pc++];
    ps->_gpr[reg] = torch::ones_like(ps->_gpr[reg]) * value;
}
