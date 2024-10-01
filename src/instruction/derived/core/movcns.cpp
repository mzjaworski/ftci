#include "../../../../include/ftci/instruction/derived/core/movcns.hpp"

void mz::ftci::instruction::MOVCNS::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto value = opcodes[1];
    ps->_gpr[destination] = torch::ones_like(ps->_gpr[destination]) * value;
}

void mz::ftci::instruction::MOVCNS::adjust_input_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    // TODO
}
