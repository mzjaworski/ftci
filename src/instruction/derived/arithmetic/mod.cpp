#include "../../../../include/ftci/instruction/derived/arithmetic/mod.hpp"

void mz::ftci::instruction::MOD::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto lhs = opcodes[1];
    const auto rhs = opcodes[2];
    ps->_gpr[destination] = torch::fmod(ps->_gpr[lhs], ps->_gpr[rhs]);
}

void mz::ftci::instruction::MOD::adjust_input_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    // TODO
}
