#include "../../../../include/ftci/instruction/derived/arithmetic/mod.hpp"

void mz::ftci::instruction::MOD::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto destination = opcodes[ps->pc++];
    const auto lhs = opcodes[ps->pc++];
    const auto rhs = opcodes[ps->pc++];
    ps->_gpr[destination] = torch::fmod(ps->_gpr[lhs], ps->_gpr[rhs]);
}
