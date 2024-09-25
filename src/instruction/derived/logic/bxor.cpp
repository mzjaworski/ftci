#include "../../../../include/ftci/instruction/derived/logic/bxor.hpp"

void mz::ftci::instruction::BXOR::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto destination = opcodes[ps->pc++];
    const auto lhs = opcodes[ps->pc++];
    const auto rhs = opcodes[ps->pc++];
    ps->_gpr[destination] = torch::bitwise_xor(ps->_gpr[lhs], ps->_gpr[rhs]);
}
