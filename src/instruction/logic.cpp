#include "../../include/ftci/instruction/logic.hpp"

void mz::ftci::instruction::logic::LXOR::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto regA = opcodes[ps->pc++];
    const auto regB = opcodes[ps->pc++];
    const auto regC = opcodes[ps->pc++];
    ps->_gpr[regA] = torch::logical_xor(ps->_gpr[regB], ps->_gpr[regC]);
}

void mz::ftci::instruction::logic::BXOR::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto regA = opcodes[ps->pc++];
    const auto regB = opcodes[ps->pc++];
    const auto regC = opcodes[ps->pc++];
    ps->_gpr[regA] = torch::bitwise_xor(ps->_gpr[regB], ps->_gpr[regC]);
}
