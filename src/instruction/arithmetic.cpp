#include "../../include/ftci/instruction/arithmetic.hpp"

void mz::ftci::instruction::arithmetic::ADD::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto regA = opcodes[ps->pc++];
    const auto regB = opcodes[ps->pc++];
    const auto regC = opcodes[ps->pc++];
    ps->_gpr[regA] = ps->_gpr[regB] + ps->_gpr[regC];
}

void mz::ftci::instruction::arithmetic::SUB::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto regA = opcodes[ps->pc++];
    const auto regB = opcodes[ps->pc++];
    const auto regC = opcodes[ps->pc++];
    ps->_gpr[regA] = ps->_gpr[regB] - ps->_gpr[regC];
}

void mz::ftci::instruction::arithmetic::MUL::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto regA = opcodes[ps->pc++];
    const auto regB = opcodes[ps->pc++];
    const auto regC = opcodes[ps->pc++];
    ps->_gpr[regA] = ps->_gpr[regB] * ps->_gpr[regC];
}
