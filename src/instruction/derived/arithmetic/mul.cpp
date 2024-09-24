#include "../../../../include/ftci/instruction/derived/arithmetic/mul.hpp"

void mz::ftci::instruction::MUL::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto regA = opcodes[ps->pc++];
    const auto regB = opcodes[ps->pc++];
    const auto regC = opcodes[ps->pc++];
    ps->_gpr[regA] = ps->_gpr[regB] * ps->_gpr[regC];
}
