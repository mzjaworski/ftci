#include "../../../../include/ftci/instruction/derived/arithmetic/mulinv.hpp"

void mz::ftci::instruction::MULINV::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto destination = opcodes[ps->pc++];
    const auto source = opcodes[ps->pc++];
    ps->_gpr[destination] = 1.0 / ps->_gpr[source];
}
