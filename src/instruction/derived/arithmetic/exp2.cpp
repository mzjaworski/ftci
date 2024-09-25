#include "../../../../include/ftci/instruction/derived/arithmetic/exp2.hpp"

void mz::ftci::instruction::EXP2::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto destination = opcodes[ps->pc++];
    const auto source = opcodes[ps->pc++];
    ps->_gpr[destination] = torch::exp2(ps->_gpr[source]);
}
