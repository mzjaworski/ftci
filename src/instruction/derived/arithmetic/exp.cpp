#include "../../../../include/ftci/instruction/derived/arithmetic/exp.hpp"

void mz::ftci::instruction::EXP::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto destination = opcodes[ps->pc++];
    const auto source = opcodes[ps->pc++];
    ps->_gpr[destination] = torch::exp(ps->_gpr[source]);
}
