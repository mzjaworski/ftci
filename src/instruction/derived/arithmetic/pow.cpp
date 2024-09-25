#include "../../../../include/ftci/instruction/derived/arithmetic/pow.hpp"

void mz::ftci::instruction::POW::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto destination = opcodes[ps->pc++];
    const auto source = opcodes[ps->pc++];
    const auto base = opcodes[ps->pc++];
    ps->_gpr[destination] = torch::pow(ps->_gpr[source], torch::ones_like(ps->_gpr[source]) * base);
}
