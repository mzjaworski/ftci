#include "../../../../include/ftci/instruction/derived/arithmetic/log1p.hpp"

void mz::ftci::instruction::LOG1P::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto destination = opcodes[ps->pc++];
    const auto source = opcodes[ps->pc++];
    ps->_gpr[destination] = torch::log1p(ps->_gpr[source]);
}
