#include "../../../../include/ftci/instruction/derived/arithmetic/neg.hpp"

void mz::ftci::instruction::NEG::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto destination = opcodes[ps->pc++];
    const auto source = opcodes[ps->pc++];
    ps->_gpr[destination] = torch::neg(ps->_gpr[source]);
}
