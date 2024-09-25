#include "../../../../include/ftci/instruction/derived/arithmetic/sqrt.hpp"

void mz::ftci::instruction::SQRT::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto destination = opcodes[ps->pc++];
    const auto source = opcodes[ps->pc++];
    ps->_gpr[destination] = torch::sqrt(ps->_gpr[source]);
}
