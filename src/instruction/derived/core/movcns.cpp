#include "../../../../include/ftci/instruction/derived/core/movcns.hpp"

void mz::ftci::instruction::MOVCNS::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto destination = opcodes[ps->pc++];
    const auto value = opcodes[ps->pc++];
    ps->_gpr[destination] = torch::ones_like(ps->_gpr[destination]) * value;
}
