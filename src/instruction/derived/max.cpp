#include "../../../include/ftci/instruction/derived/max.hpp"

void mz::ftci::instruction::MAX::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto destination = opcodes[ps->pc++];
    const auto source = opcodes[ps->pc++];
    ps->_gpr[destination] = torch::ones_like(ps->_gpr[source]) * torch::max(ps->_gpr[source]);
}
