#include "../../../include/ftci/instruction/derived/argmax.hpp"

void mz::ftci::instruction::ARGMAX::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto destination = opcodes[ps->pc++];
    const auto source = opcodes[ps->pc++];
    ps->_gpr[destination] = torch::ones_like(ps->_gpr[source]) * torch::argmax(ps->_gpr[source]);
}
