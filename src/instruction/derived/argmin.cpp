#include "../../../include/ftci/instruction/derived/argmin.hpp"

void mz::ftci::instruction::ARGMIN::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    ps->_gpr[destination] = torch::ones_like(ps->_gpr[source]) * torch::argmin(ps->_gpr[source]);
}

void mz::ftci::instruction::ARGMIN::adjust_input_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    ps->_gpr[destination].set_range(ps->_gpr[source].get_range());
}
