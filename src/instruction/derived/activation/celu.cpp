#include "../../../../include/ftci/instruction/derived/activation/celu.hpp"

mz::ftci::instruction::CELU::CELU(const std::size_t mov_count): instruction(mov_count * 3) {}

void mz::ftci::instruction::CELU::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    const float alpha = std::abs(opcodes[2]);
    ps->_gpr[destination] = torch::celu(ps->_gpr[source], alpha);
}

void mz::ftci::instruction::CELU::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    ps->_gpr[destination].set_range(ps->_gpr[source].get_range());
}
