#include "../../../../include/ftci/instruction/derived/activation/hardshrink.hpp"

mz::ftci::instruction::HARDSHRINK::HARDSHRINK(const std::size_t mov_count): instruction(mov_count * 3) {}

void mz::ftci::instruction::HARDSHRINK::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    const float lambda = std::abs(opcodes[2]);
    ps->_gpr[destination] = torch::hardshrink(ps->_gpr[source], lambda);
}

void mz::ftci::instruction::HARDSHRINK::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    ps->_gpr[destination].set_range(ps->_gpr[source].get_range());
}
