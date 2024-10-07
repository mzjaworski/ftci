#include "../../../../include/ftci/instruction/derived/activation/hardsigmoid.hpp"

mz::ftci::instruction::HARDSIGMOID::HARDSIGMOID(const std::size_t ins_count): instruction(ins_count * 2) {}

void mz::ftci::instruction::HARDSIGMOID::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    ps->_gpr[destination] = torch::hardsigmoid(ps->_gpr[source]);
}

void mz::ftci::instruction::HARDSIGMOID::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    ps->_gpr[destination].set_range(ps->_gpr[source].get_range());
}
