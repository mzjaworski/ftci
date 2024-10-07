#include "../../../../include/ftci/instruction/derived/activation/leakyrelu.hpp"

mz::ftci::instruction::LEAKYRELU::LEAKYRELU(const std::size_t mov_count): instruction(mov_count * 3) {}

void mz::ftci::instruction::LEAKYRELU::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    const float negative_slope = opcodes[2];
    ps->_gpr[destination] = torch::leaky_relu(ps->_gpr[source], negative_slope);
}

void mz::ftci::instruction::LEAKYRELU::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    ps->_gpr[destination].set_range(ps->_gpr[source].get_range());
}
