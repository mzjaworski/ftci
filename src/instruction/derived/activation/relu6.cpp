#include "../../../../include/ftci/instruction/derived/activation/relu6.hpp"

mz::ftci::instruction::RELU6::RELU6(const std::size_t mov_count): instruction(mov_count * 2) {}

void mz::ftci::instruction::RELU6::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    ps->_gpr[destination] = torch::relu6(ps->_gpr[source]);
}

void mz::ftci::instruction::RELU6::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    ps->_gpr[destination].set_range(ps->_gpr[source].get_range());
}
