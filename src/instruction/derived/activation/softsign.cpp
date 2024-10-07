#include "../../../../include/ftci/instruction/derived/activation/softsign.hpp"

mz::ftci::instruction::SOFTSIGN::SOFTSIGN(const std::size_t mov_count): instruction(mov_count * 2) {}

void mz::ftci::instruction::SOFTSIGN::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    ps->_gpr[destination] = torch::nn::functional::softsign(ps->_gpr[source]);
}

void mz::ftci::instruction::SOFTSIGN::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    ps->_gpr[destination].set_range(ps->_gpr[source].get_range());
}
