#include "../../../../include/ftci/instruction/derived/arithmetic/mulinv.hpp"

mz::ftci::instruction::MULINV::MULINV(const std::size_t mov_count): instruction(mov_count * 2) {}

void mz::ftci::instruction::MULINV::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    ps->_gpr[destination] = 1.0 / static_cast<torch::Tensor>(ps->_gpr[source]);
}

void mz::ftci::instruction::MULINV::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    ps->_gpr[destination].set_range(ps->_gpr[source].get_range());
}
