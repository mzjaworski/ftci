#include "../../../../include/ftci/instruction/derived/logic/bxor.hpp"
#include "../../../../include/ftci/utils/range.hpp"

mz::ftci::instruction::BXOR::BXOR(const std::size_t mov_count): instruction(mov_count * 3) {}

void mz::ftci::instruction::BXOR::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto lhs = opcodes[1];
    const auto rhs = opcodes[2];
    ps->_gpr[destination] = torch::bitwise_xor(ps->_gpr[lhs], ps->_gpr[rhs]);
}

void mz::ftci::instruction::BXOR::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto lhs = opcodes[1];
    const auto rhs = opcodes[2];
    ps->_gpr[destination].set_range(mz::ftci::utils::range::intersection<int64_t>({ps->_gpr[lhs].get_range(), ps->_gpr[rhs].get_range()}));
}
