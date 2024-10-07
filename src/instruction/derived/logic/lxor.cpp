#include "../../../../include/ftci/instruction/derived/logic/lxor.hpp"
#include "../../../../include/ftci/utils/range.hpp"
constexpr std::size_t instruction_size = 3;

mz::ftci::instruction::LXOR::LXOR(const std::size_t ins_count): instruction(ins_count * instruction_size) {}

void mz::ftci::instruction::LXOR::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto lhs = opcodes[1];
    const auto rhs = opcodes[2];
    ps->_gpr[destination] = torch::logical_xor(ps->_gpr[lhs], ps->_gpr[rhs]);
}

void mz::ftci::instruction::LXOR::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto lhs = opcodes[1];
    const auto rhs = opcodes[2];
    ps->_gpr[destination].set_range(mz::ftci::utils::range::intersection<int64_t>({ps->_gpr[lhs].get_range(), ps->_gpr[rhs].get_range()}));
}
