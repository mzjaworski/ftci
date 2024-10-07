#include "../../../../include/ftci/instruction/derived/core/movcns.hpp"
#include "../../../../include/ftci/utils/range.hpp"

mz::ftci::instruction::MOVCNS::MOVCNS(const std::size_t ins_count): instruction(ins_count * 2) {}

void mz::ftci::instruction::MOVCNS::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    std::size_t ins_count = this->opcode_budget() / 2;
    for (std::size_t i = 0; i < ins_count; ++i) {
        const auto destination = opcodes[(i * 2) + 0];
        const auto value = opcodes[(i * 2) + 1];
        ps->_gpr[destination] = torch::ones_like(ps->_gpr[destination]) * value;
    }
}

void mz::ftci::instruction::MOVCNS::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    std::size_t ins_count = this->opcode_budget() / 2;
    for (std::size_t i = 0; i < ins_count; ++i) {
        const auto destination = opcodes[(i * 2) + 0];
        ps->_gpr[destination].set_range(mz::ftci::utils::range::full_span<int64_t>(ps->_gpr[destination]));
    }
}
