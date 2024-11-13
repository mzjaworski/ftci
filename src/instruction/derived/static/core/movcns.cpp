#include "../../../../../include/ftci/instruction/derived/static/core/movcns.hpp"
#include "../../../../../include/ftci/utils/range.hpp"
constexpr std::size_t instruction_size = 2;

mz::ftci::instruction::MOVCNS::MOVCNS(const std::size_t ins_count): instruction(ins_count * instruction_size) {}

void mz::ftci::instruction::MOVCNS::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t ins_count = this->opcode_budget() / instruction_size;
    for (std::size_t i = 0; i < ins_count; ++i) {
        const auto destination = opcodes[(i * instruction_size) + 0];
        const auto value = opcodes[(i * instruction_size) + 1];
        ps->_gpr[destination] = torch::ones_like(ps->_gpr[destination]) * value;
    }
}

void mz::ftci::instruction::MOVCNS::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t ins_count = this->opcode_budget() / instruction_size;
    for (std::size_t i = 0; i < ins_count; ++i) {
        const auto destination = opcodes[(i * instruction_size) + 0];
        ps->_gpr[destination].set_range(mz::ftci::utils::range::full_span<int64_t>(ps->_gpr[destination]));
    }
}
