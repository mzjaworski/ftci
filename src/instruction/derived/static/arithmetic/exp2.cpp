#include "../../../../../include/ftci/instruction/derived/static/arithmetic/exp2.hpp"
constexpr std::size_t instruction_size = 2;

mz::ftci::instruction::EXP2::EXP2(const std::size_t ins_count): instruction(ins_count * instruction_size) {}

void mz::ftci::instruction::EXP2::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t ins_count = this->opcode_budget() / instruction_size;
    for (std::size_t i = 0; i < ins_count; ++i) {
        const auto destination = opcodes[(i * instruction_size) + 0];
        const auto source = opcodes[(i * instruction_size) + 1];
        ps->_gpr[destination] = torch::exp2(ps->_gpr[source]);
    }
}

void mz::ftci::instruction::EXP2::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t ins_count = this->opcode_budget() / instruction_size;
    for (std::size_t i = 0; i < ins_count; ++i) {
        const auto destination = opcodes[(i * instruction_size) + 0];
        const auto source = opcodes[(i * instruction_size) + 1];
        ps->_gpr[destination].set_range(ps->_gpr[source].get_range());
    }
}
