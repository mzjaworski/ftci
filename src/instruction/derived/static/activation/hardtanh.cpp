#include "../../../../../include/ftci/instruction/derived/static/activation/hardtanh.hpp"
constexpr std::size_t instruction_size = 4;

mz::ftci::instruction::HARDTANH::HARDTANH(const std::size_t ins_count): instruction(ins_count * instruction_size) {}

void mz::ftci::instruction::HARDTANH::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t ins_count = this->opcode_budget() / instruction_size;
    for (std::size_t i = 0; i < ins_count; ++i) {
        const auto destination = opcodes[(i * instruction_size) + 0];
        const auto source = opcodes[(i * instruction_size) + 1];
        const float min = std::min(opcodes[(i * instruction_size) + 2], opcodes[(i * instruction_size) + 3]);
        const float max = std::max(opcodes[(i * instruction_size) + 2], opcodes[(i * instruction_size) + 3]);
        ps->_gpr[destination] = torch::hardtanh(ps->_gpr[source], min, max);
    }
}

void mz::ftci::instruction::HARDTANH::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t ins_count = this->opcode_budget() / instruction_size;
    for (std::size_t i = 0; i < ins_count; ++i) {
        const auto destination = opcodes[(i * instruction_size) + 0];
        const auto source = opcodes[(i * instruction_size) + 1];
        ps->_gpr[destination].set_range(ps->_gpr[source].get_range());
    }
}
